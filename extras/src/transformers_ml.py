"""Fine-tuning multirrótulo de Transformers de domínio clínico (Objetivo c).

Modelos previstos (Hugging Face):
    biobert        dmis-lab/biobert-base-cased-v1.2           (Lee et al., 2020)
    clinicalbert   emilyalsentzer/Bio_ClinicalBERT            (Alsentzer et al., 2019)
    clinical_longformer  yikuan8/Clinical-Longformer (opcional, até 4.096 tokens)

Saída: camada linear com sigmoide por rótulo e perda de entropia cruzada
binária (BCEWithLogits).

Estratégias para notas longas (mais da metade das notas passa de 512 tokens):
    head        primeiros `max_length` tokens (truncamento simples);
    head_tail   primeiros 128 + últimos (max_length-130) tokens (Sun et al., 2019);
    chunks_max  janelas de `max_length` com sobreposição; o vetor [CLS] de cada
                janela é combinado por max-pooling antes da classificação;
    chunks_mean idem, com média.

Por fold externo: 10% do treino (estratificação iterativa) é separado para
validação. A validação decide a parada antecipada e seus escores formam o
conjunto de ajuste dos limiares (predictions.py), então o teste nunca é visto.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass

import numpy as np

from .decision import fit_global
from .predictions import FoldPredictions

MODEL_ALIASES = {
    "biobert": "dmis-lab/biobert-base-cased-v1.2",
    "clinicalbert": "emilyalsentzer/Bio_ClinicalBERT",
    "clinical_longformer": "yikuan8/Clinical-Longformer",
    "pubmedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
}


@dataclass
class TransformerConfig:
    model: str = "clinicalbert"
    strategy: str = "head"          # head | head_tail | chunks_max | chunks_mean
    max_length: int = 512
    max_chunks: int = 4             # só para chunks_*: até 4 x 512 = 2.048 tokens
    stride: int = 64                # sobreposição entre janelas
    epochs: int = 10
    batch_size: int = 16            # documentos por passo (chunks_*: use 4 e grad_accum 4)
    grad_accum: int = 1
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    patience: int = 2
    val_frac: float = 0.1
    fp16: bool = True
    seed: int = 42
    gradient_checkpointing: bool = False
    name: str | None = None

    @property
    def hf_name(self) -> str:
        return MODEL_ALIASES.get(self.model, self.model)

    @property
    def run_name(self) -> str:
        return self.name or f"{self.model}_{self.strategy}"


def pick_device():
    """CUDA (Colab) > MPS (Mac Apple silicon) > CPU. Precisão mista só em CUDA."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------- tokenização
def encode_documents(texts, tokenizer, cfg: TransformerConfig):
    """Devolve lista de listas de input_ids (um item por janela, já com
    tokens especiais)."""
    body = cfg.max_length - 2
    out = []
    for t in texts:
        ids = tokenizer(t, add_special_tokens=False, truncation=False)["input_ids"]
        if cfg.strategy == "head":
            chunks = [ids[:body]]
        elif cfg.strategy == "head_tail":
            if len(ids) <= body:
                chunks = [ids]
            else:
                h = min(128, body // 4)        # 128 cabeça + 382 cauda quando max_length=512
                chunks = [ids[:h] + ids[len(ids) - (body - h):]]
        elif cfg.strategy.startswith("chunks"):
            step = body - cfg.stride
            chunks = [ids[i:i + body] for i in range(0, max(len(ids) - cfg.stride, 1), step)]
            chunks = chunks[: cfg.max_chunks] or [ids[:body]]
        else:
            raise ValueError(cfg.strategy)
        out.append([_with_special(tokenizer, c) for c in chunks])
    return out


def _with_special(tokenizer, ids):
    """[CLS] ids [SEP] (BERT) ou <s> ids </s> (RoBERTa/Longformer). Feito à mão
    porque build_inputs_with_special_tokens não existe em todas as versões."""
    cls = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    return ([cls] if cls is not None else []) + list(ids) + ([sep] if sep is not None else [])


def collate(docs, pad_id: int):
    import torch

    C = max(len(d) for d in docs)
    T = max(len(c) for d in docs for c in d)
    ids = torch.full((len(docs), C, T), pad_id, dtype=torch.long)
    att = torch.zeros((len(docs), C, T), dtype=torch.long)
    cmask = torch.zeros((len(docs), C), dtype=torch.bool)
    for i, d in enumerate(docs):
        for j, c in enumerate(d):
            ids[i, j, : len(c)] = torch.tensor(c)
            att[i, j, : len(c)] = 1
            cmask[i, j] = True
    return ids, att, cmask


# --------------------------------------------------------------- modelo
def build_model(cfg: TransformerConfig, n_labels: int):
    import torch
    from torch import nn
    from transformers import AutoModel

    class ChunkedClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(cfg.hf_name)
            if cfg.gradient_checkpointing:
                self.encoder.gradient_checkpointing_enable()
            h = self.encoder.config.hidden_size
            self.dropout = nn.Dropout(0.1)
            self.head = nn.Linear(h, n_labels)
            self.pool = "mean" if cfg.strategy == "chunks_mean" else "max"

        def forward(self, ids, att, cmask):
            B, C, T = ids.shape
            flat_ids, flat_att = ids.view(B * C, T), att.view(B * C, T)
            keep = cmask.view(-1)
            hid = torch.zeros(B * C, self.encoder.config.hidden_size, device=ids.device,
                              dtype=next(self.head.parameters()).dtype)
            out = self.encoder(input_ids=flat_ids[keep], attention_mask=flat_att[keep])
            hid[keep] = out.last_hidden_state[:, 0].to(hid.dtype)
            hid = hid.view(B, C, -1)
            if self.pool == "mean":
                m = cmask.unsqueeze(-1).to(hid.dtype)
                pooled = (hid * m).sum(1) / m.sum(1).clamp(min=1)
            else:
                pooled = hid.masked_fill(~cmask.unsqueeze(-1), -1e4).max(1).values
            return self.head(self.dropout(pooled))

    return ChunkedClassifier()


# --------------------------------------------------------------- treino
def _predict(model, docs, cfg, pad_id, device):
    import torch

    model.eval()
    outs = []
    bs = max(1, cfg.batch_size * 2)
    with torch.no_grad():
        for i in range(0, len(docs), bs):
            ids, att, cm = collate(docs[i:i + bs], pad_id)
            with torch.autocast(device_type=device.type, enabled=cfg.fp16 and device.type == "cuda"):
                logits = model(ids.to(device), att.to(device), cm.to(device))
            outs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.vstack(outs)


def train_one_fold(cfg: TransformerConfig, docs_tr, Y_tr, docs_val, Y_val, n_labels, pad_id,
                   log=print):
    import torch
    from sklearn.metrics import f1_score
    from transformers import get_linear_schedule_with_warmup

    device = pick_device()
    set_seed(cfg.seed)
    model = build_model(cfg, n_labels).to(device)
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    steps = math.ceil(len(docs_tr) / cfg.batch_size / cfg.grad_accum) * cfg.epochs
    sch = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.fp16 and device.type == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()
    Yt = torch.tensor(Y_tr, dtype=torch.float32)
    best_f, best_state, best_val, bad = -1.0, None, None, 0
    rng = np.random.default_rng(cfg.seed)
    for ep in range(cfg.epochs):
        model.train()
        order = rng.permutation(len(docs_tr))
        tot = 0.0
        for step, i in enumerate(range(0, len(order), cfg.batch_size)):
            b = order[i:i + cfg.batch_size]
            ids, att, cm = collate([docs_tr[j] for j in b], pad_id)
            with torch.autocast(device_type=device.type, enabled=cfg.fp16 and device.type == "cuda"):
                logits = model(ids.to(device), att.to(device), cm.to(device))
                loss = loss_fn(logits.float(), Yt[b].to(device)) / cfg.grad_accum
            scaler.scale(loss).backward()
            tot += loss.item()
            if (step + 1) % cfg.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sch.step()
        S_val = _predict(model, docs_val, cfg, pad_id, device)
        th = fit_global(S_val, Y_val)
        f = f1_score(Y_val, (S_val >= th).astype(int), average="macro", zero_division=0)
        log(f"  época {ep + 1}: perda={tot:.3f} val macro-F1={f:.4f} (limiar {th})")
        if f > best_f:
            best_f, bad, best_val = f, 0, S_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, best_val, device


def run_transformer_cv(cfg: TransformerConfig, texts, Y, fold, ids, label_names, variant,
                       folds_to_run=None, partial: FoldPredictions | None = None,
                       log=print) -> FoldPredictions:
    """Roda a validação cruzada. `folds_to_run` permite rodar um fold por vez no
    Colab (sessões caem) e retomar com `partial`."""
    import torch
    from transformers import AutoTokenizer

    from .splits import multilabel_folds

    tok = AutoTokenizer.from_pretrained(cfg.hf_name)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    t0 = time.perf_counter()
    docs = encode_documents(texts, tok, cfg)
    n_tok = np.array([sum(len(c) for c in d) for d in docs])
    log(f"tokenização: {time.perf_counter() - t0:.1f}s, janelas/doc média={np.mean([len(d) for d in docs]):.2f}")
    n_folds = int(fold.max() + 1)
    fp = partial or FoldPredictions(cfg.run_name, variant, label_names, ids, fold,
                                    np.full(Y.shape, np.nan, dtype=float), {}, {},
                                    {"family": "transformer", "config": asdict(cfg), "folds_done": [],
                                     "train_seconds": {}, "inference_seconds": {}})
    for k in folds_to_run if folds_to_run is not None else range(n_folds):
        if k in fp.meta.get("folds_done", []):
            continue
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        inner = multilabel_folds(Y[tr], int(round(1 / cfg.val_frac)), cfg.seed)
        tr_in, val = tr[inner != 0], tr[inner == 0]
        log(f"[{cfg.run_name}/{variant}] fold {k}: treino={len(tr_in)} val={len(val)} teste={len(te)}")
        t1 = time.perf_counter()
        model, S_val, device = train_one_fold(cfg, [docs[i] for i in tr_in], Y[tr_in],
                                              [docs[i] for i in val], Y[val], Y.shape[1], pad_id, log)
        t2 = time.perf_counter()
        fp.scores[te] = _predict(model, [docs[i] for i in te], cfg, pad_id, device)
        t3 = time.perf_counter()
        fp.tune_idx[k], fp.tune_scores[k] = val, S_val
        fp.meta["folds_done"].append(int(k))
        fp.meta["train_seconds"][str(k)] = round(t2 - t1, 1)
        fp.meta["inference_seconds"][str(k)] = round(t3 - t2, 2)
        fp.meta["hardware"] = (torch.cuda.get_device_name(0) if torch.cuda.is_available()
                               else "Apple MPS" if pick_device().type == "mps" else "CPU")
        fp.meta["mean_tokens_per_doc"] = float(n_tok.mean())
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        fp.save()   # salva a cada fold
    return fp
