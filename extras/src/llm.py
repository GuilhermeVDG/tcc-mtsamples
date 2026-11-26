"""LLMs generativos em zero-shot e few-shot (Objetivo específico d).

Prioridade a modelos abertos executados localmente, por um servidor com API
de chat:
- backend "ollama": Ollama (http://localhost:11434), saída restrita por JSON
  Schema no campo `format`;
- backend "openai": qualquer servidor compatível com a API da OpenAI (vLLM,
  LM Studio, llama.cpp server, OpenRouter), com `response_format` json_schema.

A saída é restrita à lista de rótulos (enum no JSON Schema). Dois modos:
- labels: o modelo devolve só o conjunto de rótulos (escores 0/1);
- confidence: o modelo devolve cada rótulo com uma confiança 0-100
  (confiança verbalizada), o que permite ajustar limiares e medir calibração.

Few-shot: os k exemplos são recuperados por similaridade TF-IDF APENAS entre
os textos de treino do fold do documento, então não há vazamento.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass

import numpy as np
import requests

from . import labels as LB
from .cache import JsonlCache
from .paths import RESULTS
from .predictions import FoldPredictions, zero_shot_tune_sets


@dataclass
class LLMConfig:
    model: str = "qwen3:8b"                 # tag do Ollama ou nome no servidor
    backend: str = "ollama"                 # ollama | openai
    base_url: str = "http://localhost:11434"
    api_key: str | None = None
    shots: int = 0                          # 0 = zero-shot
    mode: str = "labels"                    # labels | confidence
    max_chars: int = 6000                   # corte do texto alvo (~1.500 tokens)
    shot_chars: int = 1200                  # corte de cada exemplo few-shot
    temperature: float = 0.0
    num_ctx: int = 8192
    workers: int = 1                        # >1 só para APIs remotas
    timeout: int = 300
    seed: int = 42
    name: str | None = None

    @property
    def run_name(self) -> str:
        base = self.name or self.model.replace(":", "-").replace("/", "_")
        return f"llm_{base}_{self.shots}shot_{self.mode}"


SYSTEM = (
    "You are an expert medical coder. You classify medical transcriptions by medical "
    "specialty. A transcription can belong to MORE THAN ONE category at the same time "
    "(for example, an operative report of a knee arthroplasty belongs to both the "
    "surgical category and the orthopedic category). Choose every category that applies "
    "and only categories from the allowed list."
)


def label_block(label_names: list[str]) -> str:
    return "\n".join(f"- {l}: {LB.describe(l)}" for l in label_names)


def schema(label_names: list[str], mode: str) -> dict:
    if mode == "labels":
        return {
            "type": "object",
            "properties": {"labels": {"type": "array", "items": {"type": "string", "enum": label_names},
                                      "minItems": 1, "uniqueItems": True}},
            "required": ["labels"],
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": {"labels": {"type": "array", "minItems": 1, "items": {
            "type": "object",
            "properties": {"label": {"type": "string", "enum": label_names},
                           "confidence": {"type": "integer", "minimum": 0, "maximum": 100}},
            "required": ["label", "confidence"], "additionalProperties": False}}},
        "required": ["labels"],
        "additionalProperties": False,
    }


def build_messages(text: str, label_names: list[str], cfg: LLMConfig, shots=()):
    fmt = ('Answer in JSON: {"labels": ["<category>", ...]}' if cfg.mode == "labels" else
           'Answer in JSON: {"labels": [{"label": "<category>", "confidence": <0-100>}, ...]}, '
           "where confidence is how likely the category applies.")
    user_head = f"Allowed categories:\n{label_block(label_names)}\n\n{fmt}"
    msgs = [{"role": "system", "content": SYSTEM}]
    for s_text, s_labels in shots:
        msgs.append({"role": "user", "content": f"{user_head}\n\nTranscription:\n{s_text[: cfg.shot_chars]}"})
        if cfg.mode == "labels":
            ans = {"labels": s_labels}
        else:
            ans = {"labels": [{"label": l, "confidence": 95} for l in s_labels]}
        msgs.append({"role": "assistant", "content": json.dumps(ans)})
    msgs.append({"role": "user", "content": f"{user_head}\n\nTranscription:\n{text[: cfg.max_chars]}"})
    return msgs


def call_llm(msgs, label_names, cfg: LLMConfig) -> dict:
    sch = schema(label_names, cfg.mode)
    t0 = time.perf_counter()
    if cfg.backend == "ollama":
        r = requests.post(f"{cfg.base_url.rstrip('/')}/api/chat", timeout=cfg.timeout, json={
            "model": cfg.model, "messages": msgs, "stream": False, "format": sch,
            "options": {"temperature": cfg.temperature, "num_ctx": cfg.num_ctx, "seed": cfg.seed},
            "think": False,
        })
        r.raise_for_status()
        j = r.json()
        content = j["message"]["content"]
        usage = {"input_tokens": j.get("prompt_eval_count"), "output_tokens": j.get("eval_count")}
    elif cfg.backend == "openai":
        headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
        r = requests.post(f"{cfg.base_url.rstrip('/')}/chat/completions", timeout=cfg.timeout, headers=headers,
                          json={"model": cfg.model, "messages": msgs, "temperature": cfg.temperature,
                                "seed": cfg.seed,
                                "response_format": {"type": "json_schema",
                                                    "json_schema": {"name": "labels", "schema": sch, "strict": True}}})
        r.raise_for_status()
        j = r.json()
        content = j["choices"][0]["message"]["content"]
        u = j.get("usage", {}) or {}
        usage = {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")}
    else:
        raise ValueError(cfg.backend)
    return {"content": content, "usage": usage, "latency_s": time.perf_counter() - t0}


def parse_scores(content: str, label_names: list[str], mode: str) -> tuple[np.ndarray, bool]:
    """Converte a resposta em vetor de escores. Devolve (escores, ok)."""
    s = np.zeros(len(label_names))
    idx = {l: j for j, l in enumerate(label_names)}
    low = {l.lower(): j for j, l in enumerate(label_names)}
    try:
        obj = json.loads(content)
        items = obj.get("labels", [])
        for it in items:
            if mode == "labels" or isinstance(it, str):
                lab, conf = (it if isinstance(it, str) else it.get("label")), 1.0
            else:
                lab, conf = it.get("label"), float(it.get("confidence", 100)) / 100
            j = idx.get(lab, low.get(str(lab).lower()))
            if j is not None:
                s[j] = max(s[j], min(max(conf, 0.0), 1.0))
        return s, True
    except (json.JSONDecodeError, AttributeError, TypeError):
        return s, False


class FewShotRetriever:
    """Recupera os k vizinhos mais próximos (TF-IDF, cosseno) dentro do treino do fold."""

    def __init__(self, texts, label_sets, fold, k):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.k, self.fold, self.label_sets, self.texts = k, fold, label_sets, texts
        self.X = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2)).fit_transform(texts)

    def shots(self, i):
        sims = (self.X[i] @ self.X.T).toarray().ravel()
        sims[self.fold == self.fold[i]] = -np.inf       # só textos de treino deste fold
        top = np.argsort(-sims)[: self.k]
        return [(self.texts[j], self.label_sets[j]) for j in top[::-1]]  # mais parecido por último


def run_llm(cfg: LLMConfig, texts, Y, fold, ids, label_names, variant, limit: int | None = None,
            log=print) -> FoldPredictions:
    cache = JsonlCache(RESULTS / "cache" / variant / f"{cfg.run_name}.jsonl")
    label_sets = [[label_names[j] for j in np.flatnonzero(r)] for r in Y]
    retr = FewShotRetriever(texts, label_sets, fold, cfg.shots) if cfg.shots > 0 else None
    todo = [i for i in range(len(texts)) if str(ids[i]) not in cache]
    if limit is not None:
        todo = todo[:limit]
    log(f"[{cfg.run_name}/{variant}] {len(todo)} chamadas pendentes ({len(cache.data)} em cache)")

    def job(i):
        msgs = build_messages(texts[i], label_names, cfg, retr.shots(i) if retr else ())
        for attempt in range(3):
            try:
                out = call_llm(msgs, label_names, cfg)
                cache.put(str(ids[i]), out)
                return
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    cache.put(str(ids[i]), {"content": "", "error": repr(e), "usage": {}, "latency_s": None})
                time.sleep(2 ** attempt)

    t0 = time.perf_counter()
    if cfg.workers > 1:
        with ThreadPoolExecutor(cfg.workers) as ex:
            for n, _ in enumerate(as_completed([ex.submit(job, i) for i in todo])):
                if n % 100 == 0:
                    log(f"  {n}/{len(todo)}")
    else:
        for n, i in enumerate(todo):
            job(i)
            if n % 50 == 0:
                log(f"  {n}/{len(todo)} ({time.perf_counter() - t0:.0f}s)")
    return collect_llm(cfg, ids, fold, label_names, variant, cache)


def collect_llm(cfg, ids, fold, label_names, variant, cache=None) -> FoldPredictions:
    cache = cache or JsonlCache(RESULTS / "cache" / variant / f"{cfg.run_name}.jsonl")
    S = np.zeros((len(ids), len(label_names)))
    ok, missing, lat, tin, tout = 0, 0, [], 0, 0
    for i, t in enumerate(ids):
        r = cache.get(str(t))
        if r is None:
            missing += 1
            continue
        S[i], good = parse_scores(r.get("content", ""), label_names, cfg.mode)
        ok += good
        if r.get("latency_s"):
            lat.append(r["latency_s"])
        tin += (r.get("usage") or {}).get("input_tokens") or 0
        tout += (r.get("usage") or {}).get("output_tokens") or 0
    tidx, tsc = zero_shot_tune_sets(S, fold)
    meta = {"family": "llm", "config": {k: v for k, v in asdict(cfg).items() if k != "api_key"},
            "valid_json_rate": ok / max(1, len(ids) - missing), "missing": missing,
            "latency_s_mean": float(np.mean(lat)) if lat else None,
            "input_tokens_total": tin, "output_tokens_total": tout}
    return FoldPredictions(cfg.run_name, variant, label_names, ids, fold, S, tidx, tsc, meta)
