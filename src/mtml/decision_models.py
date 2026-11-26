"""Modelos de decisão tipados ("System One"): Jev, Clef, Strands Decider.

Família recente (set./out. de 2026) de modelos que não geram texto: recebem um
ESTADO (o documento) e um conjunto de PERGUNTAS TIPADAS e devolvem, numa única
passada, uma probabilidade para cada resposta permitida:
    noul    pergunta sim/não -> P(sim) em [0, 1]
    choice  escolha entre opções -> distribuição de probabilidade sobre as opções
    score   posição numa escala ordinal

Modelos e como acessá-los (ver docs/modelos_de_decisao.md). Use os PRESETS:
    jev       Jev (TypeSafe AI), fechado. POST https://api.typesafe.ai/v1/systemone,
              cabeçalho Authorization: Bearer $TYPESAFE_API_KEY, campo "model"
              (fixado em jev-1.14.0 para reprodutibilidade). Contexto: 64k tokens por
              requisição e 32k por pergunta; sem limite fixo de perguntas.
    strands   Strands Decider (AWS Strands Labs), pesos abertos Apache 2.0, local:
              `pip install strands-decider` e `strands-decider serve <checkpoint> --port 8000`,
              endpoint http://127.0.0.1:8000/v1/systemone.
    jev_cf    Jev pelo Workers AI da Cloudflare: POST .../accounts/<id>/ai/run com
              {"model": "typesafe/jev", "input": {"state", "questions"}}.

Formulação multirrótulo usada aqui: uma pergunta `noul` POR RÓTULO, todas na
mesma requisição (o documento é lido uma vez). Isso equivale a um Binary
Relevance zero-shot com probabilidades, de modo que as mesmas estratégias de
decisão dos modelos clássicos (limiar global, por rótulo, +min1) se aplicam.
Opcionalmente uma pergunta `choice` única sobre todos os rótulos também é
enviada, para comparar com a formulação de classe única.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass

import numpy as np
import requests

from . import labels as LB
from .cache import JsonlCache
from .paths import RESULTS
from .predictions import FoldPredictions, zero_shot_tune_sets


PRESETS = {
    "jev": {"model": "jev-1.14.0", "backend": "systemone", "base_url": "https://api.typesafe.ai/v1",
            "path": "/systemone", "api_key_env": "TYPESAFE_API_KEY", "name": "jev", "workers": 4},
    "strands": {"model": "StrandsAgents/strands-decider-2B-hobson-v19", "backend": "systemone",
                "base_url": "http://127.0.0.1:8000/v1", "path": "/systemone", "name": "strands2b"},
    "strands_v2": {"model": "StrandsAgents/strands-decider-E2B-gemma4-v2-2611", "backend": "systemone",
                   "base_url": "http://127.0.0.1:8000/v1", "path": "/systemone", "name": "strands_e2b_v2"},
    "jev_cf": {"model": "typesafe/jev", "backend": "cloudflare", "api_key_env": "CLOUDFLARE_API_TOKEN",
               "name": "jev_cf", "workers": 4},
}

# preço publicado do Jev (US$ por milhão de tokens de entrada; saída gratuita)
JEV_USD_PER_MTOK = 0.042


@dataclass
class DecisionModelConfig:
    model: str = "StrandsAgents/strands-decider-2B-hobson-v19"
    backend: str = "systemone"          # systemone (Jev direto ou Strands local) | cloudflare
    base_url: str = "http://127.0.0.1:8000/v1"
    path: str = "/systemone"
    api_key_env: str | None = None      # nome da variável de ambiente com a chave
    account_id_env: str = "CLOUDFLARE_ACCOUNT_ID"
    question_style: str = "membership"  # membership | topic (ver build_questions)
    with_criteria: bool = False         # campo `criteria` no noul (aceito pelo Jev; verificar no Strands)
    add_choice: bool = True             # também envia uma pergunta choice sobre todos os rótulos
    max_chars: int = 12000
    workers: int = 1
    timeout: int = 120
    name: str | None = None

    @property
    def run_name(self) -> str:
        base = self.name or self.model.split("/")[-1].replace(":", "-")
        return f"dm_{base}_{self.question_style}"


def _qid(j: int) -> str:
    return f"l{j:02d}"


def build_questions(label_names: list[str], cfg: DecisionModelConfig) -> dict:
    """Perguntas formuladas para que um valor alto signifique SIM (recomendação
    da documentação do Jev).

    Estilos (ablação inspirada em "Labels Override Definitions in Jev-Style
    Typed Decision Models", 2026):
        membership  nome do rótulo + descrição;
        name_only   só o nome do rótulo;
        topic       só a descrição, sem o nome do rótulo.
    """
    qs = {}
    for j, l in enumerate(label_names):
        desc = LB.describe(l)
        if cfg.question_style == "membership":
            ins = f"This medical transcription belongs to the medical category '{l}' ({desc})."
        elif cfg.question_style == "name_only":
            ins = f"This medical transcription belongs to the medical category '{l}'."
        elif cfg.question_style == "topic":
            ins = f"This medical transcription is about {desc}."
        else:
            raise ValueError(cfg.question_style)
        q = {"type": "noul", "instructions": ins}
        if cfg.with_criteria:
            q["criteria"] = {"true": f"The document is clearly related to {l}: {desc}.",
                             "false": f"The document is not related to {l}."}
        qs[_qid(j)] = q
    if cfg.add_choice:
        qs["main"] = {"type": "choice",
                      "instructions": "Which medical category best describes this medical transcription?",
                      "criteria": {l: LB.describe(l) for l in label_names}}
    return qs


class RateLimited(Exception):
    def __init__(self, wait: float):
        super().__init__(f"429, aguardar {wait:.1f}s")
        self.wait = wait


def call_decision_model(state: str, questions: dict, cfg: DecisionModelConfig) -> dict:
    key = os.environ.get(cfg.api_key_env) if cfg.api_key_env else None
    if cfg.api_key_env and not key:
        raise RuntimeError(f"variável de ambiente {cfg.api_key_env} não definida")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    t0 = time.perf_counter()
    if cfg.backend == "systemone":
        body = {"model": cfg.model, "state": state, "questions": questions}
        r = requests.post(cfg.base_url.rstrip("/") + cfg.path, json=body, headers=headers, timeout=cfg.timeout)
    elif cfg.backend == "cloudflare":
        acc = os.environ[cfg.account_id_env]
        url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run"
        body = {"model": cfg.model, "input": {"state": state, "questions": questions}}
        r = requests.post(url, json=body, headers=headers, timeout=cfg.timeout)
    else:
        raise ValueError(cfg.backend)
    if r.status_code == 429:
        raise RateLimited(float(r.headers.get("retry-after", 5)))
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    j = r.json()
    if cfg.backend == "cloudflare":
        j = j.get("result", j)
    return {"response": j, "latency_s": time.perf_counter() - t0}


def parse_answers(resp: dict, label_names: list[str]) -> tuple[np.ndarray, np.ndarray | None]:
    """Devolve (escores noul por rótulo, probabilidades do choice ou None)."""
    ans = resp.get("answers", {})
    s = np.full(len(label_names), np.nan)
    for j in range(len(label_names)):
        a = ans.get(_qid(j))
        if isinstance(a, dict) and a.get("noul") is not None:
            s[j] = float(a["noul"])
    ch = None
    a = ans.get("main")
    if isinstance(a, dict) and a.get("probabilities"):
        ch = np.array([float(a["probabilities"].get(l, 0.0)) for l in label_names])
    return s, ch


def run_decision_model(cfg: DecisionModelConfig, texts, Y, fold, ids, label_names, variant,
                       limit: int | None = None, log=print) -> tuple[FoldPredictions, FoldPredictions | None]:
    cache = JsonlCache(RESULTS / "cache" / variant / f"{cfg.run_name}.jsonl")
    questions = build_questions(label_names, cfg)
    todo = [i for i in range(len(texts)) if str(ids[i]) not in cache
            or "error" in cache.get(str(ids[i]))]
    if limit is not None:
        todo = todo[:limit]
    log(f"[{cfg.run_name}/{variant}] {len(todo)} requisições pendentes, {len(questions)} perguntas cada")

    def job(i):
        for attempt in range(6):
            try:
                out = call_decision_model(texts[i][: cfg.max_chars], questions, cfg)
                cache.put(str(ids[i]), out)
                return
            except RateLimited as e:
                time.sleep(e.wait)
            except Exception as e:  # noqa: BLE001
                if attempt == 5:
                    cache.put(str(ids[i]), {"error": repr(e)})
                    log(f"  erro em {ids[i]}: {e!r}")
                    return
                time.sleep(2 ** attempt)

    t0 = time.perf_counter()
    if cfg.workers > 1:
        with ThreadPoolExecutor(cfg.workers) as ex:
            for n, _ in enumerate(as_completed([ex.submit(job, i) for i in todo])):
                if n % 100 == 0:
                    log(f"  {n}/{len(todo)} ({time.perf_counter() - t0:.0f}s)")
    else:
        for n, i in enumerate(todo):
            job(i)
            if n % 100 == 0:
                log(f"  {n}/{len(todo)} ({time.perf_counter() - t0:.0f}s)")
    return collect_decision_model(cfg, ids, fold, label_names, variant, cache)


def collect_decision_model(cfg, ids, fold, label_names, variant, cache=None):
    cache = cache or JsonlCache(RESULTS / "cache" / variant / f"{cfg.run_name}.jsonl")
    S = np.zeros((len(ids), len(label_names)))
    C = np.zeros_like(S)
    has_choice, missing, lat, tin = False, 0, [], 0
    for i, t in enumerate(ids):
        r = cache.get(str(t))
        if r is None or "response" not in r:
            missing += 1
            continue
        s, ch = parse_answers(r["response"], label_names)
        S[i] = np.nan_to_num(s, nan=0.0)
        if ch is not None:
            C[i], has_choice = ch, True
        lat.append(r.get("latency_s") or np.nan)
        tin += ((r["response"].get("usage") or {}).get("input_tokens") or 0)
    models_seen = sorted({(cache.get(str(t)) or {}).get("response", {}).get("model", "?") for t in ids
                          if cache.get(str(t)) and "response" in cache.get(str(t))})
    meta = {"family": "decision_model", "config": asdict(cfg), "missing": missing,
            "model_versions": models_seen,
            "latency_s_mean": float(np.nanmean(lat)) if lat else None, "input_tokens_total": tin,
            "inference_ms_per_doc": round(1000 * float(np.nanmean(lat)), 1) if lat else None}
    if "jev" in cfg.model:
        meta["cost_usd"] = round(tin * JEV_USD_PER_MTOK / 1e6, 4)
    tidx, tsc = zero_shot_tune_sets(S, fold)
    fp = FoldPredictions(cfg.run_name + "_noul", variant, label_names, ids, fold, S, tidx, tsc, meta)
    fc = None
    if has_choice:
        tidx, tsc = zero_shot_tune_sets(C, fold)
        fc = FoldPredictions(cfg.run_name + "_choice", variant, label_names, ids, fold, C, tidx, tsc, meta)
    return fp, fc
