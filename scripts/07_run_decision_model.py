"""Etapa 7: modelos de decisão tipados (Jev, Strands Decider).

Jev pela API da TypeSafe (chave em TYPESAFE_API_KEY; não precisa de GPU):
  python scripts/07_run_decision_model.py --preset jev --estimate      # só estima tokens e custo
  python scripts/07_run_decision_model.py --preset jev --limit 20      # teste com 20 notas
  python scripts/07_run_decision_model.py --preset jev                 # execução completa

Strands Decider local (antes: strands-decider serve <checkpoint> --port 8000):
  python scripts/07_run_decision_model.py --preset strands             # v1 2B, cabe numa T4
  python scripts/07_run_decision_model.py --preset strands_v2          # v2 E2B, GPU de 24 GB

Ablação do enunciado das perguntas (rodar com --no-choice para economizar):
  --question-style name_only | topic

Qualquer campo do preset pode ser sobrescrito (--model, --base-url, --workers ...).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from mtml import data as D  # noqa: E402
from mtml import splits as SP  # noqa: E402
from mtml.decision_models import (JEV_USD_PER_MTOK, PRESETS, DecisionModelConfig,  # noqa: E402
                                  build_questions, run_decision_model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS), default="strands")
    ap.add_argument("--model")
    ap.add_argument("--name")
    ap.add_argument("--base-url")
    ap.add_argument("--api-key-env")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--question-style", default="membership", choices=["membership", "name_only", "topic"])
    ap.add_argument("--with-criteria", action="store_true")
    ap.add_argument("--no-choice", action="store_true")
    ap.add_argument("--variant", default="B")
    ap.add_argument("--max-chars", type=int, default=12000)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--estimate", action="store_true", help="estima tokens e custo e sai")
    args = ap.parse_args()

    kw = dict(PRESETS[args.preset])
    for k in ("model", "name", "base_url", "api_key_env", "workers"):
        v = getattr(args, k)
        if v is not None:
            kw[k] = v
    cfg = DecisionModelConfig(**kw, question_style=args.question_style, with_criteria=args.with_criteria,
                              add_choice=not args.no_choice, max_chars=args.max_chars)
    ds = D.load_multilabel(args.variant)
    fold = SP.load_folds(f"ml_{args.variant}", ds.ids)

    if args.estimate:
        q = build_questions(ds.label_names, cfg)
        q_chars = sum(len(v.get("instructions", "")) + len(str(v.get("criteria", ""))) for v in q.values())
        doc_chars = np.array([min(len(t), cfg.max_chars) for t in ds.texts])
        tokens = (doc_chars + q_chars).sum() / 4          # aproximação: 4 caracteres por token
        print(f"{ds.n} notas, {len(q)} perguntas por nota")
        print(f"~{tokens / 1e6:.2f} M tokens de entrada (estimativa grosseira)")
        if "jev" in cfg.model:
            print(f"custo estimado no Jev: US$ {tokens * JEV_USD_PER_MTOK / 1e6:.2f}")
        return

    fp, fc = run_decision_model(cfg, ds.texts, ds.Y, fold, ds.ids, ds.label_names, args.variant,
                                limit=args.limit)
    print({k: fp.meta.get(k) for k in ("missing", "model_versions", "latency_s_mean", "input_tokens_total", "cost_usd")})
    if fp.meta["missing"] == 0:
        print("salvo em", fp.save())
        if fc is not None:
            print("salvo em", fc.save())
    else:
        print(f"faltam {fp.meta['missing']} notas; rode de novo para continuar (o cache é preservado)")


if __name__ == "__main__":
    main()
