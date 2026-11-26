"""Etapa 6: LLMs generativos zero-shot e few-shot.

Com Ollama rodando (local ou no Colab):
  python scripts/06_run_llm.py --model qwen3:8b --shots 0
  python scripts/06_run_llm.py --model qwen3:8b --shots 3 --mode confidence
Servidor compatível com OpenAI (vLLM, LM Studio, OpenRouter):
  python scripts/06_run_llm.py --backend openai --base-url http://localhost:8000/v1 --model <nome>
Use --limit 20 para um teste rápido antes da execução completa.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mtml import data as D  # noqa: E402
from mtml import splits as SP  # noqa: E402
from mtml.llm import LLMConfig, run_llm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--backend", default="ollama", choices=["ollama", "openai"])
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--mode", default="labels", choices=["labels", "confidence"])
    ap.add_argument("--variant", default="B")
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    ds = D.load_multilabel(args.variant)
    fold = SP.load_folds(f"ml_{args.variant}", ds.ids)
    cfg = LLMConfig(model=args.model, backend=args.backend, base_url=args.base_url,
                    api_key=os.environ.get(args.api_key_env) if args.api_key_env else None,
                    shots=args.shots, mode=args.mode, max_chars=args.max_chars, num_ctx=args.num_ctx,
                    workers=args.workers)
    fp = run_llm(cfg, ds.texts, ds.Y, fold, ds.ids, ds.label_names, args.variant, limit=args.limit)
    if fp.meta["missing"] == 0:
        print("completo, salvo em", fp.save())
    else:
        print(f"faltam {fp.meta['missing']} documentos; rode de novo para continuar (cache preservado)")
    print({k: fp.meta[k] for k in ("valid_json_rate", "latency_s_mean", "input_tokens_total", "output_tokens_total")})


if __name__ == "__main__":
    main()
