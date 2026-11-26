"""Etapa 5: fine-tuning multirrótulo (GPU; feito para o Colab).

Exemplos:
  python scripts/05_run_transformer.py --model clinicalbert --strategy head --variant B
  python scripts/05_run_transformer.py --model biobert --strategy chunks_max --batch-size 4 --grad-accum 4
  python scripts/05_run_transformer.py --model clinicalbert --strategy head --folds 0 1   # retoma depois
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mtml import data as D  # noqa: E402
from mtml import splits as SP  # noqa: E402
from mtml.predictions import FoldPredictions  # noqa: E402
from mtml.transformers_ml import TransformerConfig, run_transformer_cv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="clinicalbert")
    ap.add_argument("--strategy", default="head", choices=["head", "head_tail", "chunks_max", "chunks_mean"])
    ap.add_argument("--variant", default="B")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--max-chunks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--no-fp16", action="store_true")
    args = ap.parse_args()
    ds = D.load_multilabel(args.variant)
    fold = SP.load_folds(f"ml_{args.variant}", ds.ids)
    cfg = TransformerConfig(model=args.model, strategy=args.strategy, max_length=args.max_length,
                            max_chunks=args.max_chunks, epochs=args.epochs, batch_size=args.batch_size,
                            grad_accum=args.grad_accum, lr=args.lr, fp16=not args.no_fp16)
    partial = None
    try:
        partial = FoldPredictions.load(args.variant, cfg.run_name)
        print("retomando; folds já feitos:", partial.meta.get("folds_done"))
    except FileNotFoundError:
        pass
    run_transformer_cv(cfg, ds.texts, ds.Y, fold, ds.ids, ds.label_names, args.variant,
                       folds_to_run=args.folds, partial=partial)


if __name__ == "__main__":
    main()
