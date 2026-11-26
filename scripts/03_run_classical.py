"""Etapa 3: baselines clássicos multirrótulo.

Uso:  python scripts/03_run_classical.py --variants A B --models br_lr br_svm cc_lr lp_svm mlknn [--char]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mtml import data as D  # noqa: E402
from mtml import splits as SP  # noqa: E402
from mtml.classical import ClassicalConfig, run_multilabel_cv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["B", "A"])
    ap.add_argument("--models", nargs="+", default=["br_lr", "br_svm", "cc_lr", "lp_svm", "mlknn"])
    ap.add_argument("--char", action="store_true", help="adiciona n-gramas de caracteres")
    args = ap.parse_args()
    for v in args.variants:
        ds = D.load_multilabel(v)
        fold = SP.load_folds(f"ml_{v}", ds.ids)
        for m in args.models:
            cfg = ClassicalConfig(model=m, char=args.char)
            fp = run_multilabel_cv(cfg, ds.texts, ds.Y, fold, ds.ids, ds.label_names, v)
            print("salvo em", fp.save())


if __name__ == "__main__":
    main()
