"""Etapa 4: formulação de classe única, para quantificar o efeito da
formulação e do vazamento (Objetivo específico e).

Cenários (todos com TF-IDF + LinearSVC, mesmos hiperparâmetros):
  S0-registros  40 classes, divisão por registro (COM vazamento)
  S0-agrupado   40 classes, divisão por texto (SEM vazamento)
  C1            19 classes curadas
  C2            17 classes curadas, sem General Medicine e Surgery
  B-top1        modelo multirrótulo br_svm na variante B forçado a 1 rótulo,
                avaliado contra o conjunto completo de rótulos (acerto se o
                rótulo previsto está entre os verdadeiros)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mtml import data as D  # noqa: E402
from mtml import splits as SP  # noqa: E402
from mtml.classical import run_single_label_cv  # noqa: E402
from mtml.metrics import single_label_report  # noqa: E402
from mtml.paths import TABLES  # noqa: E402
from mtml.predictions import FoldPredictions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", action="store_true")
    args = ap.parse_args()
    rows = []
    raw = D.load_raw()
    s0 = D.build_single_original(raw)
    rec_ids = raw["record_id"].astype(str).to_numpy()
    for name in ("s0_records", "s0_grouped"):
        f = SP.load_folds(name, rec_ids)
        p = run_single_label_cv(s0.texts, s0.y, f, args.char)
        r = single_label_report(s0.y, p)
        rows.append({"cenario": "S0-registros (com vazamento)" if name == "s0_records" else "S0-agrupado (sem vazamento)",
                     "textos": s0.n, "classes": len(s0.class_names), **r})
        print(rows[-1])
    corpus = D.build_corpus(raw)
    for lvl in ("C1", "C2"):
        sl = D.build_single_curated(corpus, lvl)
        f = SP.load_folds(f"single_{lvl}", sl.ids)
        p = run_single_label_cv(sl.texts, sl.y, f, args.char)
        rows.append({"cenario": f"{lvl} (curado)", "textos": sl.n, "classes": len(sl.class_names),
                     **single_label_report(sl.y, p)})
        print(rows[-1])
    # multirrótulo forçado a um rótulo
    try:
        ds = D.load_multilabel("B")
        fp = FoldPredictions.load("B", "br_svm")
        top = fp.scores.argmax(1)
        hit = ds.Y[np.arange(ds.n), top] == 1
        rows.append({"cenario": "B multirrótulo, top-1 (acerto se rótulo previsto ∈ verdadeiros)",
                     "textos": ds.n, "classes": ds.n_labels, "accuracy": float(hit.mean())})
    except FileNotFoundError:
        print("rode 03_run_classical.py antes para incluir o cenário B-top1")
    tab = pd.DataFrame(rows)
    tab.to_csv(TABLES / "single_vs_multi.csv", index=False)
    print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
