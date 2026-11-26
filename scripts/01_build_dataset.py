"""Etapa 1: constrói e documenta as versões do corpus.

Uso:  python scripts/01_build_dataset.py [--download]
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from mtml import data as D  # noqa: E402
from mtml.paths import DATA_PROCESSED, RAW_CSV, RAW_MIRROR_URL, TABLES, ensure_dirs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="baixa o CSV da cópia pública se não existir")
    ap.add_argument("--min-count", type=int, default=20)
    args = ap.parse_args()
    ensure_dirs()
    if not RAW_CSV.exists():
        if not args.download:
            sys.exit(f"{RAW_CSV} não encontrado. Rode com --download ou copie o CSV do Kaggle.")
        print("baixando", RAW_MIRROR_URL)
        urllib.request.urlretrieve(RAW_MIRROR_URL, RAW_CSV)

    raw = D.load_raw()
    corpus = D.build_corpus(raw)
    stats = D.corpus_stats(raw, corpus)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    (DATA_PROCESSED / "corpus_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    corpus.to_json(DATA_PROCESSED / "corpus_dedup.jsonl", orient="records", lines=True, force_ascii=False)

    rows = []
    for v in ("A", "B"):
        ds = D.build_multilabel(corpus, v, args.min_count)
        D.save_multilabel(ds)
        s = ds.summary()
        rows.append({k: s[k] for k in ("variant", "texts", "labels", "cardinality", "density",
                                        "distinct_labelsets", "single_label_share", "coverage")})
        freq = pd.Series(ds.Y.sum(0), index=ds.label_names).sort_values(ascending=False)
        freq.rename("textos").to_csv(TABLES / f"label_freq_{v}.csv")
    for lvl in ("C1", "C2"):
        sl = D.build_single_curated(corpus, lvl, args.min_count)
        pd.DataFrame({"id": sl.ids, "label": [sl.class_names[i] for i in sl.y]}).to_csv(
            DATA_PROCESSED / f"single_{lvl}.csv", index=False)
        s = sl.summary()
        rows.append({"variant": lvl, "texts": s["instances"], "labels": s["classes"],
                     "cardinality": 1.0, "coverage": s["coverage"]})
    s0 = D.build_single_original(raw)
    rows.append({"variant": "S0", "texts": s0.n, "labels": len(s0.class_names), "cardinality": 1.0,
                 "coverage": 1.0})
    tab = pd.DataFrame(rows)
    tab.to_csv(TABLES / "dataset_variants.csv", index=False)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
