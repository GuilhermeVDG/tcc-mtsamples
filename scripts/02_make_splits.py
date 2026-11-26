"""Etapa 2: gera e salva os folds de todas as variantes."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mtml import data as D  # noqa: E402
from mtml import splits as SP  # noqa: E402
from mtml.paths import TABLES  # noqa: E402


def main():
    for v in ("A", "B"):
        ds = D.load_multilabel(v)
        f = SP.multilabel_folds(ds.Y)
        SP.save_folds(f"ml_{v}", ds.ids, f)
        bal = SP.label_balance_report(ds.Y, f)
        dev = np.abs(bal - ds.Y.mean(0)).max()
        print(f"variante {v}: {ds.n} textos, folds {np.bincount(f)}, desvio máx. de prevalência {dev:.4f}, "
              f"vazamento={SP.check_no_leakage(ds.ids, f)}")
        pd.DataFrame(bal, columns=ds.label_names).to_csv(TABLES / f"fold_balance_{v}.csv", index_label="fold")

    raw = D.load_raw()
    s0 = D.build_single_original(raw)
    f_rec = SP.single_folds(s0.y)                    # por registro: COM vazamento
    f_grp = SP.single_folds(s0.y, groups=s0.ids)     # por texto: SEM vazamento
    rec_ids = raw["record_id"].astype(str).to_numpy()
    SP.save_folds("s0_records", rec_ids, f_rec)
    SP.save_folds("s0_grouped", rec_ids, f_grp)
    print("S0 por registro: textos em mais de um fold =", SP.check_no_leakage(s0.ids, f_rec))
    print("S0 agrupado:     textos em mais de um fold =", SP.check_no_leakage(s0.ids, f_grp))

    corpus = D.build_corpus(raw)
    for lvl in ("C1", "C2"):
        sl = D.build_single_curated(corpus, lvl)
        SP.save_folds(f"single_{lvl}", sl.ids, SP.single_folds(sl.y))


if __name__ == "__main__":
    main()
