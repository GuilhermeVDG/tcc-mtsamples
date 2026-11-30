"""Etapa 9: cruza a auditoria manual com as predições dos modelos.

Para cada problema apontado pelo revisor (rótulo incorreto ou faltante),
verifica se o modelo concorda com o revisor (não previu o rótulo incorreto ou
previu o faltante) e recalcula as métricas na amostra auditada com os rótulos
corrigidos. Roda para todos os modelos completos em results/preds/B.

Uso:  python scripts/09_audit_vs_models.py   (depois de make_audit_sample.py --score)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from mtml import data as D  # noqa: E402
from mtml.decision import apply_strategy  # noqa: E402
from mtml.metrics import is_probabilistic  # noqa: E402
from mtml.paths import ROOT, TABLES  # noqa: E402
from mtml.predictions import FoldPredictions, available_models  # noqa: E402

STRATEGY = "per_label+min1"


def main():
    B = D.load_multilabel("B")
    pos = {t: i for i, t in enumerate(B.ids)}
    problems = pd.read_csv(TABLES / "audit_problems.csv")
    audit = pd.read_excel(ROOT / "data" / "audit" / "audit_sample.xlsx").fillna("")
    rows_idx = [pos[t] for t in audit["id"]]
    Y_orig = B.Y[rows_idx]
    Y_corr = Y_orig.copy()
    audit_pos = {t: k for k, t in enumerate(audit["id"])}
    for _, r in problems.iterrows():
        Y_corr[audit_pos[r["id"]], B.label_names.index(r["rotulo"])] = 0 if r["tipo"] == "incorreto" else 1
    out = []
    for m in available_models("B"):
        fp = FoldPredictions.load("B", m)
        if np.isnan(fp.scores).any():
            continue
        P, _ = apply_strategy(fp, B.Y, STRATEGY if is_probabilistic(fp.scores) else "t0.5")
        agree = 0
        for _, r in problems.iterrows():
            pred = P[pos[r["id"]], B.label_names.index(r["rotulo"])]
            agree += int(pred == 0) if r["tipo"] == "incorreto" else int(pred == 1)
        Pa = P[rows_idx]
        out.append({
            "model": m, "problemas": len(problems), "concorda_com_auditor": agree,
            "micro_f1_amostra_original": f1_score(Y_orig, Pa, average="micro", zero_division=0),
            "micro_f1_amostra_corrigida": f1_score(Y_corr, Pa, average="micro", zero_division=0),
            "exact_amostra_original": float((Y_orig == Pa).all(1).mean()),
            "exact_amostra_corrigida": float((Y_corr == Pa).all(1).mean()),
        })
    tab = pd.DataFrame(out).sort_values("concorda_com_auditor", ascending=False)
    tab.to_csv(TABLES / "audit_vs_models.csv", index=False)
    print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
