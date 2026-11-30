"""Gera a planilha de auditoria manual (Objetivo a).

Amostra estratificada: `per_label` textos por rótulo da variante B (sem
repetição), mais textos sorteados aleatoriamente, até `n`. Para cada texto a
planilha traz os rótulos atuais e colunas para o revisor marcar rótulos
incorretos e rótulos faltantes.

Saída: data/audit/audit_sample.xlsx  (e .csv)
Depois de preenchida, `python scripts/make_audit_sample.py --score` calcula as
taxas de rótulo incorreto e faltante com intervalo de confiança (Wilson).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mtml import data as D  # noqa: E402
from mtml.paths import ROOT  # noqa: E402

OUT = ROOT / "data" / "audit"


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def make(n: int, per_label: int, seed: int):
    ds = D.load_multilabel("B")
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for j in rng.permutation(ds.n_labels):
        pos = [i for i in np.flatnonzero(ds.Y[:, j]) if i not in chosen]
        chosen += list(rng.choice(pos, min(per_label, len(pos)), replace=False))
    rest = [i for i in rng.permutation(ds.n) if i not in chosen]
    chosen += rest[: max(0, n - len(chosen))]
    chosen = chosen[:n]
    corpus = pd.read_json(ROOT / "data" / "processed" / "corpus_dedup.jsonl", lines=True).set_index("text_id")
    rows = []
    for i in chosen:
        tid = ds.ids[i]
        rows.append({
            "id": tid,
            "description": corpus.loc[tid, "description"],
            "labels_original_all": "; ".join(corpus.loc[tid, "labels_all"]),
            "labels_B": "; ".join(ds.label_sets()[i]),
            "text": ds.texts[i][:3000],
            "rotulos_incorretos": "",       # rótulos de labels_B que NÃO se aplicam (separe com ;)
            "rotulos_faltantes": "",        # especialidades da lista B que faltam (separe com ;)
            "confianca_revisor": "",        # alta / media / baixa
            "observacoes": "",
        })
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "audit_sample.csv", index=False)
    with pd.ExcelWriter(OUT / "audit_sample.xlsx", engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="auditoria", index=False)
        pd.DataFrame({"rotulos_validos_B": ds.label_names}).to_excel(xw, sheet_name="rotulos", index=False)
        ws = xw.sheets["auditoria"]
        widths = {"A": 16, "B": 40, "C": 30, "D": 30, "E": 90, "F": 28, "G": 28, "H": 14, "I": 30}
        for col, w in widths.items():
            ws.column_dimensions[col].width = w
        ws.freeze_panes = "B2"
    print(f"{len(df)} textos em {OUT / 'audit_sample.xlsx'}")


def _split(x) -> set[str]:
    return {t.strip() for t in str(x).split(";") if t.strip() and t.strip().lower() != "nan"}


def score():
    """Pontua a auditoria manual preenchida em audit_sample.xlsx."""
    path = OUT / "audit_sample.xlsx"
    df = pd.read_excel(path, sheet_name="auditoria").fillna("")
    n_assigned = sum(len(_split(s)) for s in df["labels_B"])
    wrong = sum(len(_split(s)) for s in df["rotulos_incorretos"])
    missing = sum(len(_split(s)) for s in df["rotulos_faltantes"])
    docs_any = sum(bool(_split(a) or _split(b)) for a, b in zip(df["rotulos_incorretos"], df["rotulos_faltantes"]))
    print(f"planilha: {path.name}")
    print(f"documentos: {len(df)} | rótulos atribuídos: {n_assigned}")
    lo, hi = wilson(wrong, n_assigned)
    print(f"rótulos incorretos: {wrong} ({wrong / n_assigned:.1%}, IC95% {lo:.1%} a {hi:.1%})")
    print(f"rótulos faltantes: {missing} ({missing / len(df):.3f} por documento)")
    lo, hi = wilson(docs_any, len(df))
    print(f"documentos com algum problema: {docs_any} ({docs_any / len(df):.1%}, IC95% {lo:.1%} a {hi:.1%})")
    # resumo para a monografia
    from mtml.paths import TABLES
    import json as _json

    TABLES.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, r in df.iterrows():
        for l in _split(r["rotulos_incorretos"]):
            rows.append({"id": r["id"], "tipo": "incorreto", "rotulo": l, "labels_B": r["labels_B"],
                         "confianca": r["confianca_revisor"], "observacao": r["observacoes"]})
        for l in _split(r["rotulos_faltantes"]):
            rows.append({"id": r["id"], "tipo": "faltante", "rotulo": l, "labels_B": r["labels_B"],
                         "confianca": r["confianca_revisor"], "observacao": r["observacoes"]})
    pd.DataFrame(rows).to_csv(TABLES / "audit_problems.csv", index=False)
    w_lo, w_hi = wilson(wrong, n_assigned)
    d_lo, d_hi = wilson(docs_any, len(df))
    _json.dump({"documentos": len(df), "rotulos_atribuidos": n_assigned, "incorretos": wrong,
                "taxa_incorreto": wrong / n_assigned, "ic95_incorreto": [w_lo, w_hi], "faltantes": missing,
                "faltantes_por_doc": missing / len(df), "docs_com_problema": docs_any,
                "taxa_docs": docs_any / len(df), "ic95_docs": [d_lo, d_hi],
                "confianca": df["confianca_revisor"].astype(str).str.strip().value_counts().to_dict()},
               open(TABLES / "audit_summary.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--per-label", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    score() if a.score else make(a.n, a.per_label, a.seed)
