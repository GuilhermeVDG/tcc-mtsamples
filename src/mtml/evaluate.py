"""Avaliação unificada: aplica as estratégias de decisão a qualquer
FoldPredictions e produz as tabelas usadas na monografia."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .decision import STRATEGIES, apply_strategy
from .metrics import brier, ece, is_probabilistic, multilabel_report, per_label_f1
from .predictions import FoldPredictions


def evaluate(fp: FoldPredictions, Y: np.ndarray, strategies=STRATEGIES) -> pd.DataFrame:
    assert list(fp.label_names) and fp.scores.shape == Y.shape, "predições e rótulos não batem"
    if np.isnan(fp.scores).any():
        raise ValueError(f"{fp.model}: há folds sem predição (rode todos os folds)")
    prob = is_probabilistic(fp.scores)
    rows = []
    for st in strategies if prob else ["raw"]:
        P, th = apply_strategy(fp, Y, st if st != "raw" else "t0.5")
        r = multilabel_report(Y, P)
        per_fold = [f1_score(Y[fp.fold == k], P[fp.fold == k], average="macro", zero_division=0)
                    for k in range(fp.n_folds)]
        r.update({"macro_f1_fold_mean": float(np.mean(per_fold)), "macro_f1_fold_sd": float(np.std(per_fold, ddof=1))})
        if prob:
            r.update({"brier": brier(Y, fp.scores), "ece": ece(Y, fp.scores)})
        rows.append({"model": fp.model, "variant": fp.variant, "family": fp.meta.get("family"),
                     "strategy": st, **r})
    return pd.DataFrame(rows)


def best_strategy_table(df: pd.DataFrame, metric: str = "macro_f1") -> pd.DataFrame:
    idx = df.groupby(["variant", "model"])[metric].idxmax()
    return df.loc[idx].sort_values(["variant", metric], ascending=[True, False])


def per_label_table(fps: dict[str, FoldPredictions], Y: np.ndarray, strategy: str) -> pd.DataFrame:
    cols = {}
    names = None
    for name, fp in fps.items():
        P, _ = apply_strategy(fp, Y, strategy)
        cols[name] = per_label_f1(Y, P)
        names = fp.label_names
    df = pd.DataFrame(cols, index=names)
    df.insert(0, "support", Y.sum(0))
    return df


def confusion_pairs(Y: np.ndarray, P: np.ndarray, names: list[str], top: int = 15) -> pd.DataFrame:
    """Pares (rótulo esquecido, rótulo atribuído no lugar) dentro do mesmo
    documento: a 'matriz de confusão' útil no caso multirrótulo."""
    from collections import Counter

    c = Counter()
    for y, p in zip(Y, P):
        fn = np.flatnonzero((y == 1) & (p == 0))
        fp = np.flatnonzero((y == 0) & (p == 1))
        for a in fn:
            for b in fp:
                c[(names[a], names[b])] += 1
    return pd.DataFrame([{"esquecido": a, "atribuido": b, "docs": n} for (a, b), n in c.most_common(top)])


def hard_documents(Y: np.ndarray, preds: dict[str, np.ndarray], ids, texts, names, top: int = 30) -> pd.DataFrame:
    """Documentos em que TODOS os modelos erram o conjunto: candidatos a ruído de rótulo."""
    wrong = np.vstack([(P != Y).any(1) for P in preds.values()]).all(0)
    rows = []
    for i in np.flatnonzero(wrong)[:top]:
        rows.append({"id": ids[i], "verdadeiro": [names[j] for j in np.flatnonzero(Y[i])],
                     **{m: [names[j] for j in np.flatnonzero(P[i])] for m, P in preds.items()},
                     "inicio_do_texto": texts[i][:200]})
    return pd.DataFrame(rows)


def fold_scores(fp: FoldPredictions, Y: np.ndarray, strategy: str) -> np.ndarray:
    P, _ = apply_strategy(fp, Y, strategy)
    return np.array([f1_score(Y[fp.fold == k], P[fp.fold == k], average="macro", zero_division=0)
                     for k in range(fp.n_folds)])
