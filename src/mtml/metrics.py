"""Métricas multirrótulo, por rótulo e de calibração.

Principal: macro-F1. Complementares: micro-F1, F1 por documento (samples),
exact match (subset accuracy) e Hamming loss. Para modelos que devolvem
probabilidades (clássicos, Transformers, modelos de decisão) também medimos
calibração: Brier score e ECE (expected calibration error).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)


def multilabel_report(Y: np.ndarray, P: np.ndarray) -> dict[str, float]:
    """Y e P binários (n x L)."""
    Y = np.asarray(Y).astype(int)
    P = np.asarray(P).astype(int)
    return {
        "macro_f1": f1_score(Y, P, average="macro", zero_division=0),
        "micro_f1": f1_score(Y, P, average="micro", zero_division=0),
        "samples_f1": f1_score(Y, P, average="samples", zero_division=0),
        "exact_match": accuracy_score(Y, P),
        "hamming_loss": hamming_loss(Y, P),
        "macro_precision": precision_score(Y, P, average="macro", zero_division=0),
        "macro_recall": recall_score(Y, P, average="macro", zero_division=0),
        "label_cardinality_pred": float(P.sum(1).mean()),
        "empty_predictions": float((P.sum(1) == 0).mean()),
    }


def per_label_f1(Y: np.ndarray, P: np.ndarray) -> np.ndarray:
    return f1_score(Y, P, average=None, zero_division=0)


def single_label_report(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "macro_f1": f1_score(y, p, average="macro", zero_division=0),
        "micro_f1": f1_score(y, p, average="micro", zero_division=0),
        "weighted_f1": f1_score(y, p, average="weighted", zero_division=0),
        "accuracy": accuracy_score(y, p),
    }


# ---------------------------------------------------------------- calibração
def brier(Y: np.ndarray, S: np.ndarray) -> float:
    """Brier score médio sobre todos os pares (documento, rótulo)."""
    return float(np.mean((np.asarray(S, float) - np.asarray(Y, float)) ** 2))


def ece(Y: np.ndarray, S: np.ndarray, n_bins: int = 15) -> float:
    """ECE com bins de largura igual sobre os pares (documento, rótulo)."""
    y = np.asarray(Y, float).ravel()
    s = np.clip(np.asarray(S, float).ravel(), 0, 1)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(s, bins[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(s[m].mean() - y[m].mean())
    return float(total)


def reliability_curve(Y: np.ndarray, S: np.ndarray, n_bins: int = 10):
    y = np.asarray(Y, float).ravel()
    s = np.clip(np.asarray(S, float).ravel(), 0, 1)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(s, bins[1:-1]), 0, n_bins - 1)
    conf, acc, cnt = [], [], []
    for b in range(n_bins):
        m = idx == b
        conf.append(s[m].mean() if m.any() else np.nan)
        acc.append(y[m].mean() if m.any() else np.nan)
        cnt.append(int(m.sum()))
    return np.array(conf), np.array(acc), np.array(cnt)


def is_probabilistic(S: np.ndarray) -> bool:
    """True se os escores não são apenas 0/1 (ex.: saída de LLM generativo)."""
    u = np.unique(np.asarray(S))
    return not np.all(np.isin(u, [0, 1]))
