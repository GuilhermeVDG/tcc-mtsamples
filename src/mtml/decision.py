"""Estratégias de decisão multirrótulo (Objetivo específico b).

Transformam escores contínuos (n x L) em conjuntos de rótulos. Os parâmetros
(limiares) são escolhidos SOMENTE no conjunto de ajuste de cada fold.

Estratégias:
- t0.5          limiar fixo 0,5 em todos os rótulos;
- global        um único limiar, escolhido para maximizar o macro-F1 no ajuste;
- per_label     um limiar por rótulo, escolhido para maximizar o F1 do rótulo
                (rótulos com poucos positivos no ajuste herdam o limiar global);
- top1          só o rótulo de maior escore (equivale a forçar classe única);
- sufixo +min1  garante ao menos um rótulo por documento (o de maior escore
                quando nenhum passa do limiar).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import is_probabilistic
from .predictions import FoldPredictions

GRID = np.round(np.arange(0.05, 0.951, 0.025), 3)
STRATEGIES = ["t0.5", "t0.5+min1", "global", "global+min1", "per_label", "per_label+min1", "top1"]


def ensure_min_one(S: np.ndarray, P: np.ndarray) -> np.ndarray:
    P = P.copy()
    empty = P.sum(1) == 0
    if empty.any():
        P[np.flatnonzero(empty), S[empty].argmax(1)] = 1
    return P


def _f1_by_threshold(S: np.ndarray, Y: np.ndarray, grid) -> np.ndarray:
    """F1 de cada rótulo para cada limiar da grade, vetorizado: (len(grid), L)."""
    Yb = Y.astype(bool)
    out = np.empty((len(grid), S.shape[1]))
    for g, t in enumerate(grid):
        P = S >= t
        tp = (P & Yb).sum(0)
        den = P.sum(0) + Yb.sum(0)
        out[g] = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return out


def fit_global(S: np.ndarray, Y: np.ndarray, grid=GRID) -> float:
    """Limiar único que maximiza o macro-F1 (primeiro máximo da grade)."""
    macro = _f1_by_threshold(S, Y, grid).mean(1)
    return float(grid[int(np.argmax(macro))])


def fit_per_label(S: np.ndarray, Y: np.ndarray, grid=GRID, min_pos: int = 5,
                  fallback: float | None = None) -> np.ndarray:
    fallback = fit_global(S, Y, grid) if fallback is None else fallback
    F = _f1_by_threshold(S, Y, grid)
    th = np.asarray(grid)[np.argmax(F, axis=0)].astype(float)
    th[Y.sum(0) < min_pos] = fallback
    return th


@dataclass
class Decider:
    strategy: str
    thresholds: np.ndarray | float | None = None

    def fit(self, S_tune: np.ndarray, Y_tune: np.ndarray) -> "Decider":
        base = self.strategy.replace("+min1", "")
        if base == "t0.5":
            self.thresholds = 0.5
        elif base == "global":
            self.thresholds = fit_global(S_tune, Y_tune)
        elif base == "per_label":
            self.thresholds = fit_per_label(S_tune, Y_tune)
        elif base == "top1":
            self.thresholds = None
        else:
            raise ValueError(f"estratégia desconhecida: {self.strategy}")
        return self

    def predict(self, S: np.ndarray) -> np.ndarray:
        if self.strategy == "top1":
            P = np.zeros_like(S, dtype=int)
            P[np.arange(len(S)), S.argmax(1)] = 1
            return P
        P = (S >= np.asarray(self.thresholds)).astype(int)
        if self.strategy.endswith("+min1"):
            P = ensure_min_one(S, P)
        return P


def apply_strategy(fp: FoldPredictions, Y: np.ndarray, strategy: str) -> tuple[np.ndarray, list]:
    """Aplica a estratégia fold a fold. Devolve predições binárias OOF (n x L)
    e a lista de limiares escolhidos em cada fold."""
    if not is_probabilistic(fp.scores):
        # saída já binária (LLM generativo): não há limiar a ajustar nem escore
        # para desempatar, então todas as estratégias devolvem a saída bruta
        return fp.scores.astype(int), [None] * fp.n_folds
    P = np.zeros_like(Y, dtype=int)
    chosen = []
    for k in range(fp.n_folds):
        te = np.flatnonzero(fp.fold == k)
        if strategy in ("t0.5", "t0.5+min1", "top1") or k not in fp.tune_idx:
            d = Decider(strategy).fit(np.zeros((1, Y.shape[1])), np.zeros((1, Y.shape[1]), int))
        else:
            ti = fp.tune_idx[k]
            d = Decider(strategy).fit(fp.tune_scores[k], Y[ti])
        P[te] = d.predict(fp.scores[te])
        th = d.thresholds
        chosen.append(th.tolist() if isinstance(th, np.ndarray) else th)
    return P, chosen
