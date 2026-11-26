"""Protocolo de avaliação: divisões em folds salvas em disco.

- Multirrótulo: validação cruzada com 5 folds e estratificação iterativa
  (Sechidis; Tsoumakas; Vlahavas, 2011), via `iterative-stratification`.
  Como cada texto aparece uma única vez, não há vazamento por duplicata.
- Classe única S0: duas versões, uma estratificada por REGISTRO (com vazamento,
  o mesmo texto pode cair em treino e teste) e uma agrupada por TEXTO (sem
  vazamento, StratifiedGroupKFold).

As divisões são salvas em JSON para que todos os modelos usem exatamente os
mesmos folds e para publicação no repositório (Objetivo f).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .paths import DATA_PROCESSED

N_FOLDS = 5
SEED = 42


def multilabel_folds(Y: np.ndarray, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Devolve um vetor `fold` (0..n_folds-1) para cada linha de Y."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

    folds = np.full(Y.shape[0], -1, dtype=int)
    mskf = MultilabelStratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(mskf.split(np.zeros(len(Y)), Y)):
        folds[te] = k
    assert (folds >= 0).all()
    return folds


def single_folds(y: np.ndarray, groups: np.ndarray | None = None,
                 n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    folds = np.full(len(y), -1, dtype=int)
    if groups is None:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        it = splitter.split(np.zeros(len(y)), y)
    else:
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        it = splitter.split(np.zeros(len(y)), y, groups)
    for k, (_, te) in enumerate(it):
        folds[te] = k
    return folds


def inner_folds(Y_train: np.ndarray, n_inner: int = 3, seed: int = SEED) -> np.ndarray:
    """Folds internos (só dentro do treino) para ajustar limiares sem tocar no teste."""
    if Y_train.ndim == 2:
        return multilabel_folds(Y_train, n_inner, seed)
    return single_folds(Y_train, None, n_inner, seed)


def save_folds(name: str, ids: np.ndarray, folds: np.ndarray, out_dir: Path = DATA_PROCESSED) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"folds_{name}.json"
    p.write_text(json.dumps({"seed": SEED, "n_folds": int(folds.max() + 1),
                             "folds": {str(i): int(f) for i, f in zip(ids, folds)}}, indent=0))
    return p


def load_folds(name: str, ids: np.ndarray, in_dir: Path = DATA_PROCESSED) -> np.ndarray:
    d = json.loads((in_dir / f"folds_{name}.json").read_text())["folds"]
    return np.array([d[str(i)] for i in ids], dtype=int)


def check_no_leakage(ids: np.ndarray, folds: np.ndarray) -> int:
    """Número de textos (ids) que aparecem em mais de um fold. Deve ser 0."""
    seen: dict[str, set[int]] = {}
    for i, f in zip(ids, folds):
        seen.setdefault(str(i), set()).add(int(f))
    return sum(len(v) > 1 for v in seen.values())


def label_balance_report(Y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Proporção de positivos de cada rótulo em cada fold (n_folds x L)."""
    return np.vstack([Y[folds == k].mean(0) for k in range(folds.max() + 1)])
