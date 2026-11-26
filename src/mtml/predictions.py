"""Formato único de predições, compartilhado por TODOS os modelos.

Cada execução de modelo grava, para um dataset (variante A ou B):
- `scores`: escores out-of-fold (n x L) em [0, 1]; cada texto recebe o escore do
  modelo treinado sem ele (ou do modelo zero-shot);
- `fold`: o fold de teste de cada texto;
- para cada fold k, um conjunto de AJUSTE (`tune_idx_k`, `tune_scores_k`) com
  escores de textos de treino que o modelo não viu ao ser ajustado (validação
  interna). É nesse conjunto que limiares e demais decisões são escolhidos,
  nunca no teste.

Assim, as estratégias de decisão (decision.py) e as métricas (metrics.py) são
aplicadas da mesma forma a modelos clássicos, Transformers, LLMs e modelos de
decisão, o que garante uma comparação justa.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .paths import PREDS


@dataclass
class FoldPredictions:
    model: str
    variant: str
    label_names: list[str]
    ids: np.ndarray
    fold: np.ndarray
    scores: np.ndarray
    tune_idx: dict[int, np.ndarray] = field(default_factory=dict)
    tune_scores: dict[int, np.ndarray] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def n_folds(self) -> int:
        return int(self.fold.max() + 1)

    def path(self, root: Path = PREDS) -> Path:
        return root / self.variant / f"{self.model}.npz"

    def save(self, root: Path = PREDS) -> Path:
        p = self.path(root)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"ids": self.ids.astype(str), "fold": self.fold, "scores": self.scores.astype(np.float32)}
        for k, v in self.tune_idx.items():
            arrays[f"tune_idx_{k}"] = v
            arrays[f"tune_scores_{k}"] = self.tune_scores[k].astype(np.float32)
        np.savez_compressed(p, **arrays)
        p.with_suffix(".json").write_text(
            json.dumps({"model": self.model, "variant": self.variant,
                        "label_names": self.label_names, "meta": self.meta},
                       indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return p

    @classmethod
    def load(cls, variant: str, model: str, root: Path = PREDS) -> "FoldPredictions":
        p = root / variant / f"{model}.npz"
        z = np.load(p, allow_pickle=False)
        info = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        n_folds = int(z["fold"].max() + 1)
        tidx = {k: z[f"tune_idx_{k}"] for k in range(n_folds) if f"tune_idx_{k}" in z}
        tsc = {k: z[f"tune_scores_{k}"] for k in tidx}
        return cls(info["model"], info["variant"], info["label_names"], z["ids"],
                   z["fold"], z["scores"], tidx, tsc, info.get("meta", {}))


def available_models(variant: str, root: Path = PREDS) -> list[str]:
    d = root / variant
    return sorted(p.stem for p in d.glob("*.npz")) if d.exists() else []


def zero_shot_tune_sets(scores: np.ndarray, fold: np.ndarray) -> tuple[dict, dict]:
    """Para modelos sem treino (LLM/decisão zero-shot): o conjunto de ajuste do
    fold k são os textos dos outros folds, com os mesmos escores."""
    tidx, tsc = {}, {}
    for k in range(int(fold.max() + 1)):
        idx = np.flatnonzero(fold != k)
        tidx[k] = idx
        tsc[k] = scores[idx]
    return tidx, tsc
