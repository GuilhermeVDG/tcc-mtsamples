"""Construção das versões do corpus MTSamples.

Etapas (Objetivo específico a):
1. remoção dos registros sem transcrição;
2. agrupamento dos registros por texto distinto (deduplicação);
3. agregação de todos os rótulos atribuídos a cada texto;
4. derivação das variantes:
   - multirrótulo A: todos os rótulos (especialidades e tipos de documento);
   - multirrótulo B: só especialidades (tipos de documento removidos);
   - classe única S0: registros originais, 40 classes (com e sem vazamento);
   - classe única C1/C2: textos curados com uma única especialidade.

O campo `keywords` NÃO é usado como entrada: em cerca de 77% dos registros ele
começa com o nome da especialidade, o que vazaria o rótulo.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import labels as L
from .paths import DATA_PROCESSED, RAW_CSV, RAW_SHA256


# --------------------------------------------------------------------------
# leitura e deduplicação
# --------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path: Path = RAW_CSV, check_hash: bool = True) -> pd.DataFrame:
    """Lê o CSV original e devolve os registros com texto não vazio."""
    if check_hash:
        got = sha256_file(path)
        if got != RAW_SHA256:
            raise ValueError(
                f"SHA-256 inesperado para {path}: {got}. Esperado {RAW_SHA256}. "
                "Use o arquivo original do Kaggle (tboyle10/medicaltranscriptions) "
                "ou passe check_hash=False sabendo que os números podem mudar."
            )
    df = pd.read_csv(path)
    df = df.rename(columns={"Unnamed: 0": "record_id"})
    if "record_id" not in df.columns:
        df["record_id"] = np.arange(len(df))
    df["medical_specialty"] = df["medical_specialty"].astype(str).str.strip()
    df["text"] = df["transcription"].astype("string").str.strip()
    df = df[df["text"].notna() & (df["text"].str.len() > 0)].copy()
    df["text_id"] = df["text"].map(text_id)
    return df.reset_index(drop=True)


def text_id(text: str) -> str:
    return "t" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def build_corpus(raw: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por texto distinto, com o conjunto de todos os rótulos."""
    grp = raw.groupby("text_id", sort=True)
    corpus = pd.DataFrame(
        {
            "text": grp["text"].first(),
            "labels_all": grp["medical_specialty"].agg(lambda s: sorted(set(s))),
            "n_records": grp.size(),
            "record_ids": grp["record_id"].agg(lambda s: sorted(int(x) for x in s)),
            "description": grp["description"].first(),
            "sample_name": grp["sample_name"].first(),
        }
    ).reset_index()
    corpus["n_words"] = corpus["text"].str.split().str.len()
    return corpus


def corpus_stats(raw: pd.DataFrame, corpus: pd.DataFrame) -> dict:
    n_lab = corpus["labels_all"].map(len)
    max_acc = corpus.shape[0] / raw.shape[0]  # cada texto acerta no máximo 1 registro
    counts = raw["medical_specialty"].value_counts()
    return {
        "records_with_text": int(raw.shape[0]),
        "classes": int(raw["medical_specialty"].nunique()),
        "distinct_texts": int(corpus.shape[0]),
        "single_label_texts": int((n_lab == 1).sum()),
        "multi_label_texts": int((n_lab > 1).sum()),
        "max_labels_per_text": int(n_lab.max()),
        "single_label_accuracy_ceiling": round(float(max_acc), 4),
        "largest_class": counts.index[0],
        "largest_class_share": round(float(counts.iloc[0] / raw.shape[0]), 4),
        "median_words": float(corpus["n_words"].median()),
    }


# --------------------------------------------------------------------------
# variantes multirrótulo
# --------------------------------------------------------------------------
@dataclass
class MultiLabelDataset:
    name: str
    ids: np.ndarray            # text_id
    texts: list[str]
    label_names: list[str]
    Y: np.ndarray              # (n, L) int8
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.texts)

    @property
    def n_labels(self) -> int:
        return len(self.label_names)

    def label_sets(self) -> list[list[str]]:
        return [[self.label_names[j] for j in np.flatnonzero(r)] for r in self.Y]

    def summary(self) -> dict:
        card = self.Y.sum(1)
        return {
            "variant": self.name,
            "texts": self.n,
            "labels": self.n_labels,
            "cardinality": round(float(card.mean()), 3),
            "density": round(float(card.mean() / self.n_labels), 4),
            "distinct_labelsets": int(len({tuple(r) for r in self.Y})),
            "single_label_share": round(float((card == 1).mean()), 4),
            **self.meta,
        }


def build_multilabel(
    corpus: pd.DataFrame,
    variant: str = "B",
    min_count: int = 20,
) -> MultiLabelDataset:
    """Variante A: todos os rótulos. Variante B: só especialidades.

    Rótulos com menos de `min_count` textos são removidos; textos que ficam sem
    rótulo saem do conjunto (o número de textos descartados vai em meta).
    """
    variant = variant.upper()
    if variant not in {"A", "B"}:
        raise ValueError("variant deve ser 'A' ou 'B'")
    excl = L.DOCUMENT_TYPES if variant == "B" else frozenset()
    sets = corpus["labels_all"].map(lambda ls: set(ls) - excl)
    counts = Counter(l for s in sets for l in s)
    keep = sorted(l for l, c in counts.items() if c >= min_count)
    sets = sets.map(lambda s: s & set(keep))
    mask = sets.map(len) > 0
    sub = corpus[mask].reset_index(drop=True)
    sets = sets[mask].reset_index(drop=True)
    Y = np.zeros((len(sub), len(keep)), dtype=np.int64)
    idx = {l: j for j, l in enumerate(keep)}
    for i, s in enumerate(sets):
        for l in s:
            Y[i, idx[l]] = 1
    return MultiLabelDataset(
        name=variant,
        ids=sub["text_id"].to_numpy(),
        texts=sub["text"].tolist(),
        label_names=keep,
        Y=Y,
        meta={
            "min_count": min_count,
            "dropped_texts": int((~mask).sum()),
            "coverage": round(float(mask.mean()), 4),
            "dropped_labels": sorted(l for l, c in counts.items() if c < min_count),
        },
    )


# --------------------------------------------------------------------------
# variantes de classe única (Objetivo específico e)
# --------------------------------------------------------------------------
@dataclass
class SingleLabelDataset:
    name: str
    ids: np.ndarray       # text_id (grupos para evitar vazamento)
    texts: list[str]
    y: np.ndarray         # índices de classe
    class_names: list[str]
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.texts)

    def summary(self) -> dict:
        c = np.bincount(self.y, minlength=len(self.class_names))
        return {
            "variant": self.name,
            "instances": self.n,
            "distinct_texts": int(len(set(self.ids))),
            "classes": len(self.class_names),
            "largest_class_share": round(float(c.max() / c.sum()), 4),
            **self.meta,
        }


def _encode(labels: list[str]) -> tuple[np.ndarray, list[str]]:
    names = sorted(set(labels))
    m = {n: i for i, n in enumerate(names)}
    return np.array([m[l] for l in labels]), names


def build_single_original(raw: pd.DataFrame) -> SingleLabelDataset:
    """S0: registros originais (4.966), 40 classes, duplicatas incluídas."""
    y, names = _encode(raw["medical_specialty"].tolist())
    return SingleLabelDataset(
        name="S0",
        ids=raw["text_id"].to_numpy(),
        texts=raw["text"].tolist(),
        y=y,
        class_names=names,
    )


def build_single_curated(
    corpus: pd.DataFrame, level: str = "C1", min_count: int = 20
) -> SingleLabelDataset:
    """C1: remove tipos de documento; em textos com mais de uma especialidade,
    remove Surgery e Radiology; mantém textos com exatamente uma especialidade
    e classes com pelo menos `min_count` textos (1.842 textos, 19 classes).
    C2: C1 sem as classes amplas General Medicine e Surgery."""
    level = level.upper()

    def rule(ls: list[str]) -> set[str]:
        s = set(ls) - L.DOCUMENT_TYPES
        if len(s) > 1:
            s2 = s - L.C1_DROP_IF_MULTIPLE
            s = s2 if s2 else s
        return s

    sets = corpus["labels_all"].map(rule)
    single = corpus[sets.map(len) == 1].copy()
    single["label"] = sets[sets.map(len) == 1].map(lambda s: next(iter(s)))
    vc = single["label"].value_counts()
    single = single[single["label"].isin(vc[vc >= min_count].index)]
    if level == "C2":
        single = single[~single["label"].isin(L.C2_DROP_CLASSES)]
    elif level != "C1":
        raise ValueError("level deve ser 'C1' ou 'C2'")
    single = single.reset_index(drop=True)
    y, names = _encode(single["label"].tolist())
    return SingleLabelDataset(
        name=level,
        ids=single["text_id"].to_numpy(),
        texts=single["text"].tolist(),
        y=y,
        class_names=names,
        meta={"coverage": round(single.shape[0] / corpus.shape[0], 4)},
    )


# --------------------------------------------------------------------------
# persistência
# --------------------------------------------------------------------------
def save_multilabel(ds: MultiLabelDataset, out_dir: Path = DATA_PROCESSED) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"multilabel_{ds.name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for i in range(ds.n):
            f.write(
                json.dumps(
                    {
                        "id": ds.ids[i],
                        "labels": [ds.label_names[j] for j in np.flatnonzero(ds.Y[i])],
                        "text": ds.texts[i],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    with open(out_dir / f"multilabel_{ds.name}_meta.json", "w", encoding="utf-8") as f:
        json.dump({"label_names": ds.label_names, **ds.summary()}, f, indent=2, ensure_ascii=False)
    return path


def load_multilabel(variant: str = "B", in_dir: Path = DATA_PROCESSED) -> MultiLabelDataset:
    variant = variant.upper()
    meta = json.loads((in_dir / f"multilabel_{variant}_meta.json").read_text(encoding="utf-8"))
    names = meta["label_names"]
    idx = {l: j for j, l in enumerate(names)}
    ids, texts, rows = [], [], []
    with open(in_dir / f"multilabel_{variant}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ids.append(r["id"])
            texts.append(r["text"])
            y = np.zeros(len(names), dtype=np.int64)
            for l in r["labels"]:
                y[idx[l]] = 1
            rows.append(y)
    m = {k: meta[k] for k in ("min_count", "dropped_texts", "coverage", "dropped_labels") if k in meta}
    return MultiLabelDataset(variant, np.array(ids), texts, names, np.vstack(rows), m)


def load_or_build_multilabel(variant: str = "B") -> MultiLabelDataset:
    try:
        return load_multilabel(variant)
    except FileNotFoundError:
        ds = build_multilabel(build_corpus(load_raw()), variant)
        save_multilabel(ds)
        return ds
