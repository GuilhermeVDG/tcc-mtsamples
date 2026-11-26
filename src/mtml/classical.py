"""Baselines clássicos com TF-IDF (Objetivo específico b) e classe única (e).

Multirrótulo, nas duas famílias da taxonomia de Zhang e Zhou (2014):
- transformação do problema:
    br_lr   Binary Relevance + Regressão Logística
    br_svm  Binary Relevance + SVM linear (escore = sigmoide da margem)
    cc_lr   Ensemble de Classifier Chains (Read et al., 2011) + Regressão Logística
    lp_svm  Label Powerset + SVM linear (marginais por rótulo via softmax)
- adaptação de algoritmo:
    mlknn   ML-kNN (Zhang; Zhou, 2007) com similaridade de cosseno

Para cada fold externo, o hiperparâmetro de regularização C é escolhido por
validação cruzada interna (3 folds) apenas no treino; os escores dessa validação
interna formam o conjunto de ajuste de limiares (ver predictions.py).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multioutput import ClassifierChain
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from .decision import fit_global
from .predictions import FoldPredictions
from .splits import inner_folds


# ------------------------------------------------------------- vetorização
def make_vectorizer(char: bool = False, max_features: int | None = 200_000):
    word = TfidfVectorizer(
        lowercase=True, ngram_range=(1, 2), min_df=2, max_df=0.9,
        sublinear_tf=True, max_features=max_features, strip_accents="unicode",
    )
    if not char:
        return word
    chars = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
        max_features=max_features,
    )
    return FeatureUnion([("word", word), ("char", chars)])


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ------------------------------------------------------------- estimadores
class BinaryRelevance:
    """Um classificador binário independente por rótulo."""

    def __init__(self, base: str = "lr", C: float = 10.0):
        self.base, self.C = base, C

    def _make(self):
        if self.base == "lr":
            return LogisticRegression(C=self.C, max_iter=2000, solver="liblinear", class_weight="balanced")
        return LinearSVC(C=self.C, class_weight="balanced")

    def fit(self, X, Y):
        self.models_ = []
        for j in range(Y.shape[1]):
            y = Y[:, j]
            if y.min() == y.max():               # rótulo constante no treino
                self.models_.append(float(y[0]))
                continue
            self.models_.append(self._make().fit(X, y))
        return self

    def predict_scores(self, X):
        cols = []
        for m in self.models_:
            if isinstance(m, float):
                cols.append(np.full(X.shape[0], m))
            elif self.base == "lr":
                cols.append(m.predict_proba(X)[:, 1])
            else:
                cols.append(_sigmoid(m.decision_function(X)))
        return np.column_stack(cols)


class EnsembleClassifierChains:
    """Média de `n_chains` cadeias com ordens aleatórias (ECC)."""

    def __init__(self, C: float = 10.0, n_chains: int = 10, seed: int = 42):
        self.C, self.n_chains, self.seed = C, n_chains, seed

    def fit(self, X, Y):
        base = LogisticRegression(C=self.C, max_iter=2000, solver="liblinear", class_weight="balanced")
        self.chains_ = [
            ClassifierChain(base, order="random", random_state=self.seed + i).fit(X, Y)
            for i in range(self.n_chains)
        ]
        return self

    def predict_scores(self, X):
        return np.mean([c.predict_proba(X) for c in self.chains_], axis=0)


class LabelPowerset:
    """Cada combinação de rótulos vira uma classe (SVM linear um-contra-todos).
    As margens viram uma distribuição por softmax, e o escore de cada rótulo é a
    marginal: soma das probabilidades das combinações que contêm o rótulo.
    (A versão com regressão logística multinomial levava ~20 min por fold.)"""

    def __init__(self, C: float = 0.5, temperature: float = 0.25):
        self.C, self.T = C, temperature

    def fit(self, X, Y):
        keys = [tuple(r) for r in Y]
        self.sets_ = sorted(set(keys))
        m = {k: i for i, k in enumerate(self.sets_)}
        y = np.array([m[k] for k in keys])
        self.M_ = np.array(self.sets_, dtype=float)  # (n_sets, L)
        self.clf_ = LinearSVC(C=self.C).fit(X, y)
        return self

    def predict_scores(self, X):
        z = self.clf_.decision_function(X) / self.T
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        return p @ self.M_[self.clf_.classes_]


class MLkNN:
    """ML-kNN (Zhang; Zhou, 2007) sobre vetores TF-IDF normalizados (cosseno)."""

    def __init__(self, k: int = 10, s: float = 1.0):
        self.k, self.s = k, s

    def fit(self, X, Y):
        self.X_, self.Y_ = sparse.csr_matrix(X), Y.astype(int)
        n, L = Y.shape
        self.prior_ = (self.s + Y.sum(0)) / (2 * self.s + n)
        sims = (self.X_ @ self.X_.T).toarray()
        np.fill_diagonal(sims, -np.inf)
        nn = np.argsort(-sims, axis=1)[:, : self.k]
        counts = self.Y_[nn].sum(1)                      # (n, L) vizinhos com o rótulo
        self.c1_ = np.zeros((self.k + 1, L))
        self.c0_ = np.zeros((self.k + 1, L))
        for j in range(L):
            for c in range(self.k + 1):
                m = counts[:, j] == c
                self.c1_[c, j] = (Y[m, j] == 1).sum()
                self.c0_[c, j] = (Y[m, j] == 0).sum()
        self.p1_ = (self.s + self.c1_) / (self.s * (self.k + 1) + self.c1_.sum(0))
        self.p0_ = (self.s + self.c0_) / (self.s * (self.k + 1) + self.c0_.sum(0))
        return self

    def predict_scores(self, X):
        sims = (sparse.csr_matrix(X) @ self.X_.T).toarray()
        nn = np.argsort(-sims, axis=1)[:, : self.k]
        counts = self.Y_[nn].sum(1)
        L = self.Y_.shape[1]
        cols = np.arange(L)[None, :]
        a = self.prior_ * self.p1_[counts, cols]
        b = (1 - self.prior_) * self.p0_[counts, cols]
        return a / (a + b)


MODELS = {
    "br_lr": lambda C: BinaryRelevance("lr", C),
    "br_svm": lambda C: BinaryRelevance("svm", C),
    "cc_lr": lambda C: EnsembleClassifierChains(C),
    "lp_svm": lambda C: LabelPowerset(C),
    "mlknn": lambda k: MLkNN(int(k)),
}
DEFAULT_GRID = {
    "br_lr": [1.0, 10.0, 100.0],
    "br_svm": [0.1, 0.5, 1.0],
    "cc_lr": [10.0],
    "lp_svm": [0.1, 0.5, 1.0],
    "mlknn": [5, 10, 20],
}


@dataclass
class ClassicalConfig:
    model: str = "br_lr"
    char: bool = False
    grid: list | None = None
    n_inner: int = 3
    name: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def run_name(self) -> str:
        return self.name or (self.model + ("_char" if self.char else ""))


def _fit_predict(cfg: ClassicalConfig, param, tr_texts, Ytr, te_texts):
    vec = make_vectorizer(cfg.char)
    Xtr = vec.fit_transform(tr_texts)
    Xte = vec.transform(te_texts)
    est = MODELS[cfg.model](param).fit(Xtr, Ytr)
    return est.predict_scores(Xte)


def run_multilabel_cv(cfg: ClassicalConfig, texts: list[str], Y: np.ndarray, fold: np.ndarray,
                      ids: np.ndarray, label_names: list[str], variant: str,
                      verbose: bool = True) -> FoldPredictions:
    texts = np.asarray(texts, dtype=object)
    grid = cfg.grid or DEFAULT_GRID[cfg.model]
    n_folds = int(fold.max() + 1)
    S = np.zeros(Y.shape, dtype=float)
    tune_idx, tune_scores, chosen, t_train, t_inf = {}, {}, [], 0.0, 0.0
    for k in range(n_folds):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        inner = inner_folds(Y[tr], cfg.n_inner)
        best_p, best_f, best_inner = None, -1.0, None
        for p in grid:
            S_in = np.zeros((len(tr), Y.shape[1]))
            for j in range(cfg.n_inner):
                a, b = np.flatnonzero(inner != j), np.flatnonzero(inner == j)
                S_in[b] = _fit_predict(cfg, p, texts[tr][a], Y[tr][a], texts[tr][b])
            th = fit_global(S_in, Y[tr])
            f = f1_score(Y[tr], (S_in >= th).astype(int), average="macro", zero_division=0)
            if f > best_f:
                best_p, best_f, best_inner = p, f, S_in
        t0 = time.perf_counter()
        vec = make_vectorizer(cfg.char)
        Xtr = vec.fit_transform(texts[tr])
        est = MODELS[cfg.model](best_p).fit(Xtr, Y[tr])
        t1 = time.perf_counter()
        S[te] = est.predict_scores(vec.transform(texts[te]))
        t2 = time.perf_counter()
        t_train += t1 - t0
        t_inf += t2 - t1
        tune_idx[k], tune_scores[k] = tr, best_inner
        chosen.append(best_p)
        if verbose:
            print(f"[{cfg.run_name}/{variant}] fold {k}: param={best_p} inner macro-F1={best_f:.3f}")
    return FoldPredictions(
        model=cfg.run_name, variant=variant, label_names=label_names, ids=ids, fold=fold,
        scores=S, tune_idx=tune_idx, tune_scores=tune_scores,
        meta={"family": "classical", "chosen_param": chosen, "grid": grid, "char": cfg.char,
              "train_seconds_total": round(t_train, 2), "inference_seconds_total": round(t_inf, 3),
              "inference_ms_per_doc": round(1000 * t_inf / len(texts), 3), "hardware": "CPU"},
    )


# ------------------------------------------------------------- classe única
def run_single_label_cv(texts: list[str], y: np.ndarray, fold: np.ndarray,
                        char: bool = False, C: float = 0.5) -> np.ndarray:
    """LinearSVC multiclasse; devolve predições out-of-fold."""
    texts = np.asarray(texts, dtype=object)
    pred = np.zeros(len(y), dtype=int)
    for k in range(int(fold.max() + 1)):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        vec = make_vectorizer(char)
        clf = LinearSVC(C=C, class_weight="balanced").fit(vec.fit_transform(texts[tr]), y[tr])
        pred[te] = clf.predict(vec.transform(texts[te]))
    return pred
