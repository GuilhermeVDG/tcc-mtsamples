"""Testes estatísticos para comparar abordagens (Demšar, 2006).

Como há um único corpus, usamos três ângulos complementares:
1. teste t corrigido para validação cruzada (Nadeau; Bengio, 2003) sobre o
   macro-F1 de cada fold, que corrige a dependência entre folds;
2. Friedman + pós-teste de Nemenyi sobre o F1 POR RÓTULO (cada rótulo é um
   bloco), com diagrama de diferença crítica, e Wilcoxon pareado entre pares;
3. intervalo de confiança bootstrap (reamostragem de documentos) para o
   macro-F1 e para a diferença pareada entre dois modelos.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score


def corrected_resampled_ttest(a: np.ndarray, b: np.ndarray, n_train: int, n_test: int) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return {"t": np.inf if d.mean() else 0.0, "p": 0.0 if d.mean() else 1.0, "mean_diff": float(d.mean())}
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return {"t": float(t), "p": float(p), "mean_diff": float(d.mean())}


def wilcoxon_per_label(fa: np.ndarray, fb: np.ndarray) -> dict:
    d = np.asarray(fa) - np.asarray(fb)
    if np.allclose(d, 0):
        return {"W": 0.0, "p": 1.0, "median_diff": 0.0}
    r = stats.wilcoxon(fa, fb, zero_method="zsplit")
    return {"W": float(r.statistic), "p": float(r.pvalue), "median_diff": float(np.median(d))}


def friedman_nemenyi(scores: np.ndarray, names: list[str], alpha: float = 0.05) -> dict:
    """scores: (N blocos x k modelos), maior é melhor."""
    N, k = scores.shape
    ranks = np.vstack([stats.rankdata(-row) for row in scores])
    avg = ranks.mean(0)
    if k >= 3:
        chi2, p = stats.friedmanchisquare(*scores.T)
    else:
        chi2, p = np.nan, np.nan
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    return {"avg_ranks": dict(zip(names, avg.round(3).tolist())), "friedman_chi2": float(chi2),
            "friedman_p": float(p), "nemenyi_cd": float(cd), "q_alpha": float(q), "N": N, "k": k}


def _macro_f1_weighted(w, TP, FP, FN):
    """macro-F1 com pesos por documento (contagens de reamostragem)."""
    tp, fp, fn = w @ TP, w @ FP, w @ FN
    den = 2 * tp + fp + fn
    f = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    return f.mean()


def _counts(Y, P):
    Y, P = np.asarray(Y).astype(bool), np.asarray(P).astype(bool)
    return (Y & P).astype(float), (~Y & P).astype(float), (Y & ~P).astype(float)


def bootstrap_macro_f1(Y, P, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Bootstrap de documentos (vetorizado: cada reamostragem vira um vetor de pesos)."""
    rng = np.random.default_rng(seed)
    n = len(Y)
    c = _counts(Y, P)
    vals = [_macro_f1_weighted(np.bincount(rng.integers(0, n, n), minlength=n), *c) for _ in range(n_boot)]
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(np.mean(vals)), float(lo), float(hi)


def bootstrap_paired_diff(Y, Pa, Pb, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    n = len(Y)
    ca, cb = _counts(Y, Pa), _counts(Y, Pb)
    d = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        d.append(_macro_f1_weighted(w, *ca) - _macro_f1_weighted(w, *cb))
    d = np.array(d)
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return {"mean_diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_one_sided": float((d <= 0).mean())}


def plot_cd_diagram(avg_ranks: dict, cd: float, ax=None, title: str | None = None):
    """Diagrama de diferença crítica (estilo Demšar): melhores postos à direita,
    metade dos modelos rotulada de cada lado; barras ligam grupos sem diferença."""
    import matplotlib.pyplot as plt

    names = sorted(avg_ranks, key=avg_ranks.get)          # melhor primeiro
    r = np.array([avg_ranks[n] for n in names])
    k = len(names)
    half = (k + 1) // 2
    ax = ax or plt.subplots(figsize=(8, 0.5 * half + 2.2))[1]
    lo, hi = 1, k
    ax.set_xlim(hi + 0.6, lo - 0.6)                       # eixo invertido: 1 à direita
    ax.set_ylim(-0.5 * half - 1.2, 1.6)
    ax.plot([lo, hi], [0, 0], color="#191919", lw=1)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [0, 0.12], color="#191919", lw=1)
        ax.text(t, 0.22, str(t), ha="center", va="bottom", fontsize=9, color="#191919")
    for i, (n, x) in enumerate(zip(names, r)):
        if i < half:                                      # melhores: rótulo à direita
            y = -0.45 * (i + 1) - 0.3
            ax.plot([x, x, lo - 0.25], [0, y, y], color="#666666", lw=0.9)
            ax.text(lo - 0.3, y, f"{n} ({x:.2f})", ha="left", va="center", fontsize=9)
        else:
            j = k - 1 - i
            y = -0.45 * (j + 1) - 0.3
            ax.plot([x, x, hi + 0.25], [0, y, y], color="#666666", lw=0.9)
            ax.text(hi + 0.3, y, f"{n} ({x:.2f})", ha="right", va="center", fontsize=9)
    # grupos maximais sem diferença significativa
    groups = []
    for i in range(k):
        j = i
        while j + 1 < k and r[j + 1] - r[i] <= cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in groups):
            groups.append((i, j))
    for g, (i, j) in enumerate(groups):
        y = -0.12 - 0.13 * g
        ax.plot([r[i] - 0.03, r[j] + 0.03], [y, y], color="#1757ac", lw=3, solid_capstyle="round")
    ax.plot([lo, lo + cd], [1.15, 1.15], color="#c00000", lw=2)
    ax.text(lo + cd / 2, 1.25, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=9, color="#c00000")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)
    return ax
