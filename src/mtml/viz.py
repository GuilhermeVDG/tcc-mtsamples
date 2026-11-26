"""Figuras estáticas para a monografia (PNG, 300 dpi, fundo branco)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# cor fixa por FAMÍLIA de abordagem (a cor segue a entidade, nunca a posição)
FAMILY_COLORS = {
    "classical": "#257de0",
    "transformer": "#f47230",
    "llm": "#00b894",
    "decision_model": "#6a4ce2",
}
FAMILY_LABELS = {"classical": "Clássico", "transformer": "Transformer",
                 "llm": "LLM", "decision_model": "Modelo de decisão"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)


def bar_models(df, metric="macro_f1", title=None, path=None, err=None):
    """Barras horizontais, uma por modelo, coloridas pela família."""
    df = df.sort_values(metric)
    fig, ax = plt.subplots(figsize=(7, 0.38 * len(df) + 1.2))
    colors = [FAMILY_COLORS.get(f, "#999999") for f in df["family"]]
    ax.barh(df["model"], df[metric], color=colors, height=0.62,
            xerr=df[err] if err else None, error_kw={"ecolor": INK2, "lw": 1, "capsize": 2})
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for y, v in enumerate(df[metric]):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_xlabel(metric.replace("_", "-"))
    ax.set_xlim(0, min(1.0, df[metric].max() + 0.08))
    _style(ax)
    fams = [f for f in FAMILY_COLORS if f in set(df["family"])]
    if len(fams) >= 2:
        from matplotlib.patches import Patch

        ax.legend(handles=[Patch(color=FAMILY_COLORS[f], label=FAMILY_LABELS[f]) for f in fams],
                  loc="lower right", frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def strategy_lines(df, metrics=("macro_f1", "micro_f1", "exact_match"), path=None, title=None):
    """Efeito da estratégia de decisão: pequenos múltiplos, um painel por métrica."""
    strategies = list(dict.fromkeys(df["strategy"]))
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 3.4), sharey=False)
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    models = list(dict.fromkeys(df["model"]))
    for ax, m in zip(np.atleast_1d(axes), metrics):
        for i, mod in enumerate(models):
            d = df[df["model"] == mod].set_index("strategy").reindex(strategies)
            ax.plot(range(len(strategies)), d[m], marker="o", ms=4, lw=2, color=palette[i % 8], label=mod)
        ax.set_xticks(range(len(strategies)))
        ax.set_xticklabels(strategies, rotation=45, ha="right", fontsize=8)
        ax.set_title(m.replace("_", "-"), fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        _style(ax)
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=min(len(models), 6))
    if title:
        fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    if path:
        fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def per_label_heatmap(tab, path=None, title=None):
    """tab: DataFrame rótulo x modelo com F1 (coluna 'support' opcional)."""
    t = tab.drop(columns=["support"], errors="ignore")
    order = t.mean(1).sort_values().index
    t = t.loc[order]
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(1.1 * t.shape[1] + 3.2, 0.3 * t.shape[0] + 1.4))
    vmin = float(min(0.4, np.nanmin(t.values)))
    im = ax.imshow(t.values, cmap=cmap, vmin=vmin, vmax=1, aspect="auto")
    ax.set_yticks(range(len(t)))
    labels = [f"{i} (n={int(tab.loc[i, 'support'])})" if "support" in tab else i for i in t.index]
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xticks(range(t.shape[1]))
    ax.set_xticklabels(t.columns, rotation=35, ha="right", fontsize=8)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > vmin + 0.6 * (1 - vmin) else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("F1 por rótulo", color=INK2, fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def reliability(curves: dict, path=None, title=None):
    """curves: nome -> (confiança, acurácia, contagem, família)."""
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--", label="calibração perfeita")
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    for i, (name, (c, a, n, fam)) in enumerate(curves.items()):
        m = ~np.isnan(c)
        ax.plot(c[m], a[m], marker="o", ms=4, lw=2, color=palette[i % 8], label=name)
    ax.set_xlabel("escore previsto")
    ax.set_ylabel("fração de positivos")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(color=GRID, lw=0.6)
    _style(ax)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    if title:
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
