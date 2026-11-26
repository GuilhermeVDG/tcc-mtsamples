"""Etapa 8: consolida TODAS as predições disponíveis em results/preds e gera
tabelas (results/tables) e figuras (results/figures) para a monografia.

A estratégia de decisão usada na comparação entre modelos é fixada a priori
(PRIMARY_STRATEGY); as demais entram como análise de sensibilidade.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mtml import data as D  # noqa: E402
from mtml import stats as ST  # noqa: E402
from mtml import viz  # noqa: E402
from mtml.decision import apply_strategy  # noqa: E402
from mtml.evaluate import evaluate, fold_scores, per_label_table  # noqa: E402
from mtml.metrics import is_probabilistic, per_label_f1, reliability_curve  # noqa: E402
from mtml.paths import FIGURES, TABLES  # noqa: E402
from mtml.predictions import FoldPredictions, available_models  # noqa: E402

PRIMARY_STRATEGY = "per_label+min1"


def primary(fp):
    return PRIMARY_STRATEGY if is_probabilistic(fp.scores) else "raw"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["B", "A"])
    ap.add_argument("--reference", default="br_lr", help="modelo de referência nos testes pareados")
    args = ap.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = {}
    for v in args.variants:
        ds = D.load_multilabel(v)
        fps = {}
        for m in available_models(v):
            fp = FoldPredictions.load(v, m)
            if np.isnan(fp.scores).any():
                print(f"[{v}] {m}: incompleto, ignorado")
                continue
            assert (fp.ids == ds.ids).all(), f"{m}: ordem dos ids difere do dataset"
            fps[m] = fp
        if not fps:
            continue
        print(f"\n=== variante {v}: {len(fps)} modelos ===")
        full = pd.concat([evaluate(fp, ds.Y) for fp in fps.values()], ignore_index=True)
        full.to_csv(TABLES / f"all_strategies_{v}.csv", index=False)

        # tabela principal: estratégia fixada a priori
        main_rows = []
        for m, fp in fps.items():
            st = primary(fp)
            r = full[(full.model == m) & (full.strategy == st)].iloc[0].to_dict()
            P, _ = apply_strategy(fp, ds.Y, st if st != "raw" else "t0.5")
            mean, lo, hi = ST.bootstrap_macro_f1(ds.Y, P, n_boot=500)
            r.update({"macro_f1_ci_low": lo, "macro_f1_ci_high": hi,
                      "train_s": fp.meta.get("train_seconds_total", sum((fp.meta.get("train_seconds") or {}).values()) or None),
                      "infer_ms_doc": fp.meta.get("inference_ms_per_doc"),
                      "hardware": fp.meta.get("hardware"),
                      "input_tokens_total": fp.meta.get("input_tokens_total")})
            main_rows.append(r)
        main_tab = pd.DataFrame(main_rows).sort_values("macro_f1", ascending=False)
        cols = ["model", "family", "strategy", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high",
                "macro_f1_fold_mean", "macro_f1_fold_sd", "micro_f1", "samples_f1", "exact_match",
                "hamming_loss", "brier", "ece", "train_s", "infer_ms_doc", "hardware"]
        main_tab = main_tab[[c for c in cols if c in main_tab.columns]]
        main_tab.to_csv(TABLES / f"main_{v}.csv", index=False)
        print(main_tab.round(4).to_string(index=False))
        viz.bar_models(main_tab, "macro_f1", path=FIGURES / f"macro_f1_{v}.png",
                       title=f"Macro-F1 por modelo, variante {v} ({PRIMARY_STRATEGY})")

        # sensibilidade às estratégias (só modelos probabilísticos)
        prob = full[full.strategy != "raw"]
        if not prob.empty:
            viz.strategy_lines(prob, path=FIGURES / f"strategies_{v}.png",
                               title=f"Efeito da estratégia de decisão, variante {v}")
            piv = prob.pivot_table(index="model", columns="strategy", values="macro_f1")
            piv.to_csv(TABLES / f"strategy_macro_f1_{v}.csv")

        # F1 por rótulo
        pl = pd.DataFrame({m: per_label_f1(ds.Y, apply_strategy(fp, ds.Y, primary(fp) if primary(fp) != "raw" else "t0.5")[0])
                           for m, fp in fps.items()}, index=ds.label_names)
        pl.insert(0, "support", ds.Y.sum(0))
        pl.to_csv(TABLES / f"per_label_f1_{v}.csv")
        viz.per_label_heatmap(pl, path=FIGURES / f"per_label_f1_{v}.png",
                              title=f"F1 por rótulo, variante {v}")

        # estatística
        res = {"strategy": PRIMARY_STRATEGY, "n_texts": ds.n}
        names = list(fps)
        if len(names) >= 2:
            fr = ST.friedman_nemenyi(pl[names].to_numpy(), names)
            res["friedman_per_label"] = fr
            fig, ax = plt.subplots(figsize=(8, 0.25 * len(names) + 2.2))
            ST.plot_cd_diagram(fr["avg_ranks"], fr["nemenyi_cd"], ax=ax,
                               title=f"Postos médios (F1 por rótulo), variante {v}")
            fig.tight_layout()
            fig.savefig(FIGURES / f"cd_diagram_{v}.png", dpi=300, facecolor="white")
            plt.close(fig)
        ref = args.reference if args.reference in fps else names[0]
        pair = []
        n_te = ds.n / 5
        for m in names:
            if m == ref:
                continue
            a = fold_scores(fps[m], ds.Y, primary(fps[m]) if primary(fps[m]) != "raw" else "t0.5")
            b = fold_scores(fps[ref], ds.Y, primary(fps[ref]))
            Pa = apply_strategy(fps[m], ds.Y, primary(fps[m]) if primary(fps[m]) != "raw" else "t0.5")[0]
            Pb = apply_strategy(fps[ref], ds.Y, primary(fps[ref]))[0]
            pair.append({"model": m, "vs": ref,
                         **{f"ttest_{k}": val for k, val in ST.corrected_resampled_ttest(a, b, ds.n - n_te, n_te).items()},
                         **{f"wilcoxon_{k}": val for k, val in ST.wilcoxon_per_label(pl[m], pl[ref]).items()},
                         **{f"boot_{k}": val for k, val in ST.bootstrap_paired_diff(ds.Y, Pa, Pb, 500).items()}})
        if pair:
            pd.DataFrame(pair).to_csv(TABLES / f"pairwise_vs_{ref}_{v}.csv", index=False)
            res["pairwise_reference"] = ref

        # calibração
        curves = {m: (*reliability_curve(ds.Y, fp.scores), fp.meta.get("family"))
                  for m, fp in fps.items() if is_probabilistic(fp.scores)}
        if curves:
            viz.reliability(curves, path=FIGURES / f"reliability_{v}.png",
                            title=f"Diagrama de confiabilidade, variante {v}")
        summary[v] = res
    (TABLES / "stats_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\ntabelas em", TABLES, "\nfiguras em", FIGURES)


if __name__ == "__main__":
    main()
