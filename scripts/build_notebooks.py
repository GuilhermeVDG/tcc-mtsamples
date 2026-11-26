"""Gera os notebooks do Colab em notebooks/ (rode de novo após editar)."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = r'''# === Configuração (igual em todos os notebooks) ===
# Opção 1: repositório no GitHub (troque pelo seu usuário quando publicar)
REPO_URL = "https://github.com/SEU_USUARIO/tcc-mtsamples.git"
# Opção 2: zip do repositório enviado para o Drive (deixe "" para usar o GitHub)
ZIP_NO_DRIVE = ""   # ex.: "/content/drive/MyDrive/tcc/tcc-mtsamples.zip"
# Resultados ficam no Drive para sobreviver à queda da sessão
RESULTADOS_NO_DRIVE = "/content/drive/MyDrive/tcc-mtsamples/results"

import os, sys, subprocess
NO_COLAB = "google.colab" in sys.modules
if NO_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    if not os.path.exists("/content/tcc-mtsamples"):
        if ZIP_NO_DRIVE:
            subprocess.run(["unzip", "-q", ZIP_NO_DRIVE, "-d", "/content"], check=True)
        else:
            subprocess.run(["git", "clone", "-q", REPO_URL, "/content/tcc-mtsamples"], check=True)
    os.chdir("/content/tcc-mtsamples")
    os.environ["MTML_RESULTS"] = RESULTADOS_NO_DRIVE
    os.makedirs(RESULTADOS_NO_DRIVE, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
else:
    os.chdir(os.path.abspath(".." if os.path.basename(os.getcwd()) == "notebooks" else "."))
sys.path.insert(0, "src")
print("raiz:", os.getcwd(), "| resultados:", os.environ.get("MTML_RESULTS", "results/"))'''

DATA_READY = r'''# garante dados processados e folds (rápido; idempotente)
import os, subprocess, sys
if not os.path.exists("data/processed/folds_ml_B.json"):
    subprocess.run([sys.executable, "scripts/01_build_dataset.py", "--download"], check=True)
    subprocess.run([sys.executable, "scripts/02_make_splits.py"], check=True)'''


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


def save(name, cells, gpu=False):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"},
                   "colab": {"provenance": []}}
    if gpu:
        nb.metadata["accelerator"] = "GPU"
        nb.metadata["colab"]["gpuType"] = "T4"
    nbf.write(nb, OUT / name)
    print("ok", name)


def nb01():
    save("01_dados_e_protocolo.ipynb", [
        md("# 01. Construção dos dados e protocolo de avaliação\n"
           "Objetivo específico (a): versão multirrótulo documentada do MTSamples. "
           "Roda em CPU, em poucos segundos."),
        code(SETUP),
        code("!python scripts/01_build_dataset.py --download\n!python scripts/02_make_splits.py"),
        md("## Auditoria do corpus original"),
        code("import json, pandas as pd\n"
             "print(json.dumps(json.load(open('data/processed/corpus_stats.json')), indent=2, ensure_ascii=False))\n"
             "pd.read_csv('results/tables/dataset_variants.csv' if not os.environ.get('MTML_RESULTS') else "
             "os.environ['MTML_RESULTS'] + '/tables/dataset_variants.csv')"),
        md("## Rótulos, coocorrência e comprimento das notas"),
        code(r'''import numpy as np, matplotlib.pyplot as plt
from mtml import data as D
B = D.load_multilabel("B")
freq = pd.Series(B.Y.sum(0), index=B.label_names).sort_values()
fig, ax = plt.subplots(figsize=(6, 7))
ax.barh(freq.index, freq.values, color="#257de0", height=0.65)
ax.set_xlabel("textos"); ax.set_title("Frequência dos rótulos (variante B)", loc="left", fontsize=10)
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.show()'''),
        code(r'''# coocorrência normalizada: P(coluna | linha)
C = B.Y.T.astype(int) @ B.Y.astype(int)
cond = C / np.diag(C)[:, None]
top = freq.index[::-1][:15]
idx = [B.label_names.index(l) for l in top]
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cond[np.ix_(idx, idx)], cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(top))); ax.set_xticklabels(top, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(top))); ax.set_yticklabels(top, fontsize=8)
fig.colorbar(im, fraction=0.04, label="P(coluna | linha)")
ax.set_title("Coocorrência de rótulos (15 mais frequentes)", loc="left", fontsize=10)
plt.tight_layout(); plt.show()'''),
        code(r'''w = pd.Series([len(t.split()) for t in B.texts])
print(w.describe().round(1))
print("acima de ~512 subpalavras (≈365 palavras):", round((w > 365).mean(), 3))'''),
        md("## Folds\nEstratificação iterativa, 5 folds, semente 42. Cada texto aparece uma vez, então não há vazamento."),
        code(r'''from mtml import splits as SP
for v in ("A", "B"):
    ds = D.load_multilabel(v); f = SP.load_folds(f"ml_{v}", ds.ids)
    print(v, np.bincount(f), "vazamento:", SP.check_no_leakage(ds.ids, f),
          "desvio máx. prevalência:", np.abs(SP.label_balance_report(ds.Y, f) - ds.Y.mean(0)).max().round(4))'''),
        md("## Amostra para auditoria manual\nGera `data/audit/audit_sample.xlsx` (150 textos). "
           "Preencha as colunas `rotulos_incorretos` e `rotulos_faltantes` e depois rode a célula de pontuação."),
        code("!python scripts/make_audit_sample.py --n 150 --per-label 4"),
        code("# depois de preencher a planilha:\n# !python scripts/make_audit_sample.py --score"),
    ])


def nb02():
    save("02_classicos_e_classe_unica.ipynb", [
        md("# 02. Baselines clássicos e comparação com classe única\n"
           "Objetivos (b) e (e). CPU; leva de 30 a 60 minutos (o ECC é o mais lento). Os resultados já vêm prontos no repositório."),
        code(SETUP), code(DATA_READY),
        md("## Multirrótulo: BR (LR, SVM), ECC, Label Powerset e ML-kNN"),
        code("!python scripts/03_run_classical.py --variants B A --models br_lr br_svm cc_lr lp_svm mlknn"),
        md("Opcional: n-gramas de caracteres além de palavras (mais lento)."),
        code("# !python scripts/03_run_classical.py --variants B --models br_lr br_svm --char"),
        md("## Classe única: original (com e sem vazamento) e curada"),
        code("!python scripts/04_run_single_label.py"),
        code(r'''import pandas as pd, os
T = os.environ.get("MTML_RESULTS", "results") + "/tables/"
pd.read_csv(T + "single_vs_multi.csv").round(3)'''),
        md("## Estratégias de decisão"),
        code(r'''from mtml import data as D
from mtml.evaluate import evaluate
from mtml.predictions import FoldPredictions, available_models
B = D.load_multilabel("B")
tab = pd.concat([evaluate(FoldPredictions.load("B", m), B.Y) for m in available_models("B")
                 if not m.startswith(("dm_", "llm_"))])
tab.pivot_table(index="model", columns="strategy", values=["macro_f1", "exact_match"]).round(3)'''),
    ])


def nb05():
    save("03_modelos_de_decisao.ipynb", [
        md("# 05. Modelos de decisão tipados: Jev (API) e Strands Decider (local)\n"
           "Cada nota vira UMA requisição com uma pergunta `noul` por especialidade (probabilidade de sim) e uma "
           "pergunta `choice` sobre todas. As probabilidades passam pelas mesmas estratégias de decisão dos "
           "modelos clássicos.\n\n"
           "**Parte A, Jev:** não precisa de GPU (pode rodar com o ambiente de CPU). Custo estimado: US$ 0,20 por "
           "rodada completa da variante B.\n\n"
           "**Parte B, Strands Decider (opcional):** precisa de GPU. Na T4 gratuita use o checkpoint v1 de 2B; o v2 E2B pede "
           "24 GB (L4 ou A100, Colab Pro)."),
        code(SETUP), code(DATA_READY),
        md("## Parte A: Jev\n"
           "1. Crie a chave em https://console.typesafe.ai/keys\n"
           "2. No Colab, clique na chave (Secrets) na barra lateral, adicione `TYPESAFE_API_KEY` e libere o acesso "
           "deste notebook."),
        code(r'''import os
from google.colab import userdata
os.environ["TYPESAFE_API_KEY"] = userdata.get("TYPESAFE_API_KEY")
!python scripts/07_run_decision_model.py --preset jev --estimate'''),
        md("Teste com 20 notas. Confira se `missing` é 0 e se `model_versions` mostra `jev-1.14.0`."),
        code("!python scripts/07_run_decision_model.py --preset jev --limit 20"),
        md("Execução completa (4 requisições em paralelo; o script respeita o limite de taxa da API)."),
        code("!python scripts/07_run_decision_model.py --preset jev"),
        md("Ablação do enunciado (só perguntas noul, mais barato) e variante A."),
        code("!python scripts/07_run_decision_model.py --preset jev --question-style name_only --no-choice\n"
             "!python scripts/07_run_decision_model.py --preset jev --question-style topic --no-choice\n"
             "!python scripts/07_run_decision_model.py --preset jev --with-criteria --no-choice --name jev_criteria\n"
             "!python scripts/07_run_decision_model.py --preset jev --variant A"),
        md("## Parte B (opcional): Strands Decider local (GPU)\n"
           "Troque o ambiente para GPU antes desta parte. O servidor sobe em segundo plano; a primeira vez baixa os pesos."),
        code(r'''import subprocess, sys, time, requests, torch
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "strands-decider"], check=True)
mem = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
PRESET = "strands_v2" if mem >= 23 else "strands"
CHECKPOINT = {"strands": "StrandsAgents/strands-decider-2B-hobson-v19",
              "strands_v2": "StrandsAgents/strands-decider-E2B-gemma4-v2-2611"}[PRESET]
print(f"GPU {mem:.0f} GB -> {PRESET}: {CHECKPOINT}")
srv = subprocess.Popen(["strands-decider", "serve", CHECKPOINT, "--port", "8000"],
                       stdout=open("decider.log", "w"), stderr=subprocess.STDOUT)
for _ in range(900):
    try:
        r = requests.post("http://127.0.0.1:8000/v1/systemone", json={"state": "Total knee arthroplasty.",
            "questions": {"q": {"type": "noul", "instructions": "This is an orthopedic report."}}}, timeout=30)
        if r.ok: print("servidor no ar:", r.json()); break
    except Exception: pass
    time.sleep(2)
else:
    print(open("decider.log").read()[-3000:])'''),
        md("Teste se o servidor aceita a pergunta `choice`. Se der erro, rode as próximas células com `--no-choice`."),
        code(r'''r = requests.post("http://127.0.0.1:8000/v1/systemone", json={"state": "Total knee arthroplasty.",
    "questions": {"main": {"type": "choice", "instructions": "Which specialty?",
                           "criteria": {"Orthopedic": "bones and joints", "Neurology": "brain and nerves"}}}})
print(r.status_code, r.text[:500])'''),
        code("!python scripts/07_run_decision_model.py --preset {PRESET} --limit 20"),
        code("!python scripts/07_run_decision_model.py --preset {PRESET}"),
        code("!python scripts/07_run_decision_model.py --preset {PRESET} --question-style name_only --no-choice\n"
             "!python scripts/07_run_decision_model.py --preset {PRESET} --question-style topic --no-choice"),
    ])


def nb06():
    save("04_analise_e_resultados.ipynb", [
        md("# 06. Análise consolidada\nJunta tudo que estiver em `results/preds`, aplica as estratégias de decisão, "
           "roda os testes estatísticos e gera tabelas e figuras para a monografia."),
        code(SETUP),
        code("!python scripts/08_analyze.py --variants B A"),
        code(r'''import pandas as pd, os
from IPython.display import Image, display
R = os.environ.get("MTML_RESULTS", "results")
display(pd.read_csv(f"{R}/tables/main_B.csv").round(3))
for f in ("macro_f1_B", "strategies_B", "per_label_f1_B", "cd_diagram_B", "reliability_B"):
    p = f"{R}/figures/{f}.png"
    if os.path.exists(p): display(Image(p, width=800))'''),
        code(r'''display(pd.read_csv(f"{R}/tables/pairwise_vs_br_lr_B.csv").round(4))
import json; print(json.dumps(json.load(open(f"{R}/tables/stats_summary.json")), indent=1)[:3000])'''),
        md("## Análise de erros"),
        code(r'''from mtml import data as D
from mtml.decision import apply_strategy
from mtml.evaluate import confusion_pairs, hard_documents
from mtml.predictions import FoldPredictions, available_models
B = D.load_multilabel("B")
preds = {}
for m in available_models("B"):
    fp = FoldPredictions.load("B", m)
    if not __import__("numpy").isnan(fp.scores).any():
        preds[m] = apply_strategy(fp, B.Y, "per_label+min1")[0]
melhor = pd.read_csv(f"{R}/tables/main_B.csv").iloc[0]["model"]
print("melhor modelo:", melhor)
display(confusion_pairs(B.Y, preds[melhor], B.label_names))
display(hard_documents(B.Y, preds, B.ids, B.texts, B.label_names, top=20))'''),
    ])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (nb01, nb02, nb05, nb06):
        f()
