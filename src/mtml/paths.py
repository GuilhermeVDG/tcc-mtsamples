"""Caminhos padrão do projeto. Tudo relativo à raiz do repositório.

A raiz pode ser sobrescrita pela variável de ambiente MTML_ROOT (útil no Colab,
quando o repositório fica em /content/tcc-mtsamples e os resultados no Drive).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("MTML_ROOT", Path(__file__).resolve().parents[2]))
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = Path(os.environ.get("MTML_RESULTS", ROOT / "results"))
PREDS = RESULTS / "preds"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

RAW_CSV = DATA_RAW / "mtsamples.csv"

# SHA-256 do arquivo do Kaggle (tboyle10/medicaltranscriptions), 4.999 linhas.
RAW_SHA256 = "a92cb78569f460606661ee7da50c92305b60d0fac2be4b06c8d2de0f234612d4"

# Cópia pública idêntica ao arquivo do Kaggle (mesmo SHA-256), usada como
# alternativa quando não há credenciais do Kaggle.
RAW_MIRROR_URL = (
    "https://raw.githubusercontent.com/socd06/medical-nlp/master/data/mtsamples.csv"
)


def ensure_dirs() -> None:
    for p in (DATA_RAW, DATA_PROCESSED, PREDS, TABLES, FIGURES):
        p.mkdir(parents=True, exist_ok=True)
