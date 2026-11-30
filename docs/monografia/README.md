# Monografia

`build.py` gera `out/Monografia_TCC_Guilherme_Galindo.docx` a partir do modelo da POLI (pasta `unpacked/`)
e dos resultados em `results/`. Trechos ainda pendentes saem destacados em amarelo.

```bash
source .venv/bin/activate
pip install pillow matplotlib
python docs/monografia/build.py
```

Depois de gerar, abra no Word e atualize os campos (sumário e índices): Ctrl+A, F9.
