# Classificação multirrótulo de notas clínicas (MTSamples)

Código do TCC de Guilherme Vanderley Dourado Galindo (Engenharia da Computação,
POLI/UPE), orientado pelo Prof. Dr. Cleyton Mário de Oliveira Rodrigues.

O MTSamples costuma ser tratado como classificação de classe única, mas 91% das
transcrições distintas aparecem repetidas sob dois a cinco rótulos. Este
repositório reformula o corpus como **multirrótulo**, define um protocolo
**livre de vazamento** e compara duas famílias de abordagens sob as mesmas
divisões, as mesmas estratégias de decisão e as mesmas métricas:

| família | modelos | onde roda |
|---|---|---|
| Clássica (TF-IDF) | Binary Relevance (LR, SVM), Ensemble de Classifier Chains, Label Powerset (SVM), ML-kNN | CPU |
| Modelo de decisão tipado | Jev (TypeSafe, API) como principal; Strands Decider (local, opcional) | API ou CPU/GPU |

Transformers clínicos e LLMs generativos ficaram fora do escopo final; o código
deles está em `extras/`.

## Estrutura

```
src/mtml/
  data.py              dedup, agregação de rótulos, variantes A/B, classe única S0/C1/C2
  labels.py            tipos de documento x especialidades, descrições dos rótulos
  splits.py            estratificação iterativa (5 folds), folds salvos em JSON
  predictions.py       formato único de predições out-of-fold + conjuntos de ajuste
  decision.py          estratégias de decisão (limiar fixo, global, por rótulo, +min1, top1)
  metrics.py           macro/micro/samples-F1, exact match, Hamming, Brier, ECE
  classical.py         baselines TF-IDF (com seleção de C por validação interna)
  decision_models.py   cliente System One (Jev, Strands): noul por rótulo + choice
  stats.py             t corrigido (Nadeau-Bengio), Friedman/Nemenyi, Wilcoxon, bootstrap
  evaluate.py, viz.py  tabelas e figuras
scripts/               01-04, 07, 08, 09 (uma etapa por script); make_audit_sample.py
                       (auditoria manual); build_notebooks.py (gera notebooks/)
notebooks/             versões para o Google Colab
tests/                 pytest (CPU, sem internet)
docs/                  notas de método e gerador da monografia
extras/                Transformers e LLMs (fora do escopo final)
```

## Reproduzir

```bash
pip install -r requirements.txt
python scripts/01_build_dataset.py --download   # baixa o CSV (SHA-256 conferido)
python scripts/02_make_splits.py
python scripts/03_run_classical.py              # 30-60 min em CPU
python scripts/04_run_single_label.py
export TYPESAFE_API_KEY=...                     # https://console.typesafe.ai/keys
python scripts/07_run_decision_model.py --preset jev --estimate
python scripts/07_run_decision_model.py --preset jev
python scripts/08_analyze.py                    # tabelas e figuras de tudo que existir
python scripts/make_audit_sample.py             # gera a planilha (sobrescreve a preenchida)
python scripts/make_audit_sample.py --score     # taxas de erro da planilha preenchida
python scripts/09_audit_vs_models.py            # cruza a auditoria com os modelos
python -m pytest -q tests/
```

## Decisões de protocolo

- Entrada: apenas `transcription`. O campo `keywords` começa com o nome da
  especialidade em ~77% dos registros e nunca é usado.
- Variante **B** (principal): só especialidades, rótulos com ≥ 20 textos
  (2.258 textos, 23 rótulos). Variante **A**: todos os rótulos (2.338, 29).
- 5 folds com estratificação iterativa, semente 42. Cada texto aparece uma vez.
- Hiperparâmetros, limiares e parada antecipada usam só dados de treino do fold.
- Estratégia de decisão da comparação principal fixada a priori:
  `per_label+min1` (limiar por rótulo + ao menos um rótulo). As demais entram
  como análise de sensibilidade.

## Dados

MTSamples, versão do Kaggle `tboyle10/medicaltranscriptions` (4.999 linhas),
SHA-256 `a92cb785...612d4`. Textos de exemplo públicos, sem dados de pacientes.

Os textos vêm de [mtsamples.com](https://www.mtsamples.com) (via Kaggle, licença
CC0) e são redistribuídos em `data/processed/` para fins educacionais, com crédito
ao site. O CSV original não está no repositório: `01_build_dataset.py --download`
baixa a mesma versão.

## Licença

Código sob licença MIT (ver `LICENSE`). Os dados seguem os termos da fonte acima.
