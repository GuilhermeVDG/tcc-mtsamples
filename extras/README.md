# Extras (fora do escopo final do TCC)

Por decisão tomada com o orientador em 26/11/2026, o TCC compara apenas
modelos clássicos e modelos de decisão (Jev). O código abaixo foi escrito e
testado antes dessa decisão e fica aqui para uso futuro:

- `src/transformers_ml.py`: fine-tuning multirrótulo de ClinicalBERT/BioBERT
  (head, head+tail, janelas com max-pooling); suporta CUDA e Apple MPS.
- `src/llm.py`: LLMs abertos via Ollama ou API compatível com OpenAI,
  zero-shot, few-shot e confiança verbalizada, com saída restrita por JSON Schema.
- `scripts/05_run_transformer.py`, `scripts/06_run_llm.py` e os notebooks.

Para reativar, mova os módulos de volta para `src/mtml/` e os scripts para `scripts/`.
