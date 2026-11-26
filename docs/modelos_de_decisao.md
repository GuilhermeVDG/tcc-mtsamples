# Modelos de decisão tipados no TCC

Nota de trabalho (25/11/2026). Fontes na seção final; conferir versões e
identificadores antes de rodar, porque a categoria é de setembro/outubro de 2026
e muda rápido.

## O que são

Modelos que **não geram texto**. Recebem um *estado* (o documento) e um
dicionário de *perguntas tipadas*, e devolvem, numa única passada, uma
probabilidade para cada resposta permitida:

| tipo   | resposta                                   | uso no TCC                                  |
|--------|--------------------------------------------|---------------------------------------------|
| noul   | P(sim) em [0, 1]                           | uma pergunta por especialidade (multirrótulo) |
| choice | distribuição sobre as opções               | uma pergunta sobre todas (classe única)     |
| score  | posição numa escala ordinal                | não usado                                   |

A categoria começou com o **Jev** (TypeSafe AI, 15/09/2026). Em 01/10/2026
vieram o **Clef / Clef-flash** (Cloudflare, pesos abertos Apache 2.0, 27B e 9B,
compatíveis com a API do Jev) e o **Strands Decider 2B** (AWS Strands Labs,
pesos, dados e scripts de treino abertos, roda em CPU/GPU/Apple silicon).

## Por que encaixa no trabalho

1. **Multirrótulo natural.** Uma pergunta `noul` por rótulo, todas na mesma
   requisição, é um *Binary Relevance zero-shot*: o documento é lido uma vez e
   cada rótulo recebe uma probabilidade independente.
2. **Probabilidades, não texto.** Ao contrário do LLM generativo, que devolve
   um conjunto fechado de rótulos, o modelo de decisão permite aplicar as
   mesmas estratégias de decisão dos modelos clássicos (limiar global, limiar
   por rótulo, garantia de ao menos um rótulo) e medir calibração (Brier, ECE).
   Isso conecta diretamente com o objetivo (b).
3. **Custo.** Jev cobra US$ 0,042 por milhão de tokens de entrada; o corpus
   inteiro (2.258 notas) custa centavos. Strands Decider roda local sem custo
   de API, alinhado à preferência por modelos abertos.
4. **Pergunta de pesquisa nova.** Essa família é posicionada para decisões
   rápidas e "rasas" (System 1). A literatura inicial aponta que a acurácia cai
   quando o número de rótulos cresce e que o nome do rótulo pesa mais que sua
   definição. Classificação clínica com 23 a 29 rótulos é um teste exigente e
   pouco explorado.

## Como o Jev é chamado

- Endpoint: `POST https://api.typesafe.ai/v1/systemone`, cabeçalho
  `Authorization: Bearer $TYPESAFE_API_KEY`, corpo `{"model", "state", "questions"}`.
- Versão fixada em `jev-1.14.0` (o alias `jev-latest` muda com o tempo).
- Contexto: 64k tokens por requisição e 32k por pergunta; sem limite fixo de
  perguntas por requisição. Limite de taxa por organização (HTTP 429 com
  `retry-after`, que o script respeita).
- Preço: US$ 0,042 por milhão de tokens de entrada; saída gratuita. Rodada
  completa da variante B: ~US$ 0,20.

## Desenho experimental

- **Formulação principal:** `noul` por rótulo + estratégias de decisão
  (limiares ajustados nos textos de treino de cada fold; o modelo não é
  treinado, então isso não vaza o teste).
- **Formulação secundária:** `choice` única sobre todos os rótulos, avaliada
  com `top1` e com limiares (as probabilidades somam 1).
- **Ablação do enunciado:** `membership` (nome + descrição), `name_only`,
  `topic` (só descrição).
- **Modelos:** Jev (principal, API). Strands Decider 2B v1 (opcional, local;
  o v2 E2B pede GPU de 24 GB).
- **Ablação de critérios:** `--with-criteria` acrescenta a definição explícita
  de sim e não em cada pergunta noul.
- **Métricas extras:** Brier, ECE, latência por documento, tokens e custo.

## Riscos

- Contexto: notas longas são cortadas em `max_chars` (12.000 caracteres por
  padrão, cobre quase todo o corpus); conferir o limite do checkpoint.
- Campo `criteria` no `noul` é aceito pelo Jev; no Strands não está documentado
  para HTTP, por isso fica desligado por padrão (`--with-criteria` liga).
- Identificadores de modelo no Workers AI e versão mais recente do checkpoint
  do Strands devem ser conferidos na documentação no dia da execução.

## Fontes

- Visão geral da categoria (eesel.ai): https://www.eesel.ai/pt/blog/modelos-de-decisao-explicados
- Jev no Workers AI: https://developers.cloudflare.com/ai/models/typesafe/jev/
- Clef (Cloudflare): https://blog.cloudflare.com/clef-decision-models/
- Strands Decider (README): https://github.com/strands-labs/strands-decider
- Strands Decider na LiteLLM: https://docs.litellm.ai/docs/providers/strands_decider
- Formato System One (jevper, implementação independente): https://pypi.org/project/jevper/
- Documentação do Jev (modelos, endpoint, limites): https://docs.typesafe.ai/models.md
- "Labels Override Definitions in Jev-Style Typed Decision Models": https://arxiv.org/pdf/2610.02586
- "Typed Decision Models: An Early Evidence Audit and Evaluation Checklist": https://arxiv.org/pdf/2609.32160
- "JEV versus LLMs: Accuracy, Cost and Calibration on Seven Political Science Replications": https://arxiv.org/pdf/2610.06625
