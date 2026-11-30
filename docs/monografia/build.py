"""Gera a monografia (.docx) a partir do modelo da POLI e dos resultados do repositório.

Rodar de novo depois de cada etapa experimental: as tabelas são lidas de
tcc-mtsamples/results/tables e os trechos ainda sem resultado ficam marcados
em amarelo.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import docxlib as X
from refs import NUM, ORDER, REFS, cite as C

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
TAB = REPO / "results" / "tables"
from mtml import stats as ST  # noqa: E402
from mtml.predictions import FoldPredictions  # noqa: E402
from mtml import viz as _viz  # noqa: E402


def viz_rel(curves, path):
    _viz.reliability(curves, path=path)

def _join(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " e " + xs[-1]


def _nemenyi_sentence(frm):
    r = frm["avg_ranks"]
    best = min(r, key=r.get)
    sep = [m for m in r if m != best and r[m] - r[best] > frm["nemenyi_cd"]]
    same = [m for m in r if m != best and m not in sep]
    txt = ""
    if sep:
        txt += (_join(sep) + (" ficam" if len(sep) > 1 else " fica")
                + f" significativamente abaixo do {best} no pós-teste")
    if same:
        txt += ("; " if sep else "") + _join(same) + (" não se distinguem" if len(same) > 1 else " não se distingue") + " dele"
    return txt + "."

FIG = REPO / "results" / "figures"
WORK = _HERE
UNP = WORK / "unpacked"
OUT_DIR = WORK / "out"

TITLE = ("Classificação Multirrótulo de Notas Clínicas por Especialidade Médica: Reformulação do "
         "Benchmark MTSamples e Comparação entre Modelos Clássicos e Modelos de Decisão Tipados")
AUTHOR = "Guilherme Vanderley Dourado Galindo"
ADVISOR = "Prof. Dr. Cleyton Mário de Oliveira Rodrigues"
DATE = "Recife, dezembro de 2026."

NAMES = {"br_lr": "BR + Regressão Logística", "br_svm": "BR + SVM linear", "cc_lr": "ECC + Regressão Logística",
         "lp_svm": "Label Powerset + SVM", "mlknn": "ML-kNN",
         "dm_jev_membership_noul": "Jev (noul)", "dm_jev_membership_choice": "Jev (choice)",
         "dm_jev_name_only_noul": "Jev (noul, só nome)", "dm_jev_topic_noul": "Jev (noul, só descrição)",
         "dm_jev_criteria_membership_noul": "Jev (noul, com critérios)",
         "dm_strands2b_membership_noul": "Strands Decider 2B (noul)"}


def f3(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}".replace(".", ",")


def pct(x, d=1):
    return f"{100 * x:.{d}f}%".replace(".", ",")


def n_(x):
    return f"{int(x):,}".replace(",", ".")


# --------------------------------------------------------------------- dados dos resultados
stats = json.loads((REPO / "data/processed/corpus_stats.json").read_text())
variants = pd.read_csv(TAB / "dataset_variants.csv").set_index("variant")
mainB = pd.read_csv(TAB / "main_B.csv")
mainA = pd.read_csv(TAB / "main_A.csv") if (TAB / "main_A.csv").exists() else None
allB = pd.read_csv(TAB / "all_strategies_B.csv")
single = pd.read_csv(TAB / "single_vs_multi.csv") if (TAB / "single_vs_multi.csv").exists() else None
plB = pd.read_csv(TAB / "per_label_f1_B.csv", index_col=0)
stB = json.loads((TAB / "stats_summary.json").read_text()).get("B", {})
classical = mainB[mainB.family == "classical"].reset_index(drop=True)
best = classical.iloc[0]
best_name = best["model"]


# --------------------------------------------------------------------- montagem do corpo
class Doc:
    def __init__(self):
        self.parts: list[str] = []
        self.fig = 0
        self.tab = 0
        self.figs: list[tuple[str, int]] = []
        self.tabs: list[tuple[str, int]] = []
        self.toc: list[tuple[str, int]] = []
        self.media: list[tuple[str, Path]] = []
        self.chapter_no = 0
        self.num_id = None
        self.next_num = 20
        self.extra_nums: list[tuple[int, int]] = []

    def add(self, xml):
        self.parts.append(xml)

    def p(self, text, **kw):
        self.add(X.para(cite_tokens(text), **kw))

    def bullets(self, items):
        for it in items:
            self.add(X.bullet(cite_tokens(it)))

    def chapter(self, title, label=True):
        self.chapter_no += 1
        lab = f"Capítulo {self.chapter_no}" if label else ""
        self.add(X.chapter_heading(lab, title))
        self.toc.append((f"{lab} {title}".strip(), 0))
        self.num_id = self.next_num
        self.extra_nums.append((self.next_num, self.chapter_no))
        self.next_num += 1
        self.sec_no, self.sub_no = 0, 0

    def section(self, title):
        self.sec_no += 1
        self.sub_no = 0
        self.add(X.section_heading(title, self.num_id, 1))
        self.toc.append((f"{self.chapter_no}.{self.sec_no} {title}", 1))

    def subsection(self, title):
        self.sub_no += 1
        self.add(X.section_heading(title, self.num_id, 2))
        self.toc.append((f"{self.chapter_no}.{self.sec_no}.{self.sub_no} {title}", 2))

    def figure(self, path: Path, cap, source="Elaborado pelo autor.", width_cm=15.5):
        self.fig += 1
        rid = f"rIdImg{self.fig}"
        self.media.append((rid, Path(path)))
        w, h = Image.open(path).size
        cx = int(width_cm * 360000)
        cy = int(cx * h / w)
        self.add(X.image(rid, cx, cy, 500 + self.fig, f"figura{self.fig}.png"))
        self.add(X.caption("Figura", self.fig, cite_tokens(cap)))
        self.add(X.source_line(f"Fonte: {cite_tokens(source)}"))
        self.figs.append((cap, self.fig))
        return self.fig

    def table(self, cap, header, rows, widths, source="Elaborado pelo autor.", **kw):
        self.tab += 1
        self.add(X.caption("Tabela", self.tab, cite_tokens(cap), keep_next=True))
        self.add(X.table(header, rows, widths, **kw))
        self.add(X.source_line(f"Fonte: {cite_tokens(source)}"))
        self.tabs.append((cap, self.tab))
        return self.tab

    def next_fig(self):
        return self.fig + 1

    def next_tab(self):
        return self.tab + 1


def cite_tokens(text):
    """[@a; @b] -> [n1, n2]"""
    def rep(m):
        keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
        return C(*keys)
    return re.sub(r"\[(@[^\]]+)\]", rep, text)


D = Doc()
W = 9072  # largura útil da página em DXA (16 cm)

# ===================================================================== CAPÍTULO 1
D.chapter("Introdução")
D.p("Grande parte da informação produzida nos serviços de saúde é registrada em texto livre: anamneses, "
    "laudos, sumários de alta, notas de evolução e relatórios cirúrgicos. Diferente dos dados estruturados, "
    "esse conteúdo não pode ser consultado, agregado ou encaminhado automaticamente sem algum tipo de "
    "processamento. O Processamento de Linguagem Natural (PLN) reúne as técnicas que transformam esses "
    "textos em representações computáveis, e a classificação automática de documentos clínicos por "
    "especialidade médica é uma das tarefas mais diretas nesse sentido, com aplicações em triagem e "
    "encaminhamento de documentos, organização de prontuários eletrônicos e apoio à codificação clínica.")
D.section("Contexto e motivação")
D.p("Os métodos usados nessa tarefa evoluíram de representações esparsas, como o TF-IDF combinado a "
    "classificadores lineares [@salton1988], para modelos baseados na arquitetura Transformer [@vaswani2017; @devlin2019] "
    "pré-treinados em textos biomédicos e clínicos [@lee2020; @alsentzer2019] e, mais recentemente, para "
    "grandes modelos de linguagem (LLMs) usados sem ajuste [@brown2020]. Cada passo trouxe ganhos em algumas "
    "tarefas, mas também custo computacional maior, e em classificação de documentos os modelos ajustados "
    "continuam competitivos com LLMs sem ajuste [@chen2025]. Na prática, quem precisa classificar documentos "
    "em escala ainda escolhe entre modelos baratos que exigem dados rotulados e modelos gerais que não exigem "
    "treino, mas custam caro e devolvem texto em vez de decisões estruturadas.")
D.p("Em setembro de 2026 surgiu uma alternativa que se posiciona exatamente nesse espaço: os **modelos de "
    "decisão tipados**, inaugurados pelo Jev, da TypeSafe AI [@typesafe2026], e seguidos por alternativas de "
    "pesos abertos, como o Clef, da Cloudflare [@cloudflare2026], e o Strands Decider, da AWS [@strands2026]. "
    "Esses modelos não geram texto: recebem um documento e um conjunto de perguntas com tipo definido "
    "(sim ou não, escolha entre opções, escala) e devolvem diretamente uma probabilidade para cada resposta "
    "possível, numa única passada. A proposta é oferecer decisões estruturadas, rápidas e calibradas, sem "
    "treino e a um custo de centavos por milhares de documentos. Por serem muito recentes, ainda há pouca "
    "evidência independente sobre seu desempenho em domínios especializados como o clínico [@typed2026].")
D.p("Um dos conjuntos de dados públicos mais usados na classificação de notas clínicas por especialidade é o "
    "MTSamples, uma coleção de transcrições médicas de exemplo em inglês, disponibilizada no Kaggle com a "
    "especialidade associada a cada documento [@mtsamples; @boyle2018]. O conjunto costuma ser tratado como um "
    "problema de classe única, em que cada nota pertence a exatamente uma especialidade. Um exemplo recente é "
    "o trabalho de Jamil et al. [@jamil2026], que reporta macro-F1 de 0,87 e acurácia de 91,2% em 31 "
    "especialidades com modelos clássicos.")
D.section("Problema de pesquisa")
D.p(f"Uma análise da versão pública do MTSamples mostra que a formulação de classe única não se sustenta "
    f"nesse conjunto. Dos {n_(stats['records_with_text'])} registros com texto, apenas {n_(stats['distinct_texts'])} "
    f"transcrições são distintas, e somente {stats['single_label_texts']} delas possuem um único rótulo; as demais "
    f"aparecem repetidas sob dois a cinco rótulos, tipicamente uma vez como *Surgery* e outra sob a especialidade "
    f"correspondente. Isso tem três consequências: nenhum classificador de classe única pode ultrapassar "
    f"{pct(stats['single_label_accuracy_ceiling'])} de acurácia sobre o conjunto original; quando a divisão entre "
    f"treino e teste é feita sobre os registros, o mesmo texto aparece nos dois conjuntos com rótulos diferentes, "
    f"o que caracteriza vazamento de dados [@kapoor2023]; e os resultados publicados dependem fortemente de como "
    f"cada trabalho tratou esses problemas, o que dificulta a comparação [@sota2; @jamil2026].")
D.p("A observação central deste trabalho é que o MTSamples é, por natureza, um problema **multirrótulo**: um "
    "relatório de artroplastia de joelho pertence ao mesmo tempo à ortopedia e à cirurgia, e não há erro em "
    "atribuir as duas categorias. Diante disso, o problema de pesquisa é: *um modelo de decisão tipado, usado "
    "sem nenhum treino, alcança na classificação multirrótulo de notas clínicas por especialidade o desempenho "
    "de modelos clássicos treinados com os rótulos do corpus, sob um protocolo reprodutível e livre de "
    "vazamento? E quanto da diferença entre resultados se deve à formulação da tarefa e à regra de decisão, e "
    "não ao modelo?*")
D.section("Objetivos")
D.subsection("Objetivo geral")
D.p("Investigar a classificação multirrótulo de notas clínicas por especialidade médica no corpus MTSamples, "
    "propondo uma reformulação documentada do conjunto de dados e comparando, sob um protocolo reprodutível e "
    "livre de vazamento, modelos clássicos supervisionados e modelos de decisão tipados usados sem treino.")
D.subsection("Objetivos específicos")
D.bullets([
    "Construir e documentar uma versão multirrótulo do MTSamples, com deduplicação dos textos, agregação dos "
    "rótulos e separação entre especialidades e tipos de documento, validada por auditoria manual de uma amostra;",
    "Estabelecer baselines clássicos multirrótulo e avaliar estratégias de decisão, como limiar global, limiar "
    "ajustado por rótulo e garantia de ao menos um rótulo;",
    "Avaliar o modelo de decisão Jev na mesma tarefa, sem treino, quanto a desempenho, calibração das "
    "probabilidades, sensibilidade ao enunciado das perguntas e custo;",
    "Comparar a formulação multirrótulo com a de classe única (original e curada), quantificando o efeito da "
    "formulação da tarefa e do vazamento de dados sobre as métricas;",
    "Disponibilizar código, divisões de dados e configurações em repositório público para permitir a reprodução dos experimentos.",
])
D.section("Contribuições")
D.bullets([
    "Uma versão multirrótulo do MTSamples com regras de construção explícitas e verificáveis (contagens e "
    "soma de verificação do arquivo de origem), que serve de referência para comparações futuras;",
    "Um protocolo de avaliação comum a modelos supervisionados e a modelos sem treino: mesmos folds, mesmas "
    "estratégias de decisão aplicadas a escores out-of-fold e mesmas métricas;",
    "Uma quantificação de quanto do desempenho reportado no MTSamples depende da formulação e do vazamento;",
    "Uma das primeiras avaliações independentes de um modelo de decisão tipado em classificação clínica "
    "multirrótulo, com análise de calibração, de sensibilidade ao enunciado e de custo;",
    "Um repositório com testes automatizados que reproduz todos os experimentos.",
])
D.section("Organização do trabalho")
D.p("O Capítulo 2 apresenta a fundamentação teórica: classificação multirrótulo, representações de texto, "
    "modelos de linguagem, modelos de decisão tipados, métricas e testes estatísticos. O Capítulo 3 discute os "
    "trabalhos relacionados. O Capítulo 4 descreve a metodologia: construção dos dados, protocolo, modelos e "
    "análise. O Capítulo 5 apresenta e discute os resultados. O Capítulo 6 traz as conclusões e os trabalhos futuros.")
D.add(X.sect_break("rIdHdr1", "rId14", page_start=1))

# ===================================================================== CAPÍTULO 2
D.chapter("Fundamentação Teórica")
D.p("Este capítulo apresenta os conceitos usados no restante do trabalho, das formulações de classificação às "
    "famílias de modelos e às ferramentas de avaliação.")
D.section("Classificação de documentos clínicos")
D.p("Na classificação de texto, um documento *x* é mapeado para uma ou mais categorias de um conjunto finito "
    "de rótulos *L*. No domínio clínico, os documentos são longos, usam vocabulário técnico, abreviações e "
    "estruturas semipadronizadas (seções como *HISTORY*, *FINDINGS*, *PROCEDURE*), e as categorias se sobrepõem: "
    "um mesmo laudo pode interessar a mais de uma especialidade. Essas características afetam tanto a escolha "
    "da representação do texto quanto a formulação da tarefa.")
D.section("Classificação multirrótulo")
D.p("Na classificação de classe única (multiclasse), cada documento recebe exatamente um rótulo. Na "
    "classificação **multirrótulo**, cada documento recebe um subconjunto *Y* ⊆ *L*, possivelmente com vários "
    "elementos [@tsoumakas2007; @zhang2014]. Duas grandezas descrevem um conjunto multirrótulo: a "
    "*cardinalidade*, número médio de rótulos por documento, e a *densidade*, cardinalidade dividida por |*L*|. "
    "Zhang e Zhou [@zhang2014] organizam os métodos em duas famílias: transformação do problema, que reduz a "
    "tarefa a problemas de classe única conhecidos, e adaptação de algoritmos, que estende um algoritmo para "
    "lidar diretamente com conjuntos de rótulos.")
D.subsection("Transformação do problema")
D.p("O **Binary Relevance (BR)** treina um classificador binário independente por rótulo. É simples, "
    "paralelizável e escala bem, mas ignora a correlação entre rótulos. O **Classifier Chains (CC)** [@read2011] "
    "encadeia os classificadores binários: o classificador do rótulo *j* recebe, além do texto, as predições dos "
    "rótulos anteriores na cadeia, o que permite modelar dependências como *Surgery* e *Orthopedic*. Como o "
    "resultado depende da ordem, usa-se um conjunto de cadeias com ordens aleatórias (*Ensemble of Classifier "
    "Chains*, ECC). O **Label Powerset (LP)** trata cada combinação de rótulos observada como uma classe de um "
    "problema multiclasse: modela as correlações por construção, mas só prevê combinações vistas no treino e "
    "sofre com combinações raras.")
D.subsection("Adaptação de algoritmos")
D.p("O **ML-kNN** [@zhang2007] adapta o k-vizinhos mais próximos: para cada rótulo, estima por máxima "
    "verossimilhança a probabilidade de o documento ter o rótulo dado quantos de seus *k* vizinhos o possuem, "
    "combinando essa evidência com a frequência a priori do rótulo.")
D.subsection("Estratégias de decisão")
D.p("Muitos classificadores multirrótulo produzem um escore contínuo por rótulo, e a decisão final depende de "
    "como esse escore é convertido em sim ou não. O limiar fixo de 0,5 é o padrão, mas não é ótimo para F1, "
    "especialmente em rótulos raros [@lipton2014]. Alternativas comuns são um limiar global ajustado em dados "
    "de validação, um limiar por rótulo e regras que garantem ao menos um rótulo por documento (escolhendo o "
    "de maior escore quando nenhum passa do limiar). Como essas escolhas mudam as métricas tanto quanto a troca "
    "de modelo, este trabalho as trata como parte explícita do protocolo.")
D.section("Representações esparsas e classificadores lineares")
D.p("No modelo de saco de palavras com ponderação **TF-IDF** [@salton1988], cada documento é representado por "
    "um vetor esparso em que cada dimensão corresponde a um termo ou n-grama, com peso proporcional à frequência "
    "no documento e inversamente proporcional à frequência no corpus. Combinado a classificadores lineares, como "
    "Regressão Logística e Máquinas de Vetores de Suporte (SVM) lineares, esse modelo é rápido, interpretável e "
    "continua sendo um baseline difícil de superar em textos longos e de vocabulário técnico.")
D.section("Modelos de linguagem pré-treinados")
D.p("A arquitetura Transformer [@vaswani2017] substituiu recorrência por autoatenção, e o BERT [@devlin2019] "
    "popularizou o pré-treino de codificadores seguido de ajuste fino para a tarefa alvo, com versões de domínio "
    "como o BioBERT e o ClinicalBERT [@lee2020; @alsentzer2019]. Os grandes modelos de linguagem generativos "
    "levaram a ideia adiante: resolvem tarefas novas a partir de instruções em linguagem natural, sem ajuste de "
    "pesos [@brown2020]. Para classificação, os LLMs generativos têm duas limitações práticas: a resposta é texto, "
    "que precisa ser restringido e interpretado, e não traz probabilidades calibradas por rótulo, o que impede "
    "ajustar limiares; além disso, o custo por documento é ordens de grandeza maior que o de um classificador "
    "linear. Os modelos de decisão tipados, descritos a seguir, foram propostos para contornar essas duas limitações.")
D.section("Modelos de decisão tipados")
D.p("Os modelos de decisão tipados, também chamados de modelos \"System One\", formam uma categoria iniciada "
    "pelo Jev, lançado pela TypeSafe AI em setembro de 2026 [@typesafe2026]. A ideia é separar a decisão rápida "
    "e estruturada, que muitas aplicações precisam tomar milhares de vezes, da geração de texto, que é cara e "
    "difícil de controlar.")
D.subsection("Formato das requisições")
D.p("Uma requisição contém um *estado* (o conteúdo a ser avaliado, em texto ou JSON) e um dicionário de "
    "perguntas, cada uma de um de três tipos: **noul**, uma afirmação de verdadeiro ou falso, respondida com a "
    "probabilidade de ser verdadeira; **choice**, escolha entre opções nomeadas, respondida com uma distribuição "
    "de probabilidade sobre as opções; e **score**, posição numa escala ordinal. Cada pergunta tem um enunciado "
    "(*instructions*) e pode trazer critérios (*criteria*) que definem o que conta como verdadeiro ou como cada "
    "opção. O modelo lê o estado uma vez e responde às perguntas em paralelo e de forma isolada, sem gerar texto, "
    "de modo que muitas perguntas sobre o mesmo documento custam pouco mais que uma [@typesafe2026].")
D.subsection("Jev")
D.p("O Jev é fechado e acessado por API. A versão 1.14, usada neste trabalho, aceita até 64 mil tokens por "
    "requisição e 32 mil por pergunta, sem limite fixo no número de perguntas, e é cobrada apenas pelos tokens de "
    "entrada, a US$ 0,042 por milhão [@typesafe2026]. O fornecedor destaca a calibração das probabilidades, "
    "isto é, a correspondência entre a probabilidade informada e a frequência real de acerto, como uma das "
    "propriedades centrais do modelo.")
D.subsection("Alternativas de pesos abertos")
D.p("Logo após o Jev surgiram modelos de pesos abertos compatíveis com o mesmo formato: o Clef e o Clef-flash, "
    "da Cloudflare, derivados de modelos Qwen de 27 e 9 bilhões de parâmetros [@cloudflare2026], e o Strands "
    "Decider, da AWS, que substitui a camada de geração de texto de um modelo pequeno por uma camada de pontuação "
    "e roda localmente, com pesos, dados e scripts de treino publicados [@strands2026].")
D.p("Para este trabalho, o interesse é duplo. Primeiro, uma pergunta noul por especialidade, todas na mesma "
    "requisição, equivale a um Binary Relevance sem treino com probabilidades, de modo que as estratégias de "
    "decisão da Seção 2.2.3 se aplicam sem mudança e a comparação com os modelos clássicos é direta. Segundo, a "
    "literatura inicial sobre essa categoria aponta limitações que a tarefa testa diretamente: a acurácia tende a "
    "cair com o número de opções, e o nome do rótulo pode pesar mais que sua definição [@labels2026; @typed2026].")
D.section("Métricas de avaliação")
D.p("Para cada documento, sejam *Y* o conjunto verdadeiro de rótulos e *Ŷ* o conjunto previsto. O **F1 por rótulo** é a média "
    "harmônica de precisão e revocação calculadas sobre todos os documentos para aquele rótulo. O **macro-F1** "
    "é a média simples dos F1 por rótulo e dá o mesmo peso a rótulos raros e frequentes, sendo por isso a "
    "métrica principal deste trabalho. O **micro-F1** agrega verdadeiros positivos, falsos positivos e falsos "
    "negativos de todos os rótulos antes de calcular o F1, sendo dominado pelos rótulos frequentes. O **F1 por "
    "documento** (*samples*) calcula o F1 entre *Y* e *Ŷ* de cada documento e tira a média. O **exact "
    "match** é a fração de documentos com *Ŷ* = *Y*, e a **Hamming loss** é a fração de pares (documento, "
    "rótulo) classificados errado [@tsoumakas2007].")
D.p("Para modelos que produzem probabilidades, a **calibração** indica se um escore de 0,8 corresponde de fato "
    "a 80% de acerto. Usamos o **Brier score** [@brier1950], erro quadrático médio entre probabilidade e "
    "resultado, e o **ECE** (*expected calibration error*) [@guo2017], diferença média ponderada entre "
    "confiança e frequência observada em faixas de escore, acompanhados de diagramas de confiabilidade.")
D.section("Vazamento de dados e comparação estatística")
D.p("Vazamento de dados ocorre quando informação do conjunto de teste influencia o treino ou a seleção do "
    "modelo, e é uma das principais causas de resultados irreprodutíveis em aprendizado de máquina "
    "[@kapoor2023]. No MTSamples, a forma mais direta é a duplicação de textos entre treino e teste. Formas mais "
    "sutis incluem ajustar limiares ou hiperparâmetros no próprio conjunto de teste e usar campos derivados do "
    "rótulo, como o campo *keywords*, que começa com o nome da especialidade na maioria dos registros.")
D.p("Para comparar classificadores, Demšar [@demsar2006] recomenda o teste de Friedman seguido do pós-teste de "
    "Nemenyi, com diagramas de diferença crítica. Quando há um único conjunto de dados avaliado por validação "
    "cruzada, as estimativas dos folds não são independentes, e o teste t pareado comum subestima a variância; "
    "Nadeau e Bengio [@nadeau2003] propõem uma correção que leva em conta a sobreposição dos conjuntos de treino.")
D.add(X.sect_break("rIdHdr2"))

# ===================================================================== CAPÍTULO 3
D.chapter("Trabalhos Relacionados")
D.section("O MTSamples na literatura")
D.p("O MTSamples é amplamente usado como benchmark de classificação de textos médicos por estar disponível "
    "publicamente e não conter dados reais de pacientes. A maioria dos trabalhos o trata como problema de "
    "classe única. Jamil et al. [@jamil2026] avaliam técnicas de redução de dimensionalidade e de "
    "balanceamento de classes sobre uma versão com 5.046 notas e 31 especialidades e reportam macro-F1 de 0,87 "
    "e acurácia de 91,2% em validação cruzada; o artigo não detalha como essa versão foi derivada da versão "
    "pública, que tem 4.999 registros e 40 categorias. Em contraste, avaliações da versão completa com conjunto "
    "de teste separado ficam abaixo de 0,30 de macro-F1 [@sota2]. A distância entre esses números é coerente "
    "com o teto de acurácia e com o vazamento descritos na Seção 1.2.")
D.section("Modelos supervisionados e sem treino em PLN clínico")
D.p("BioBERT [@lee2020] e ClinicalBERT [@alsentzer2019] tornaram-se referências para tarefas clínicas em inglês, "
    "e o BioBERTpt [@schneider2020] estendeu a abordagem para o português. Chen et al. [@chen2025] avaliaram LLMs "
    "em doze tarefas de PLN biomédico e concluíram que, em classificação de documentos, modelos ajustados por "
    "fine-tuning superam LLMs usados sem treino, embora os LLMs sejam competitivos em tarefas de raciocínio. "
    "Esse resultado é o ponto de partida da pergunta deste trabalho: um modelo sem treino desenhado "
    "especificamente para decisões, e não para gerar texto, reduz essa distância?")
D.section("Avaliações iniciais de modelos de decisão tipados")
D.p("Por serem de setembro e outubro de 2026, os modelos de decisão tipados contam com poucos estudos, quase "
    "todos em pré-publicação. Uma auditoria inicial da categoria propõe uma definição (estado, perguntas tipadas e "
    "probabilidades sobre respostas permitidas) e uma lista de verificação para avaliações [@typed2026]. Outro "
    "estudo mostra que, nesses modelos, o nome do rótulo tende a prevalecer sobre a definição fornecida nos "
    "critérios [@labels2026]. Os próprios fornecedores reportam resultados em benchmarks gerais de decisão, como "
    "o BANKING77 [@cloudflare2026]. Não foram encontradas avaliações em classificação de documentos clínicos "
    "multirrótulo, lacuna que este trabalho busca preencher.")
D.section("Posicionamento deste trabalho")
D.p(f"A Tabela {D.next_tab()} resume as diferenças entre este trabalho e os mais próximos.")
D.table("Comparação com trabalhos relacionados",
        ["Trabalho", "Formulação", "Vazamento tratado", "Modelos", "Calibração"],
        [["Jamil et al. [%d]" % NUM["jamil2026"], "Classe única, 31 classes", "Não informado", "Clássicos", "Não"],
         ["Leaderboard SOTA2 [%d]" % NUM["sota2"], "Classe única, 40 classes", "Teste separado", "Variados", "Não"],
         ["Chen et al. [%d]" % NUM["chen2025"], "Várias tarefas biomédicas", "Sim", "Fine-tuning e LLMs", "Não"],
         ["Este trabalho", "Multirrótulo, 23 e 29 rótulos", "Sim (deduplicação, ajuste interno)",
          "Clássicos e modelo de decisão (Jev)", "Sim"]],
        [1900, 1900, 1700, 2272, 1300], font=18)
D.add(X.sect_break("rIdHdr3"))

# ===================================================================== CAPÍTULO 4
D.chapter("Metodologia")
D.p(f"A Figura {D.next_fig()} resume a metodologia. Todos os experimentos foram implementados em Python, com "
    "scikit-learn [@pedregosa2011] e iterative-stratification, e organizados em scripts numerados, notebooks e "
    "testes automatizados (Apêndice B).")
D.figure(WORK / "fig" / "pipeline.png", "Visão geral da metodologia")
D.section("Corpus")
D.p("O corpus é a versão do MTSamples publicada no Kaggle [@boyle2018], com 4.999 registros e os campos "
    "*description*, *medical_specialty*, *sample_name*, *transcription* e *keywords*. O arquivo usado tem soma "
    "de verificação SHA-256 registrada no código, e a leitura falha se o arquivo for diferente. Apenas o campo "
    "*transcription* é usado como entrada. O campo *keywords* é descartado porque começa com o nome da "
    "especialidade em cerca de 77% dos registros, o que vazaria o rótulo, e o campo *description* também é "
    "descartado por ser um resumo escrito a partir da categoria do site.")
D.section("Construção das versões do conjunto de dados")
D.p("A construção segue quatro passos: (1) remoção dos registros sem transcrição; (2) agrupamento dos "
    "registros por texto idêntico, após remoção de espaços nas extremidades; (3) agregação de todos os rótulos "
    "de cada texto num conjunto; (4) derivação das variantes. As categorias foram separadas em especialidades "
    "e tipos de documento: *Consult - History and Phy.*, *Discharge Summary*, *SOAP / Chart / Progress Notes*, "
    "*Letters*, *Office Notes*, *Emergency Room Reports* e *IME-QME-Work Comp etc.* descrevem o formato do "
    "documento, não a especialidade.")
v = variants
D.p(f"A Tabela {D.next_tab()} descreve as variantes. A **variante B** (principal) mantém só especialidades; a "
    "**variante A** mantém todos os rótulos. Em ambas, rótulos com menos de 20 textos são removidos, e textos "
    "que ficam sem rótulo saem do conjunto. Para a comparação com classe única, a **S0** reproduz o uso comum do "
    "corpus (registros originais, 40 classes) e as variantes **C1** e **C2** são curadas: remove-se os tipos de "
    "documento; em textos com mais de uma especialidade, remove-se *Surgery* e *Radiology*, que são genéricas; "
    "ficam os textos que terminam com exatamente uma especialidade, em classes com ao menos 20 textos. A C2 "
    "remove ainda as classes amplas *General Medicine* e *Surgery*.")
D.table("Variantes do conjunto de dados",
        ["Variante", "Formulação", "Textos", "Rótulos", "Cardinalidade", "Cobertura"],
        [["A", "Multirrótulo, todos os rótulos", n_(v.loc["A", "texts"]), int(v.loc["A", "labels"]), f3(v.loc["A", "cardinality"]).replace(",000", ""), pct(v.loc["A", "coverage"])],
         ["B", "Multirrótulo, só especialidades", n_(v.loc["B", "texts"]), int(v.loc["B", "labels"]), f3(v.loc["B", "cardinality"]), pct(v.loc["B", "coverage"])],
         ["S0", "Classe única, registros originais", n_(v.loc["S0", "texts"]) + " registros", int(v.loc["S0", "labels"]), "1", "-"],
         ["C1", "Classe única, curada", n_(v.loc["C1", "texts"]), int(v.loc["C1", "labels"]), "1", pct(v.loc["C1", "coverage"])],
         ["C2", "Classe única, curada sem classes amplas", n_(v.loc["C2", "texts"]), int(v.loc["C2", "labels"]), "1", pct(v.loc["C2", "coverage"])]],
        [900, 3100, 1500, 1000, 1400, 1172],
        source="Elaborado pelo autor. Cobertura: fração dos 2.357 textos distintos que permanece na variante.")
D.section("Auditoria manual por amostragem")
D.p("Os rótulos do MTSamples vêm da seção do site em que cada exemplo foi publicado, e não de anotação médica, o "
    "que pode gerar rótulos faltantes ou incorretos. Para estimar esse ruído, uma amostra estratificada de 150 "
    "textos da variante B (quatro por rótulo, completada aleatoriamente) foi auditada manualmente pelo autor, sem "
    "acesso às predições dos modelos. Para cada texto, o revisor indica os rótulos atribuídos que não se aplicam e "
    "as especialidades da lista que faltam, com critério conservador: convenções do site, como o uso de *Surgery* "
    "em qualquer relatório operatório, não são contestadas, só inconsistências claras entre o texto e os rótulos. "
    "As taxas de rótulo incorreto e de rótulos faltantes são reportadas com intervalo de confiança de Wilson de 95%, "
    "e os resultados estão na Seção 5.1.")
D.section("Protocolo de avaliação")
D.p("Todas as abordagens são avaliadas por validação cruzada com 5 folds e **estratificação iterativa** "
    "[@sechidis2011], que preserva a proporção de cada rótulo em todos os folds, com semente fixa (42). Como cada "
    "texto aparece uma única vez, não há vazamento por duplicata. As divisões são salvas em arquivo e "
    "compartilhadas por todos os modelos.")
D.p("Cada modelo produz, para cada texto, um vetor de escores **out-of-fold**, isto é, gerado por um modelo que "
    "não viu aquele texto, e, para cada fold, um **conjunto de ajuste** formado por textos de treino com escores "
    "também não vistos pelo modelo que os gerou. Hiperparâmetros e limiares de decisão são escolhidos "
    "exclusivamente nesse conjunto de ajuste. Nos modelos clássicos, ele vem de uma validação cruzada interna de "
    "3 folds dentro do treino. No Jev, que não é treinado, os escores de todos os textos são obtidos uma única "
    "vez, e o conjunto de ajuste de cada fold são os textos dos outros quatro folds: o modelo de decisão usa os "
    "rótulos do treino apenas para escolher limiares, nunca para aprender.")
D.p("Na comparação entre modelos, a estratégia de decisão é fixada antes de ver os resultados de teste: limiar "
    "por rótulo com garantia de ao menos um rótulo (*per_label+min1*). As demais estratégias são reportadas "
    "como análise de sensibilidade.")
D.section("Modelos avaliados")
D.p(f"A Tabela {D.next_tab()} lista os modelos e configurações.")
D.table("Modelos e configurações",
        ["Família", "Modelo", "Configuração principal"],
        [["Clássica", "BR + Regressão Logística", "TF-IDF palavras 1-2, sublinear; C ∈ {1, 10, 100} por validação interna"],
         ["Clássica", "BR + SVM linear", "Escore = sigmoide da margem; C ∈ {0,1; 0,5; 1}"],
         ["Clássica", "ECC + Regressão Logística", "10 cadeias com ordens aleatórias; média das probabilidades"],
         ["Clássica", "Label Powerset + SVM linear", "Softmax das margens; escore por rótulo = soma das probabilidades das combinações; C ∈ {0,1; 0,5; 1}"],
         ["Clássica", "ML-kNN", "Cosseno sobre TF-IDF; k ∈ {5, 10, 20}"],
         ["Decisão", "Jev 1.14 (jev-1.14.0)", "Sem treino; 1 pergunta noul por rótulo + 1 choice por nota; texto cortado em 12.000 caracteres"],
         ["Decisão", "Jev, ablações", "Enunciado só com o nome (name_only), só com a descrição (topic) e com critérios explícitos (criteria)"],
         ["Decisão", "Strands Decider 2B (opcional)", "Mesmas perguntas, executado localmente"]],
        [1500, 2700, 4872], align=["left", "left", "left"], font=17)
D.subsection("Modelos clássicos")
D.p("A representação é TF-IDF de unigramas e bigramas com frequência sublinear, mínimo de 2 documentos e "
    "máximo de 90% dos documentos, ajustada apenas no treino de cada fold. Os classificadores usam pesos de "
    "classe balanceados. O hiperparâmetro de regularização é escolhido pelo macro-F1 da validação interna.")
D.subsection("Modelo de decisão: formulação das perguntas")
D.p("Cada documento gera uma única requisição ao Jev com 24 perguntas: uma pergunta noul por rótulo, formulada "
    "para que \"verdadeiro\" signifique pertencer à especialidade (por exemplo, *This medical transcription "
    "belongs to the medical category 'Orthopedic' (bones, joints and muscles...)*), e uma pergunta choice sobre "
    "todos os rótulos. As probabilidades das perguntas noul formam o vetor de escores do documento e passam pelas "
    "mesmas estratégias de decisão dos modelos clássicos. A distribuição da pergunta choice é avaliada à parte, "
    "como formulação de classe única. A versão do modelo é fixada (*jev-1.14.0*), e todas as respostas são "
    "guardadas, o que permite auditar as saídas e repetir a análise sem novas chamadas.")
D.subsection("Ablações")
D.p("Três variações da pergunta noul isolam o que o modelo usa para decidir: só o nome do rótulo "
    "(*name_only*), só a descrição (*topic*) e o enunciado principal acrescido de critérios que definem o que "
    "conta como verdadeiro e como falso (*criteria*). As duas primeiras testam se o modelo decide pelo nome ou "
    "pela definição [@labels2026]; a terceira, se explicitar a regra melhora a decisão. O Jev também é avaliado "
    "na variante A, que inclui os tipos de documento.")
D.section("Métricas, testes estatísticos e custo")
D.p("A métrica principal é o macro-F1; também são reportados micro-F1, F1 por documento, exact match, Hamming "
    "loss, F1 por rótulo e, para modelos probabilísticos, Brier e ECE. O intervalo de confiança de 95% do "
    "macro-F1 é estimado por bootstrap de documentos (500 reamostragens). As comparações usam: o teste t "
    "corrigido de Nadeau e Bengio [@nadeau2003] sobre o macro-F1 dos 5 folds; o teste de Friedman com pós-teste "
    "de Nemenyi sobre o F1 por rótulo, tratando cada rótulo como um bloco [@demsar2006]; o teste de Wilcoxon "
    "pareado sobre o F1 por rótulo; e o bootstrap pareado da diferença de macro-F1. O custo é medido em tempo de "
    "treino, tempo de inferência por documento e, para o Jev, tokens de entrada e custo monetário.")
D.section("Ambiente e reprodutibilidade")
D.p("O código está organizado como um pacote Python com testes automatizados que verificam, entre outros "
    "pontos, que as contagens do corpus batem com as reportadas neste trabalho, que nenhum texto aparece em mais "
    "de um fold e que o cliente do Jev respeita autenticação e limites de taxa. Os modelos clássicos rodam em CPU "
    "num computador pessoal, e as chamadas ao Jev ficam em cache, o que permite retomar execuções interrompidas "
    "sem custo adicional.")
D.add(X.sect_break("rIdHdr4"))

# ===================================================================== CAPÍTULO 5
D.chapter("Resultados e Discussão")
D.section("Caracterização do corpus")
from mtml import data as DD  # noqa: E402

B = DD.load_multilabel("B")
words = np.array([len(t.split()) for t in B.texts])
D.p(f"A auditoria confirmou as características descritas no pré-projeto: {n_(stats['records_with_text'])} "
    f"registros com texto, {stats['classes']} categorias e apenas {n_(stats['distinct_texts'])} transcrições "
    f"distintas, das quais {stats['single_label_texts']} ({pct(stats['single_label_texts'] / stats['distinct_texts'])}) "
    f"têm um único rótulo e até {stats['max_labels_per_text']} rótulos por texto. Na variante B, a cardinalidade "
    f"é {f3(v.loc['B', 'cardinality'])} rótulos por texto, com {int(B.summary()['distinct_labelsets'])} "
    f"combinações distintas de rótulos e {pct(B.summary()['single_label_share'])} dos textos com uma única "
    f"especialidade. A mediana é de {int(np.median(words))} palavras por nota, e {pct((words > 365).mean())} "
    f"das notas passam de cerca de 512 subpalavras, o que motiva as estratégias para textos longos.")

# figura: frequência de rótulos
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

freq = pd.Series(B.Y.sum(0), index=B.label_names).sort_values()
fig, ax = plt.subplots(figsize=(7.5, 6.2))
ax.barh(freq.index, freq.values, color="#257de0", height=0.66)
for y_, val in enumerate(freq.values):
    ax.text(val + 8, y_, str(val), va="center", fontsize=7.5, color="#191919")
ax.set_xlabel("textos", color="#666666")
ax.grid(axis="x", color="#e7e7e7", lw=0.6)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(colors="#666666", labelsize=8)
fig.tight_layout()
fig.savefig(WORK / "fig" / "label_freq_B.png", dpi=300, facecolor="white")
plt.close(fig)
D.p(f"A Figura {D.next_fig()} mostra a distribuição dos rótulos. *Surgery* aparece em {freq['Surgery']} textos "
    f"e funciona como um rótulo transversal, enquanto oito especialidades têm menos de 50 textos.")
D.figure(WORK / "fig" / "label_freq_B.png", "Número de textos por rótulo na variante B", width_cm=13.5)

# coocorrência
Cm = B.Y.T.astype(int) @ B.Y.astype(int)
cond = Cm / np.diag(Cm)[:, None]
top = list(freq.index[::-1][:12])
idx = [B.label_names.index(l) for l in top]
fig, ax = plt.subplots(figsize=(7.5, 6.4))
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
M = cond[np.ix_(idx, idx)]
im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
for i in range(len(top)):
    for j in range(len(top)):
        if i != j and M[i, j] >= 0.05:
            ax.text(j, i, f"{M[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=6.5,
                    color="white" if M[i, j] > 0.55 else "#191919")
ax.set_xticks(range(len(top)))
ax.set_xticklabels(top, rotation=55, ha="right", fontsize=7.5)
ax.set_yticks(range(len(top)))
ax.set_yticklabels(top, fontsize=7.5)
cb = fig.colorbar(im, fraction=0.045)
cb.set_label("P(coluna | linha)", fontsize=8, color="#666666")
fig.tight_layout()
fig.savefig(WORK / "fig" / "cooc_B.png", dpi=300, facecolor="white")
plt.close(fig)
p_s_orto = cond[B.label_names.index("Orthopedic"), B.label_names.index("Surgery")]
D.p(f"A Figura {D.next_fig()} mostra a probabilidade condicional de coocorrência entre os 12 rótulos mais "
    f"frequentes. Por exemplo, {pct(p_s_orto, 0)} dos textos de *Orthopedic* também têm o rótulo *Surgery*. "
    "Essa estrutura é justamente o que a formulação de classe única descarta.")
D.figure(WORK / "fig" / "cooc_B.png", "Coocorrência de rótulos na variante B: P(coluna | linha)", width_cm=13)

AUD = json.loads((TAB / "audit_summary.json").read_text()) if (TAB / "audit_summary.json").exists() else None
if AUD:
    probs = pd.read_csv(TAB / "audit_problems.csv").fillna("")
    avm = pd.read_csv(TAB / "audit_vs_models.csv").set_index("model") if (TAB / "audit_vs_models.csv").exists() else None
    conf = AUD["confianca"]
    D.p(f"A auditoria manual de {AUD['documentos']} notas encontrou {AUD['incorretos']} rótulos incorretos entre "
        f"{AUD['rotulos_atribuidos']} atribuídos ({pct(AUD['taxa_incorreto'])}; IC 95% de {pct(AUD['ic95_incorreto'][0])} "
        f"a {pct(AUD['ic95_incorreto'][1])}) e {AUD['faltantes']} rótulos faltantes. Ao todo, {AUD['docs_com_problema']} "
        f"notas ({pct(AUD['taxa_docs'])}; IC 95% de {pct(AUD['ic95_docs'][0])} a {pct(AUD['ic95_docs'][1])}) tinham "
        f"algum problema. O revisor declarou confiança alta em {conf.get('alta', 0)} notas, média em {conf.get('media', 0)} "
        f"e baixa em {conf.get('baixa', 0)}. A Tabela {D.next_tab()} lista os casos.")
    trows = []
    for tid, g in probs.groupby("id", sort=False):
        inc = "; ".join(g[g.tipo == "incorreto"].rotulo)
        fal = "; ".join(g[g.tipo == "faltante"].rotulo)
        obs = str(g.observacao.iloc[0])
        # tira trechos que citam ids de outras notas (t + 12 hex) e corta em ~90 caracteres
        obs = "; ".join(p for p in obs.split(";") if not re.search(r"\bt[0-9a-f]{12}\b", p)).strip()
        obs = re.sub(r"\s*\((ex\.: )?t[0-9a-f]{12}\)", "", obs)
        obs = obs if len(obs) <= 90 else obs[:obs.rfind(" ", 0, 88)] + "..."
        trows.append([obs, inc or "-", fal or "-"])
    D.table("Problemas de rótulo encontrados na auditoria manual (variante B)",
            ["Caso (anotação do revisor)", "Rótulo incorreto", "Rótulo faltante"], trows,
            [4672, 2200, 2200], align=["left", "left", "left"], font=15)
    D.p("Os problemas seguem dois padrões. No primeiro, a nota recebe uma especialidade sem relação com o conteúdo, "
        "provavelmente por ter sido publicada na seção errada do site, como *Gastroenterology* numa úlcera de pressão "
        "e num reparo de aneurisma de aorta. No segundo, falta a especialidade específica porque a nota foi publicada "
        "só numa seção genérica, como um lactente rotulado apenas como *General Medicine* ou um estadiamento de câncer "
        "ginecológico rotulado apenas como *Surgery*. O revisor também registrou casos limítrofes que preferiu manter "
        "como convenção do site, como *Radiology* num laudo de eletroneuromiografia e *Sleep Medicine* num EEG feito "
        "só em vigília, de modo que a taxa medida é um limite inferior do desacordo entre rótulo e conteúdo.")
    if avm is not None and "br_lr" in avm.index:
        r = avm.loc["br_lr"]
        D.p(f"O ruído afeta a avaliação dos modelos. Nos {int(r['problemas'])} problemas apontados pelo revisor, o "
            f"BR + Regressão Logística concorda com o revisor em {int(r['concorda_com_auditor'])}: não prevê o rótulo "
            "incorreto ou prevê o faltante, e é contado como erro por isso. Na amostra auditada, corrigir os rótulos eleva "
            f"o exact match do modelo de {f3(r['exact_amostra_original'])} para {f3(r['exact_amostra_corrigida'])} e o "
            f"micro-F1 de {f3(r['micro_f1_amostra_original'])} para {f3(r['micro_f1_amostra_corrigida'])}. Diferenças "
            "pequenas entre modelos devem, portanto, ser lidas com cautela. A Seção 5.4 repete a análise para o Jev.")

D.section("Efeito da formulação da tarefa e do vazamento")
if single is not None:
    s = single.set_index("cenario")
    rows = []
    for k, lab in [("S0-registros (com vazamento)", "S0, divisão por registro (com vazamento)"),
                   ("S0-agrupado (sem vazamento)", "S0, divisão por texto (sem vazamento)"),
                   ("C1 (curado)", "C1, classe única curada"),
                   ("C2 (curado)", "C2, curada sem classes amplas")]:
        if k in s.index:
            r = s.loc[k]
            rows.append([lab, n_(r["textos"]), int(r["classes"]), f3(r["macro_f1"]), f3(r["accuracy"])])
    mrow = classical[classical.model == "br_svm"].iloc[0]
    rows.append(["B, multirrótulo (BR + SVM, per_label+min1)", n_(B.n), B.n_labels, f3(mrow["macro_f1"]),
                 f"{f3(mrow['exact_match'])} (exact match)"])
    top1 = s[s.index.str.startswith("B multirr")]
    if len(top1):
        rows.append(["B, mesmo modelo forçado a 1 rótulo (top-1)", n_(B.n), B.n_labels, "-",
                     f"{f3(top1.iloc[0]['accuracy'])} (rótulo previsto ∈ verdadeiros)"])
    D.p(f"A Tabela {D.next_tab()} compara as formulações com o mesmo tipo de modelo (TF-IDF e SVM linear). "
        "Na formulação de classe única sobre os registros originais, a divisão por registro e a divisão por texto "
        "produzem números diferentes, o que mostra que o protocolo altera o resultado mesmo sem mudar o modelo. "
        "A curadoria de classe única eleva o macro-F1, mas à custa de descartar parte dos textos. A formulação "
        "multirrótulo usa praticamente todo o corpus e alcança macro-F1 do mesmo patamar da curadoria.")
    D.table("Mesma família de modelo sob diferentes formulações (TF-IDF + SVM linear, 5 folds)",
            ["Cenário", "Textos", "Classes", "Macro-F1", "Acurácia"],
            rows, [3700, 1250, 950, 1172, 2000], align=["left", "center", "center", "center", "center"], font=17)
    leak = s.loc["S0-registros (com vazamento)"]
    grp = s.loc["S0-agrupado (sem vazamento)"]
    D.p(f"Dois pontos se destacam. Primeiro, com 40 classes e duplicatas, a acurácia fica limitada pelo teto "
        f"de {pct(stats['single_label_accuracy_ceiling'])}: o mesmo texto aparece com rótulos diferentes, e o "
        f"modelo só pode acertar um deles. A divisão por registro obteve macro-F1 de {f3(leak['macro_f1'])} e a "
        f"divisão por texto, {f3(grp['macro_f1'])}. O efeito do vazamento aqui é atípico: como as cópias do "
        "mesmo texto têm rótulos diferentes, ver uma cópia no treino não ajuda a acertar a outra no teste, e pode "
        "até atrapalhar. Segundo, quando o modelo multirrótulo é forçado a escolher um único rótulo, o rótulo "
        "escolhido está entre os verdadeiros na grande maioria dos casos, o que indica que o baixo desempenho em "
        "S0 vem da formulação, e não da incapacidade do modelo de reconhecer a especialidade.")
else:
    D.p("[[Tabela de formulações: rodar scripts/04_run_single_label.py e gerar de novo.]]")

D.section("Baselines clássicos multirrótulo")
rows = []
for _, r in classical.iterrows():
    rows.append([NAMES.get(r["model"], r["model"]), f"{f3(r['macro_f1'])} ({f3(r['macro_f1_ci_low'])}-{f3(r['macro_f1_ci_high'])})",
                 f3(r["micro_f1"]), f3(r["samples_f1"]), f3(r["exact_match"]), f3(r["hamming_loss"]), f3(r["ece"])])
D.p(f"A Tabela {D.next_tab()} apresenta os resultados dos modelos clássicos na variante B com a estratégia "
    f"fixada a priori. O melhor macro-F1 foi do {NAMES.get(best_name, best_name)}, com {f3(best['macro_f1'])}, "
    f"acima do valor de 0,797 obtido no pré-projeto com limiar fixo, efeito do ajuste de C e dos limiares por "
    f"rótulo na validação interna.")
D.table("Modelos clássicos na variante B (estratégia per_label+min1; IC 95% por bootstrap)",
        ["Modelo", "Macro-F1 (IC 95%)", "Micro-F1", "Samples-F1", "Exact match", "Hamming", "ECE"],
        rows, [2400, 1900, 950, 1050, 1050, 900, 822], font=17)

strat = allB[allB.family == "classical"].pivot_table(index="model", columns="strategy", values="macro_f1")
order = ["t0.5", "t0.5+min1", "global", "global+min1", "per_label", "per_label+min1", "top1"]
strat = strat[[c for c in order if c in strat.columns]]
srows = [[NAMES.get(m, m)] + [f3(strat.loc[m, c]) for c in strat.columns] for m in strat.index]
ex = allB[allB.family == "classical"].pivot_table(index="model", columns="strategy", values="exact_match")
gain = (strat["per_label+min1"] - strat["t0.5"])
g_lp = gain.get("lp_svm", np.nan)
g_other = gain.drop("lp_svm", errors="ignore")
D.p(f"A Tabela {D.next_tab()} mostra a sensibilidade às estratégias de decisão. Passar do limiar fixo de 0,5 "
    f"para limiares por rótulo com ao menos um rótulo aumentou o macro-F1 entre {f3(g_other.min())} e "
    f"{f3(g_other.max())} nos modelos de Binary Relevance, cadeias e ML-kNN, e em {f3(g_lp)} no Label "
    "Powerset, cujas marginais não são calibradas e dependem muito do limiar. Mesmo o menor desses ganhos é "
    "comparável à diferença entre os melhores modelos, o que confirma que a regra de decisão precisa "
    "ser reportada junto com o modelo. A estratégia top-1, que força um único rótulo por documento, tem o pior "
    "macro-F1 em todos os modelos, outra evidência de que a natureza do corpus é multirrótulo.")
D.table("Macro-F1 por estratégia de decisão, modelos clássicos, variante B",
        ["Modelo"] + list(strat.columns), srows, [2272] + [972] * len(strat.columns), font=16)
_cs = allB[allB.family == "classical"].copy()
_cs["model"] = _cs["model"].map(lambda m: NAMES.get(m, m))
_viz.strategy_lines(_cs, path=WORK / "fig" / "strategies_classical_B.png")
D.figure(WORK / "fig" / "strategies_classical_B.png",
         "Efeito da estratégia de decisão sobre macro-F1, micro-F1 e exact match, modelos clássicos (variante B)",
         width_cm=16)

worst = plB[best_name].sort_values().head(5)
bestl = plB[best_name].sort_values(ascending=False).head(3)
D.p(f"Por rótulo (Figura {D.next_fig()}), os mais difíceis para o {NAMES.get(best_name, best_name)} foram "
    + ", ".join(f"*{k}* ({f3(v_)})" for k, v_ in worst.items())
    + ". Os mais fáceis foram " + ", ".join(f"*{k}* ({f3(v_)})" for k, v_ in bestl.items())
    + ". Rótulos com vocabulário próprio e bem delimitado são reconhecidos quase sem erro; os mais difíceis são "
      "rótulos amplos (*General Medicine*), rótulos que dependem do tipo de paciente e não do órgão "
      "(*Pediatrics - Neonatal*) ou especialidades com poucos exemplos e sobreposição com outras.")
_cl = [m for m in ["br_lr", "br_svm", "lp_svm", "cc_lr", "mlknn"] if m in plB.columns]
_hm = plB[["support"] + _cl].rename(columns=lambda c: NAMES.get(c, c))
_viz.per_label_heatmap(_hm, path=WORK / "fig" / "per_label_classical_B.png")
D.figure(WORK / "fig" / "per_label_classical_B.png", "F1 por rótulo dos modelos clássicos na variante B", width_cm=15)

if mainA is not None:
    ca = mainA[mainA.family == "classical"].set_index("model")
    cb_ = classical.set_index("model")
    rowsA = [[NAMES.get(m, m), f3(cb_.loc[m, "macro_f1"]), f3(ca.loc[m, "macro_f1"]),
              f3(cb_.loc[m, "exact_match"]), f3(ca.loc[m, "exact_match"])] for m in cb_.index if m in ca.index]
    _mb, _ma = mainB.set_index("model"), mainA.set_index("model")
    for _m in ("dm_jev_membership_noul",):
        if _m in _mb.index and _m in _ma.index:
            rowsA.append([NAMES.get(_m, _m), f3(_mb.loc[_m, "macro_f1"]), f3(_ma.loc[_m, "macro_f1"]),
                          f3(_mb.loc[_m, "exact_match"]), f3(_ma.loc[_m, "exact_match"])])
    D.p(f"Na variante A, que inclui os tipos de documento, o desempenho cai (Tabela {D.next_tab()}). Os rótulos "
        "de tipo de documento, como *Consult - History and Phy.* e *Discharge Summary*, dependem da forma e não "
        "do conteúdo clínico e se sobrepõem a todas as especialidades, o que reforça a escolha da variante B "
        "como formulação principal.")
    D.table("Variante B (só especialidades) contra variante A (todos os rótulos)",
            ["Modelo", "Macro-F1 B", "Macro-F1 A", "Exact match B", "Exact match A"],
            rowsA, [2872, 1550, 1550, 1550, 1550], font=17)
else:
    D.p("[[Comparação com a variante A: aguardando a execução completa dos clássicos na variante A.]]")

D.section("Modelo de decisão: Jev")


def gv(model, strat, col, df=None):
    df = allB if df is None else df
    r = df[(df.model == model) & (df.strategy == strat)]
    return float(r.iloc[0][col]) if len(r) else float("nan")


JN, JC, JNO, JTO, JCR = ("dm_jev_membership_noul", "dm_jev_membership_choice", "dm_jev_name_only_noul",
                         "dm_jev_topic_noul", "dm_jev_criteria_membership_noul")
have_dm = JN in set(allB.model)
mB = mainB.set_index("model")
DM_ROWS = [("br_lr", "BR + Regressão Logística (referência)", "per_label+min1"),
           (JN, "Jev, noul: nome + descrição", "per_label+min1"),
           (JNO, "Jev, noul: só o nome", "per_label+min1"),
           (JTO, "Jev, noul: só a descrição", "per_label+min1"),
           (JCR, "Jev, noul: com critérios", "per_label+min1"),
           (JC, "Jev, choice: top-1", "top1"),
           (JC, "Jev, choice: limiar por rótulo", "per_label+min1")]
dm_rows, dm_hl = [], set()
for i, (m, lab, st) in enumerate(DM_ROWS):
    r = allB[(allB.model == m) & (allB.strategy == st)]
    if len(r):
        r = r.iloc[0]
        ci = (f"{f3(mB.loc[m, 'macro_f1_ci_low'])}-{f3(mB.loc[m, 'macro_f1_ci_high'])}"
              if st == "per_label+min1" and m in mB.index else "-")
        dm_rows.append([lab, f3(r["macro_f1"]), ci, f3(r["micro_f1"]), f3(r["exact_match"]), f3(r.get("brier")), f3(r.get("ece"))])
    else:
        dm_rows.append([lab, "", "", "", "", "", ""])
        dm_hl |= {(i, j) for j in range(1, 7)}

if have_dm:
    jm, rm = gv(JN, "per_label+min1", "macro_f1"), gv("br_lr", "per_label+min1", "macro_f1")
    km = gv("mlknn", "per_label+min1", "macro_f1")
    D.p(f"Sem nenhum treino, o Jev alcançou macro-F1 de {f3(jm)} na variante B (IC 95% de "
        f"{f3(mB.loc[JN, 'macro_f1_ci_low'])} a {f3(mB.loc[JN, 'macro_f1_ci_high'])}), com a mesma estratégia de "
        f"decisão dos modelos clássicos (Tabela {D.next_tab()}). O valor fica {f3(rm - jm)} abaixo do BR + Regressão "
        f"Logística ({f3(rm)}) e no patamar do ML-kNN ({f3(km)}), o modelo supervisionado mais simples da comparação. "
        f"A distância é maior no exact match ({f3(gv(JN, 'per_label+min1', 'exact_match'))} contra "
        f"{f3(gv('br_lr', 'per_label+min1', 'exact_match'))}) do que no micro-F1 "
        f"({f3(gv(JN, 'per_label+min1', 'micro_f1'))} contra {f3(gv('br_lr', 'per_label+min1', 'micro_f1'))}): o Jev "
        "acerta a maior parte dos rótulos de cada nota, mas erra com mais frequência a combinação completa.")
else:
    D.p(f"[[Resultados pendentes: rodar o Jev (roteiro, etapa 3) e gerar de novo este documento.]] A Tabela "
        f"{D.next_tab()} reunirá o Jev na variante B.")
D.table("Jev na variante B, sem treino, com limiares ajustados nos demais folds, e a referência supervisionada",
        ["Modelo / pergunta", "Macro-F1", "IC 95%", "Micro-F1", "Exact match", "Brier", "ECE"],
        dm_rows, [2900, 1000, 1350, 1000, 1150, 820, 852], align=["left"] + ["center"] * 6, font=16,
        highlight_cells=dm_hl)
if have_dm:
    t05, rt05 = gv(JN, "t0.5", "macro_f1"), gv("br_lr", "t0.5", "macro_f1")
    D.p(f"O único uso de rótulos pelo Jev é a escolha de limiares nos textos dos demais folds. Com limiar fixo de "
        f"0,5, sem rótulo nenhum, o macro-F1 é {f3(t05)}; o limiar por rótulo acrescenta {f3(jm - t05)}. O mesmo ajuste "
        f"acrescenta {f3(rm - rt05)} ao BR + Regressão Logística, o que mostra que a regra de decisão pesa de forma "
        "parecida nas duas famílias.")
    no, to, cr = (gv(JNO, "per_label+min1", "macro_f1"), gv(JTO, "per_label+min1", "macro_f1"),
                  gv(JCR, "per_label+min1", "macro_f1"))
    plb = plB if JNO in plB.columns else None
    neph = (f3(plb.loc["Nephrology", JNO]), f3(plb.loc["Nephrology", JN])) if plb is not None else ("-", "-")
    neur = (f3(plb.loc["Neurology", JNO]), f3(plb.loc["Neurology", JN])) if plb is not None else ("-", "-")
    D.p(f"As ablações do enunciado mostram que o nome do rótulo carrega a decisão. Só com o nome, o macro-F1 é "
        f"{f3(no)}, praticamente igual ao do enunciado completo ({f3(jm)}), com intervalos de confiança sobrepostos; só com a descrição, cai para {f3(to)}; e "
        f"critérios explícitos de verdadeiro e falso não ajudam ({f3(cr)}). O resultado é coerente com a observação de "
        "que, nesses modelos, o nome do rótulo prevalece sobre a definição [@labels2026]. Em alguns rótulos, a "
        "descrição escrita pelo autor chegou a atrapalhar: em *Nephrology*, o F1 é "
        f"{neph[0]} só com o nome e {neph[1]} com a descrição, que fala de insuficiência renal e diálise, enquanto o "
        "corpus põe nesse rótulo também procedimentos cirúrgicos (38% das notas de *Nephrology* têm *Surgery*), como "
        f"transplantes renais e fístulas para hemodiálise; em *Neurology*, {neur[0]} contra {neur[1]}, e 42% das "
        "notas do rótulo são laudos de imagem (com *Radiology*), que a descrição não menciona.")
    D.p(f"A pergunta choice única, equivalente à formulação de classe única, rende macro-F1 de "
        f"{f3(gv(JC, 'top1', 'macro_f1'))} quando se toma só a opção mais provável, com exact match de "
        f"{f3(gv(JC, 'top1', 'exact_match'))}. Mesmo com limiar por rótulo, ela prevê em média "
        + f"{gv(JC, 'per_label+min1', 'label_cardinality_pred'):.2f}".replace(".", ",")
        + " rótulos por nota, contra 1,73 no gabarito, porque uma distribuição única sobre as opções não "
        "representa bem documentos com várias especialidades. A formulação com uma pergunta noul por rótulo é, "
        "portanto, a adequada, a mesma conclusão a que chegam os modelos clássicos forçados a um único rótulo.")
    # figura: diferença de F1 por rótulo
    dd = (plB[JN] - plB["br_lr"]).sort_values()
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    colors = ["#f47230" if x < 0 else "#257de0" for x in dd.values]
    ax.barh(range(len(dd)), dd.values, color=colors, height=0.66)
    ax.set_yticks(range(len(dd)))
    ax.set_yticklabels([f"{l} (n={int(plB.loc[l, 'support'])})" for l in dd.index], fontsize=7.5)
    ax.axvline(0, color="#666666", lw=0.8)
    for y_, val in enumerate(dd.values):
        ax.text(val + (0.008 if val >= 0 else -0.008), y_, f"{val:+.2f}".replace(".", ","), va="center",
                ha="left" if val >= 0 else "right", fontsize=7, color="#191919")
    ax.set_xlabel("F1 do Jev menos F1 do BR + Regressão Logística", color="#666666", fontsize=8.5)
    ax.set_xlim(dd.min() - 0.08, dd.max() + 0.08)
    ax.grid(axis="x", color="#e7e7e7", lw=0.6)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(colors="#666666", labelsize=7.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#257de0", label="Jev melhor"), Patch(color="#f47230", label="BR + RL melhor")],
              loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(WORK / "fig" / "jev_vs_brlr_per_label.png", dpi=300, facecolor="white")
    plt.close(fig)
    worse = dd.head(4)
    better = dd.tail(3)[::-1]
    D.p(f"Por rótulo (Figura {D.next_fig()}), o Jev supera com folga o modelo supervisionado em "
        + _join([f"*{k}* (+{f3(v_)})" for k, v_ in better.items() if v_ > 0.05])
        + ", especialidades com poucos exemplos de treino (27 textos em *Cosmetic / Plastic Surgery* e em "
        "*Dentistry*) e vocabulário muito característico, em que o conhecimento geral do modelo compensa a falta "
        f"de dados, e fica a no máximo 0,05 dele em outras {int((dd.abs() <= 0.05).sum())}. Perde mais em " + _join([f"*{k}* ({f3(v_)})" for k, v_ in worse.items()])
        + ", rótulos que dependem de convenções do site: *Sleep Medicine* inclui EEG feito em vigília, e *Physical "
        "Medicine - Rehab* depende do serviço que produziu a nota, não do órgão tratado. O modelo supervisionado "
        "aprende essas convenções com os rótulos; o Jev, não.")
    D.figure(WORK / "fig" / "jev_vs_brlr_per_label.png",
             "Diferença de F1 por rótulo entre o Jev (noul, nome + descrição) e o BR + Regressão Logística, variante B",
             width_cm=14)
    # calibração
    from mtml.metrics import reliability_curve  # noqa: E402
    curves = {}
    for m, lab in [("br_lr", "BR + Regressão Logística"), ("mlknn", "ML-kNN"), (JN, "Jev (noul)"), (JC, "Jev (choice)")]:
        try:
            fpm = FoldPredictions.load("B", m)
            curves[lab] = (*reliability_curve(B.Y, fpm.scores), None)
        except Exception:
            pass
    viz_rel(curves, WORK / "fig" / "reliability_main_B.png")
    D.p(f"Quanto à calibração, o erro agregado do Jev é baixo sem nenhum ajuste (Brier "
        f"{f3(gv(JN, 'per_label+min1', 'brier'))}, ECE {f3(gv(JN, 'per_label+min1', 'ece'))}), mas maior que o da "
        f"regressão logística (Brier {f3(gv('br_lr', 'per_label+min1', 'brier'))}, ECE "
        f"{f3(gv('br_lr', 'per_label+min1', 'ece'))}). O diagrama de confiabilidade (Figura {D.next_fig()}) mostra "
        "onde está a diferença: na formulação noul, o Jev superestima a pertinência nas faixas intermediárias "
        "(entre as notas a que atribui cerca de 0,45, menos de 20% têm o rótulo), e o ECE só fica baixo porque a "
        "maior parte dos escores está perto de 0 ou de 1. Na formulação choice ocorre o oposto: a probabilidade "
        "dividida entre as opções subestima rótulos secundários. É por isso que o limiar ajustado por rótulo, e não "
        "o limiar fixo de 0,5, é a forma adequada de usar esses escores.")
    D.figure(WORK / "fig" / "reliability_main_B.png", "Diagrama de confiabilidade: escores previstos contra a "
             "fração de positivos observada (variante B)", width_cm=10.5)
    if mainA is not None and JN in set(mainA.model):
        mA = mainA.set_index("model")
        plA = pd.read_csv(TAB / "per_label_f1_A.csv", index_col=0)
        D.p(f"Na variante A, com os tipos de documento, o Jev fica em {f3(mA.loc[JN, 'macro_f1'])}, contra "
            f"{f3(mA['macro_f1'].max())} do melhor clássico, uma distância semelhante à da variante B. Entre os tipos de "
            f"documento, reconhece bem as cartas (*Letters*, F1 de {f3(plA.loc['Letters', JN])}), que têm forma "
            f"própria, e mal as notas de consultório (*Office Notes*, {f3(plA.loc['Office Notes', JN])}), rótulo que "
            "é pura convenção do site.")
    if (TAB / "audit_vs_models.csv").exists():
        avm2 = pd.read_csv(TAB / "audit_vs_models.csv").set_index("model")
        if JN in avm2.index:
            a_j, a_r = avm2.loc[JN], avm2.loc["br_lr"]
            D.p(f"Por fim, o ruído de rótulo não explica a distância entre as famílias. Nos 14 problemas encontrados "
                f"pela auditoria, o Jev concorda com o revisor em {int(a_j['concorda_com_auditor'])}, contra "
                f"{int(a_r['concorda_com_auditor'])} do BR + Regressão Logística, e corrigir os rótulos da amostra eleva "
                f"o exact match dos dois em proporção parecida ({f3(a_j['exact_amostra_original'])} para "
                f"{f3(a_j['exact_amostra_corrigida'])} no Jev, {f3(a_r['exact_amostra_original'])} para "
                f"{f3(a_r['exact_amostra_corrigida'])} no modelo supervisionado). O ruído penaliza as duas famílias de "
                "forma semelhante.")

D.section("Comparação geral e testes estatísticos")
MAIN = [m for m in ["br_lr", "br_svm", "lp_svm", "cc_lr", "mlknn", JN, JC] if m in plB.columns]
if len(MAIN) >= 3:
    frm = ST.friedman_nemenyi(plB[MAIN].to_numpy(), [NAMES.get(m, m) for m in MAIN])
    ranks = sorted(frm["avg_ranks"].items(), key=lambda kv: kv[1])
    D.p(f"O teste de Friedman sobre o F1 por rótulo, com os cinco modelos clássicos e as duas formulações principais "
        f"do Jev ({frm['N']} rótulos, {frm['k']} modelos), rejeita a hipótese de desempenho igual (p = "
        + f"{frm['friedman_p']:.1e}".replace(".", ",") + "). Os postos médios foram: "
        + "; ".join(f"{m} {f3(r)}" for m, r in ranks)
        + f". Com diferença crítica de Nemenyi de {f3(frm['nemenyi_cd'])} (Figura {D.next_fig()}), "
        + _nemenyi_sentence(frm))
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(MAIN) + 2.3))
    ST.plot_cd_diagram(frm["avg_ranks"], frm["nemenyi_cd"], ax=ax)
    fig.tight_layout()
    fig.savefig(WORK / "fig" / "cd_main_B.png", dpi=300, facecolor="white")
    plt.close(fig)
    D.figure(WORK / "fig" / "cd_main_B.png", "Diagrama de diferença crítica (postos médios do F1 por rótulo, "
             "variante B); barras azuis ligam modelos sem diferença significativa", width_cm=15)
pw = TAB / "pairwise_vs_br_lr_B.csv"
if pw.exists():
    P = pd.read_csv(pw)
    prow = [[NAMES.get(r["model"], r["model"]), f3(r["ttest_mean_diff"]), f"{r['ttest_p']:.3f}".replace(".", ","),
             f"{r['wilcoxon_p']:.3f}".replace(".", ","),
             f"{f3(r['boot_ci_low'])} a {f3(r['boot_ci_high'])}"] for _, r in P.iterrows()]
    D.p(f"A Tabela {D.next_tab()} compara cada modelo com o BR + Regressão Logística. Todas as configurações do Jev "
        "ficam abaixo da referência com significância nos três testes, assim como o ML-kNN; o ECC se distingue da "
        "referência em dois dos três testes, e os demais clássicos, em nenhum.")
    D.table("Comparações pareadas com BR + Regressão Logística (variante B)",
            ["Modelo", "Δ macro-F1 (folds)", "p (t corrigido)", "p (Wilcoxon, rótulos)", "IC 95% Δ (bootstrap)"],
            prow, [2900, 1450, 1400, 1650, 1672], font=16)

D.section("Custo computacional")
from mtml.predictions import FoldPredictions  # noqa: E402
crow = [[NAMES.get(r["model"], r["model"]), "CPU (notebook, 2 núcleos)", f"{r['train_s']:.0f}".replace(".", ","),
         f"{r['infer_ms_doc']:.2f}".replace(".", ","), "0"] for _, r in classical.iterrows()]
jev_meta = None
try:
    jev_meta = FoldPredictions.load("B", "dm_jev_membership_noul").meta
except Exception:
    pass
if jev_meta:
    crow.append(["Jev (noul + choice)", "API TypeSafe", "0 (sem treino)",
                 f"{jev_meta.get('inference_ms_per_doc', 0):.0f}".replace(".", ","),
                 f"{jev_meta.get('cost_usd', 0):.2f}".replace(".", ",")])
    hl = set()
else:
    crow.append(["Jev (noul + choice)", "API TypeSafe", "0 (sem treino)", "", ""])
    hl = {(len(crow) - 1, 3), (len(crow) - 1, 4)}
if jev_meta:
    tok_doc = jev_meta.get("input_tokens_total", 0) / B.n
    _tok = f"{tok_doc:,.0f}".replace(",", ".")
    _usd = f"{jev_meta.get('cost_usd', 0):.2f}".replace(".", ",")
    _ms = f"{jev_meta.get('inference_ms_per_doc', 0):.0f}"
    D.p(f"A Tabela {D.next_tab()} resume o custo. Os modelos clássicos treinam em segundos e classificam um "
        "documento em menos de um milissegundo num computador pessoal, mas precisam de dados rotulados. O Jev "
        f"dispensa treino e é cobrado por token de entrada: cada nota, com as 24 perguntas, consumiu em média "
        f"{_tok} tokens, e a rodada completa da variante B custou US$ {_usd}. A latência, perto de {_ms} ms por "
        "nota, inclui a ida e volta pela rede; com quatro requisições em paralelo, a variante B inteira foi "
        "processada em cerca de 3 minutos. Todas as execuções do Jev deste trabalho, incluindo ablações e a "
        "variante A, custaram US$ 1,12. Há ainda uma diferença que não aparece na tabela: o Jev exige enviar o "
        "texto a um serviço externo, o que, com prontuários reais, esbarra na Lei Geral de Proteção de Dados; os "
        "modelos clássicos e os modelos de decisão de pesos abertos rodam localmente.")
else:
    D.p(f"A Tabela {D.next_tab()} resume o custo. Os modelos clássicos treinam em segundos e classificam um "
        "documento em menos de um milissegundo em CPU, mas precisam de dados rotulados. [[Completar com o Jev.]]")
D.table("Custo de treino e inferência na variante B (treino somado nos 5 folds, sem a validação interna)",
        ["Modelo", "Execução", "Treino (s)", "Inferência (ms/doc)", "Custo (US$)"],
        crow, [2700, 2100, 1400, 1600, 1272], font=17, highlight_cells=hl)

D.section("Análise de erros")
from mtml.decision import apply_strategy  # noqa: E402
from mtml.evaluate import confusion_pairs  # noqa: E402
from mtml.predictions import FoldPredictions  # noqa: E402

fpb = FoldPredictions.load("B", best_name)
Pb, _ = apply_strategy(fpb, B.Y, "per_label+min1")
cp = confusion_pairs(B.Y, Pb, B.label_names, top=8)
gm_n = int(((cp.esquecido == "General Medicine") | (cp.atribuido == "General Medicine")).sum())
D.p(f"A Tabela {D.next_tab()} lista os pares mais frequentes de rótulo esquecido e rótulo atribuído no lugar, "
    f"no mesmo documento, para o {NAMES.get(best_name, best_name)}. {gm_n} dos {len(cp)} pares mais frequentes "
    "envolvem *General Medicine*, um rótulo amplo cujo uso depende mais da convenção do site que do conteúdo: "
    "notas de consulta de cardiologia ou gastroenterologia, por exemplo, ora aparecem também como medicina "
    "geral, ora não. Esses casos serão cruzados com a auditoria para separar erro do modelo de ruído de "
    "rótulo; a Seção 5.1 mostra que, nas notas auditadas, a maior parte desses desacordos é ruído do rótulo.")
D.table(f"Pares mais frequentes (rótulo esquecido, rótulo atribuído) do {NAMES.get(best_name, best_name)}",
        ["Rótulo esquecido", "Rótulo atribuído", "Documentos"],
        [[r["esquecido"], r["atribuido"], int(r["docs"])] for _, r in cp.iterrows()],
        [3700, 3700, 1672], align=["left", "left", "center"], font=17)

D.section("Ameaças à validade")
D.bullets([
    "**Ruído de rótulo:** os rótulos vêm da organização do site, não de anotação médica. A auditoria estimou "
    "que cerca de 7% das notas têm algum problema; a avaliação usa os rótulos originais, e o ruído pode penalizar "
    "mais o modelo sem treino, que não aprende as convenções do site;",
    "**Auditoria por um único revisor:** o revisor não é profissional de saúde, e não houve um segundo anotador "
    "para medir concordância; a coluna de confiança registra os casos que dependeriam de conhecimento médico;",
    "**Corpus único e em inglês:** os resultados podem não se transferir para prontuários reais ou para o "
    "português, embora a metodologia possa ser reaplicada;",
    "**Modelo fechado e recente:** o Jev é acessado por API e pode mudar; a versão foi fixada (*jev-1.14.0*) e "
    "todas as respostas foram guardadas, mas a reprodução exata depende da disponibilidade dessa versão;",
    "**Possível contaminação:** o MTSamples é público e pode ter sido visto no pré-treino do Jev, o que "
    "favoreceria o modelo de decisão;",
    "**Uso dos rótulos pelo modelo sem treino:** os limiares do Jev são ajustados com rótulos dos demais folds. "
    "Isso é necessário para comparar estratégias de decisão em igualdade com os modelos clássicos, e a "
    "estratégia de limiar fixo (sem nenhum rótulo) é reportada para mostrar o desempenho puramente sem treino.",
])
D.add(X.sect_break("rIdHdr5"))

# ===================================================================== CAPÍTULO 6
D.chapter("Conclusão e Trabalhos Futuros")
D.p("Este trabalho partiu da constatação de que o MTSamples, tratado na literatura como um problema de classe "
    "única, é por natureza multirrótulo: a maioria das transcrições aparece sob mais de uma categoria, o que "
    f"impõe um teto de {pct(stats['single_label_accuracy_ceiling'])} de acurácia e cria vazamento quando a "
    "divisão é feita por registro. A reformulação proposta usa quase todo o corpus e permite que um modelo "
    f"linear simples alcance macro-F1 de {f3(best['macro_f1'])} sob um protocolo sem vazamento.")
D.p("Os resultados dos modelos clássicos indicam que a formulação da tarefa e a regra de decisão explicam uma "
    "parte da variação de desempenho comparável à troca de modelo. A auditoria manual mostrou que os rótulos "
    "agregados são confiáveis na maior parte das notas, mas que o ruído restante, perto de 7% das notas, basta para "
    "contar como erro predições que estão corretas.")
if have_dm:
    D.p(f"Quanto à pergunta de pesquisa, o Jev, usado sem nenhum treino, não alcança os modelos clássicos "
        f"supervisionados: seu macro-F1 de {f3(jm)} fica {f3(rm - jm)} abaixo do BR + Regressão Logística, diferença "
        "significativa nos três testes pareados e que não se explica pelo ruído de rótulo. Ainda assim, ele chega ao "
        "nível do ML-kNN sem ver um único exemplo rotulado, supera o modelo supervisionado nas especialidades com "
        "poucos exemplos, tem erro de calibração baixo no agregado, embora superestime a pertinência nas faixas intermediárias, e processou o corpus inteiro em minutos, "
        "por centavos. As ablações mostram que ele decide principalmente pelo nome do rótulo, e que as perdas se "
        "concentram em rótulos definidos por convenções do site, que só um modelo treinado com esses rótulos aprende.")
    D.p("Na prática, quando há dados rotulados em quantidade, um classificador linear sobre TF-IDF continua sendo a "
        "escolha mais precisa, mais barata e que roda localmente. O modelo de decisão tipado é uma alternativa "
        "viável quando os rótulos ainda não existem, quando o conjunto de especialidades muda com frequência ou "
        "quando uma categoria tem poucos exemplos, desde que o envio do texto a um serviço externo seja permitido; "
        "nesse cenário, os modelos de pesos abertos da mesma categoria são o próximo passo natural.")
D.section("Trabalhos futuros")
D.bullets([
    "Comparar com modelos Transformer clínicos ajustados (ClinicalBERT, BioBERT) e com LLMs generativos, cujo "
    "código já está implementado no repositório;",
    "Avaliar modelos de decisão de pesos abertos (Strands Decider, Clef) e ajustá-los ao domínio clínico com os "
    "scripts de treino publicados;",
    "Reanotar o corpus com apoio de especialistas, a partir dos casos apontados pela auditoria e pela análise de erros;",
    "Estender a metodologia a textos clínicos em português, com modelos como o BioBERTpt [@schneider2020];",
    "Submeter os resultados a eventos nacionais, como o SBCAS ou o STIL.",
])
D.add(X.sect_break("rIdHdr6"))

# ===================================================================== BIBLIOGRAFIA
D.add(X.chapter_heading("", "Bibliografia"))
D.toc.append(("Bibliografia", 0))
D.add(X.para("(Ordenação alfabética pelo sobrenome do primeiro autor.)", indent_first=False))
for k in ORDER:
    D.add(X.ref_item(REFS[k]))
D.add(X.sect_break("rIdHdr7"))

# ===================================================================== APÊNDICES
D.add(X.chapter_heading("Apêndice A", "Descrição dos rótulos"))
D.toc.append(("Apêndice A Descrição dos rótulos", 0))
from mtml.labels import DESCRIPTIONS, DOCUMENT_TYPES  # noqa: E402

D.p("Descrições usadas nas perguntas enviadas ao modelo de decisão. Os rótulos marcados como "
    "tipo de documento só fazem parte da variante A.")
lfA = pd.read_csv(TAB / "label_freq_A.csv", index_col=0)["textos"]
lfB = pd.read_csv(TAB / "label_freq_B.csv", index_col=0)["textos"]
lrows = []
for l in sorted(lfA.index):
    lrows.append([l + (" (tipo de documento)" if l in DOCUMENT_TYPES else ""), DESCRIPTIONS.get(l, ""),
                  str(int(lfB.get(l, 0))) if l in lfB.index else "-", str(int(lfA[l]))])
D.table("Rótulos, descrições e número de textos nas variantes B e A",
        ["Rótulo", "Descrição (em inglês, como nas perguntas)", "B", "A"], lrows, [2600, 5072, 700, 700],
        align=["left", "left", "center", "center"], font=15)
D.add(X.sect_break("rIdHdr8"))

D.add(X.chapter_heading("Apêndice B", "Repositório e reprodução"))
D.toc.append(("Apêndice B Repositório e reprodução", 0))
D.p("O código está no repositório [[https://github.com/SEU_USUARIO/tcc-mtsamples]], organizado em um pacote "
    "Python (`src/mtml`), scripts numerados por etapa, notebooks e testes automatizados. Os "
    "comandos abaixo reproduzem todos os resultados.")
for cmd in ["pip install -r requirements.txt",
            "python scripts/01_build_dataset.py --download",
            "python scripts/02_make_splits.py",
            "python scripts/03_run_classical.py",
            "python scripts/04_run_single_label.py",
            "export TYPESAFE_API_KEY=<sua chave>",
            "python scripts/07_run_decision_model.py --preset jev",
            "python scripts/08_analyze.py",
            "python -m pytest -q tests/"]:
    D.add(X.para(f"`{cmd}`", indent_first=False, spacing='<w:spacing w:after="0" w:before="0" w:line="276" w:lineRule="auto"/>'))
D.add(X.sect_break("rIdHdr9"))

D.add(X.chapter_heading("Apêndice C", "Perguntas enviadas ao modelo de decisão"))
D.toc.append(("Apêndice C Perguntas enviadas ao modelo de decisão", 0))
from mtml.decision_models import DecisionModelConfig, build_questions  # noqa: E402

D.p("Enunciados das perguntas enviadas ao Jev para o rótulo *Orthopedic*; os demais rótulos seguem o mesmo "
    "molde, com as descrições do Apêndice A.", indent_first=False)
for style, lab in [("membership", "Principal (membership)"), ("name_only", "Só o nome (name_only)"),
                   ("topic", "Só a descrição (topic)")]:
    q = build_questions(["Orthopedic"], DecisionModelConfig(question_style=style, add_choice=False))["l00"]
    D.p(f"**{lab}:** *{q['instructions']}*", indent_first=False)
qc = build_questions(["Orthopedic"], DecisionModelConfig(with_criteria=True, add_choice=False))["l00"]["criteria"]
D.p(f"**Critérios (ablação criteria):** verdadeiro = *{qc['true']}*; falso = *{qc['false']}*", indent_first=False)
D.p("**Pergunta choice:** *Which medical category best describes this medical transcription?*, com cada rótulo "
    "como opção e sua descrição como critério.", indent_first=False)
D.p("**Estado:** o texto da transcrição, cortado em 12.000 caracteres (o corte afeta poucas notas).",
    indent_first=False)

BODY = "".join(D.parts)
json.dump({"figs": D.figs, "tabs": D.tabs, "toc": D.toc}, open(WORK / "out_meta.json", "w"), ensure_ascii=False)


# --------------------------------------------------------------------- pré-textuais e montagem
def build_docx():
    OUT_DIR.mkdir(exist_ok=True)
    tmp = WORK / "build_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(UNP, tmp)
    w = tmp / "word"
    doc = (w / "document.xml").read_text(encoding="utf-8")
    head, body = doc[: doc.index("<w:body>") + 8], doc[doc.index("<w:body>") + 8:]
    paras = re.findall(r"<w:p[ >].*?</w:p>", body, flags=re.S)
    final_sect = body[body.rindex("</w:p>") + 6:]

    def set_text(p, new):
        """troca o texto do parágrafo mantendo a formatação da primeira run com texto."""
        runs = re.findall(r"<w:r>.*?</w:r>|<w:r [^>]*>.*?</w:r>", p, flags=re.S)
        first = next(r for r in runs if "<w:t" in r)
        rpr = re.search(r"<w:rPr>.*?</w:rPr>", first, re.S)
        rpr = rpr.group(0) if rpr else ""
        from xml.sax.saxutils import escape
        new_run = f'<w:r>{rpr}<w:t xml:space="preserve">{escape(new)}</w:t></w:r>'
        out = p
        for r in runs:
            if "<w:t" in r:
                out = out.replace(r, "", 1)
        return out.replace("</w:p>", new_run + "</w:p>")

    P = list(paras)
    P[4] = set_text(P[4], TITLE)
    P[49] = set_text(P[49], TITLE)
    P[23] = set_text(P[23], AUTHOR)
    P[24] = set_text(P[24], "Orientador: " + ADVISOR)
    P[45] = set_text(P[45], AUTHOR.upper())
    P[55] = set_text(P[55], "Monografia apresentada como requisito parcial para obtenção do diploma de "
                            "Bacharel em Engenharia de Computação pela Escola Politécnica de Pernambuco, "
                            "Universidade de Pernambuco.")
    P[63] = set_text(P[63], DATE)
    # título longo ocupa 5 linhas: tira linhas vazias para a data caber na folha de rosto
    for _i in (47, 51, 52, 57, 58, 59, 60):
        P[_i] = ""
    # versão para revisão: sem dedicatória e agradecimentos (o Resumo já abre com quebra de página)
    for _i in range(113, 159):
        P[_i] = ""
    # resumo e abstract
    _j = mainB.set_index("model")
    _jm = _j.loc["dm_jev_membership_noul", "macro_f1"] if "dm_jev_membership_noul" in _j.index else float("nan")
    resumo = (
        "O MTSamples, coleção pública de transcrições médicas, é usado como benchmark de classificação de notas "
        "clínicas por especialidade quase sempre como problema de classe única. Este trabalho mostra que essa "
        f"formulação não se sustenta: das {n_(stats['records_with_text'])} transcrições com texto, só "
        f"{n_(stats['distinct_texts'])} são distintas e {stats['single_label_texts']} têm um único rótulo, o que limita "
        f"a acurácia de classe única a {pct(stats['single_label_accuracy_ceiling'])}. Propõe-se uma versão "
        "multirrótulo documentada do corpus, validada por auditoria manual, e um protocolo sem vazamento em que "
        "limiares e hiperparâmetros são ajustados só no treino. Sob esse protocolo, cinco modelos clássicos "
        "supervisionados são comparados ao Jev, um modelo de decisão tipado que responde perguntas estruturadas com "
        f"probabilidades e é usado sem treino. Com 23 especialidades, o melhor modelo clássico alcançou macro-F1 de "
        f"{f3(best['macro_f1'])}, e o Jev, {f3(_jm)}: abaixo, com diferença significativa, mas no nível de um "
        "classificador supervisionado simples, melhor nas especialidades com poucos exemplos e a um custo de "
        "centavos. As ablações indicam que o Jev decide principalmente pelo nome do rótulo. A regra de decisão alterou "
        "as métricas em magnitude comparável à troca de modelo, e a auditoria estimou que 7,3% das notas têm algum "
        "problema de rótulo, ruído que penaliza as duas famílias de forma semelhante.")
    abstract = (
        "MTSamples, a public collection of medical transcriptions, is used as a benchmark for classifying clinical "
        "notes by specialty, almost always as a single-label problem. This work shows that this formulation does "
        f"not hold: of the {stats['records_with_text']:,} transcriptions with text, only {stats['distinct_texts']:,} "
        f"are distinct and {stats['single_label_texts']} have a single label, which caps single-label accuracy at "
        f"{100 * stats['single_label_accuracy_ceiling']:.1f}%. We propose a documented multi-label version of the "
        "corpus, validated by a manual audit, and a leakage-free protocol in which thresholds and hyperparameters are "
        "tuned on training data only. Under this protocol, five supervised classical models are compared with Jev, "
        "a typed decision model that answers structured questions with probabilities and is used without training. "
        f"With 23 specialties, the best classical model reached a macro-F1 of {best['macro_f1']:.3f} and Jev "
        f"{_jm:.3f}: significantly lower, but on par with a simple supervised classifier, better on specialties with "
        "few examples and at a cost of cents. Ablations indicate that Jev decides mainly from the label name. The "
        "decision rule changed the metrics by a margin comparable to changing the model, and the audit estimated "
        "that 7.3% of the notes have some labeling problem, noise that penalizes both families similarly.")
    kw_pt = "Palavras-chave: classificação multirrótulo; PLN clínico; MTSamples; modelos de decisão; Jev; calibração."
    kw_en = "Keywords: multi-label classification; clinical NLP; MTSamples; decision models; Jev; calibration."
    P[160] = X.para(resumo) + X.para(f"**{kw_pt}**", indent_first=False)
    P[161] = P[162] = P[163] = ""
    P[165] = X.para(abstract) + X.para(f"**{kw_en}**", indent_first=False)
    # sumário (campo TOC por nível de estrutura de tópicos)
    P[168] = X.toc_field('TOC \\o "1-3" \\h \\z \\u',
                         [(t, l) for t, l in D.toc] or [("(atualize o campo)", 0)])
    P[167] = P[169] = ""
    # índices de figuras e tabelas (campos TOC \c sobre SEQ)
    P[171] = X.toc_field('TOC \\h \\z \\c "Figura"', [(f"Figura {n}. {c}", 0) for c, n in D.figs])
    P[172] = P[173] = ""
    P[175] = X.toc_field('TOC \\h \\z \\c "Tabela"', [(f"Tabela {n}. {cite_tokens(c)}", 0) for c, n in D.tabs])
    P[176] = P[177] = ""
    siglas = [("API", "Application Programming Interface"), ("BR", "Binary Relevance"),
              ("CC", "Classifier Chains"), ("ECC", "Ensemble of Classifier Chains"),
              ("ECE", "Expected Calibration Error (erro de calibração esperado)"),
              ("IC", "Intervalo de Confiança"), ("LLM", "Large Language Model (grande modelo de linguagem)"),
              ("LP", "Label Powerset"), ("ML-kNN", "Multi-Label k-Nearest Neighbors"),
              ("PLN", "Processamento de Linguagem Natural"), ("RL", "Regressão Logística"),
              ("SVM", "Support Vector Machine (máquina de vetores de suporte)"),
              ("TF-IDF", "Term Frequency, Inverse Document Frequency")]
    P[181] = "".join(X.para(f"{a}: {b}", indent_first=False,
                            spacing='<w:spacing w:after="40" w:before="40" w:line="276" w:lineRule="auto"/>') for a, b in siglas)
    pre = "".join(P[:184])
    new_body = pre + BODY + final_sect.replace('r:id="rId19"', 'r:id="rIdHdr10"').replace('<w:type w:val="continuous"/>', '<w:type w:val="nextPage"/>')
    (w / "document.xml").write_text(head + new_body, encoding="utf-8")

    # cabeçalhos: um por capítulo, copiando o header3
    h3 = (w / "header3.xml").read_text(encoding="utf-8")
    names = [f"Capítulo {i + 1} - {t}" for i, (t, _) in enumerate([(x[0].split(' ', 2)[2], 0) for x in D.toc if x[1] == 0 and x[0].startswith('Capítulo')])]
    names += ["Bibliografia", "Apêndice A", "Apêndice B", "Apêndice C"]
    rels = (w / "_rels" / "document.xml.rels").read_text(encoding="utf-8")
    ct = (tmp / "[Content_Types].xml").read_text(encoding="utf-8")
    new_rels, new_ct = "", ""
    for i, nm in enumerate(names, start=1):
        fn = f"header{100 + i}.xml"
        (w / fn).write_text(h3.replace("Capítulo 1 - Introdução", nm), encoding="utf-8")
        new_rels += (f'<Relationship Id="rIdHdr{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                     f'relationships/header" Target="{fn}"/>')
        new_ct += (f'<Override PartName="/word/{fn}" ContentType="application/vnd.openxmlformats-officedocument.'
                   f'wordprocessingml.header+xml"/>')
    (w / "media").mkdir(exist_ok=True)
    for rid, path in D.media:
        fn = f"fig_{rid}.png"
        shutil.copy(path, w / "media" / fn)
        new_rels += (f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                     f'relationships/image" Target="media/{fn}"/>')
    (w / "_rels" / "document.xml.rels").write_text(rels.replace("</Relationships>", new_rels + "</Relationships>"), encoding="utf-8")
    (tmp / "[Content_Types].xml").write_text(ct.replace("</Types>", new_ct + "</Types>"), encoding="utf-8")
    # rodapé com o nome do autor
    f3x = (w / "footer3.xml").read_text(encoding="utf-8")
    (w / "footer3.xml").write_text(f3x.replace("Nome do autor", AUTHOR), encoding="utf-8")
    # numeração: uma instância por capítulo, para as seções serem 1.1, 2.1 ...
    num = (w / "numbering.xml").read_text(encoding="utf-8")
    # um abstractNum por capítulo com o número do capítulo fixo no texto (2.%2, 2.%2.%3):
    # funciona no Word, no LibreOffice e no Google Docs
    base = re.search(r'<w:abstractNum [^>]*w:abstractNumId="1".*?</w:abstractNum>', num, re.S).group(0)
    abs_add, num_add = "", ""
    for nid, ch in D.extra_nums:
        a = re.sub(r'w:abstractNumId="1"', f'w:abstractNumId="{nid}"', base, count=1)
        a = re.sub(r'<w:nsid w:val="[0-9A-Fa-f]+"/>', f'<w:nsid w:val="{0x5A000000 + nid:08X}"/>', a)
        a = a.replace('w:val="%1.%2.%3"', f'w:val="{ch}.%2.%3"').replace('w:val="%1.%2"', f'w:val="{ch}.%2"')
        abs_add += a
        num_add += f'<w:num w:numId="{nid}"><w:abstractNumId w:val="{nid}"/></w:num>'
    first_num = num.index("<w:num ")
    num = num[:first_num] + abs_add + num[first_num:]
    num = num.replace("</w:numbering>", num_add + "</w:numbering>")
    (w / "numbering.xml").write_text(num, encoding="utf-8")
    # pedir ao Word para atualizar campos (sumário e índices) ao abrir
    st = (w / "settings.xml").read_text(encoding="utf-8")
    if "updateFields" not in st:
        st = st.replace("<w:compat>", '<w:updateFields w:val="true"/><w:compat>', 1)
    (w / "settings.xml").write_text(st, encoding="utf-8")
    out = OUT_DIR / "Monografia_TCC_Guilherme_Galindo.docx"
    if out.exists():
        out.unlink()
    import subprocess
    subprocess.run(f'cd "{tmp}" && zip -qXrD "{out}" .', shell=True, check=True)
    print("ok", out)
    return out


if __name__ == "__main__":
    from refs import CITED, REFS as _R
    unused, unknown = sorted(set(_R) - CITED), sorted(CITED - set(_R))
    print("referências não citadas:", unused, "| citadas sem entrada:", unknown)
    build_docx()
