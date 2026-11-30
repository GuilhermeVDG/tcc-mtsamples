"""Referências (ordem alfabética, numeradas como no modelo da POLI)."""

REFS = {
    "alsentzer2019": "ALSENTZER, E. et al. Publicly available clinical BERT embeddings. In: **Proceedings of the 2nd Clinical Natural Language Processing Workshop**. Minneapolis: Association for Computational Linguistics, 2019. p. 72-78.",
    "boyle2018": "BOYLE, T. **Medical Transcriptions**: medical transcription data scraped from mtsamples.com. Kaggle, 2018. Disponível em: https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions. Acesso em: 29 set. 2026.",
    "brier1950": "BRIER, G. W. Verification of forecasts expressed in terms of probability. **Monthly Weather Review**, v. 78, n. 1, p. 1-3, 1950.",
    "brown2020": "BROWN, T. B. et al. Language models are few-shot learners. In: **Advances in Neural Information Processing Systems 33 (NeurIPS 2020)**. 2020. p. 1877-1901.",
    "chen2025": "CHEN, Q. et al. Benchmarking large language models for biomedical natural language processing applications and recommendations. **Nature Communications**, v. 16, art. 3280, 2025.",
    "cloudflare2026": "CLOUDFLARE. **Introducing Clef**: our open-source decision models, and new RL fine-tuning platform. 2026. Disponível em: https://blog.cloudflare.com/clef-decision-models/. Acesso em: 25 nov. 2026.",
    "demsar2006": "DEMŠAR, J. Statistical comparisons of classifiers over multiple data sets. **Journal of Machine Learning Research**, v. 7, p. 1-30, 2006.",
    "devlin2019": "DEVLIN, J. et al. BERT: pre-training of deep bidirectional transformers for language understanding. In: **Proceedings of NAACL-HLT 2019**. Minneapolis: ACL, 2019. p. 4171-4186.",
    "guo2017": "GUO, C. et al. On calibration of modern neural networks. In: **Proceedings of the 34th International Conference on Machine Learning (ICML)**. 2017. p. 1321-1330.",
    "jamil2026": "JAMIL, A. et al. An empirical evaluation of dimensionality reduction and class balancing for medical text classification. **Scientific Reports**, v. 16, art. 815, 2026. DOI: 10.1038/s41598-025-30537-w.",
    "kapoor2023": "KAPOOR, S.; NARAYANAN, A. Leakage and the reproducibility crisis in machine-learning-based science. **Patterns**, v. 4, n. 9, art. 100804, 2023.",
    "labels2026": "AZIZI, S.; BAGHAEI POTRAGHLOO, E.; PEDRAM, M. Labels override definitions in Jev-style typed decision models. **arXiv preprint** arXiv:2610.02586, 2026.",
    "lee2020": "LEE, J. et al. BioBERT: a pre-trained biomedical language representation model for biomedical text mining. **Bioinformatics**, v. 36, n. 4, p. 1234-1240, 2020.",
    "lipton2014": "LIPTON, Z. C.; ELKAN, C.; NARYANASWAMY, B. Optimal thresholding of classifiers to maximize F1 measure. In: **Machine Learning and Knowledge Discovery in Databases (ECML PKDD 2014)**. Berlin: Springer, 2014. p. 225-239.",
    "mtsamples": "MTSAMPLES. **Transcribed medical transcription sample reports and examples**. [S. l.], s.d. Disponível em: https://www.mtsamples.com. Acesso em: 29 set. 2026.",
    "nadeau2003": "NADEAU, C.; BENGIO, Y. Inference for the generalization error. **Machine Learning**, v. 52, n. 3, p. 239-281, 2003.",
    "pedregosa2011": "PEDREGOSA, F. et al. Scikit-learn: machine learning in Python. **Journal of Machine Learning Research**, v. 12, p. 2825-2830, 2011.",
    "read2011": "READ, J. et al. Classifier chains for multi-label classification. **Machine Learning**, v. 85, n. 3, p. 333-359, 2011.",
    "salton1988": "SALTON, G.; BUCKLEY, C. Term-weighting approaches in automatic text retrieval. **Information Processing & Management**, v. 24, n. 5, p. 513-523, 1988.",
    "schneider2020": "SCHNEIDER, E. T. R. et al. BioBERTpt: a Portuguese neural language model for clinical named entity recognition. In: **Proceedings of the 3rd Clinical Natural Language Processing Workshop**. ACL, 2020. p. 65-72.",
    "sechidis2011": "SECHIDIS, K.; TSOUMAKAS, G.; VLAHAVAS, I. On the stratification of multi-label data. In: **Machine Learning and Knowledge Discovery in Databases (ECML PKDD 2011)**. Berlin: Springer, 2011. p. 145-158. (Lecture Notes in Computer Science, v. 6913).",
    "sota2": "SOTA2. **Medical text classification on MTSamples (held-out test)**. 2026. Disponível em: https://www.sota2.com/research/sota/medical-text-classification-on-mtsamples-held-out-test. Acesso em: 29 set. 2026.",
    "strands2026": "STRANDS LABS. **Strands Decider**: a small, open source, decision model. 2026. Disponível em: https://github.com/strands-labs/strands-decider. Acesso em: 25 nov. 2026.",
    "tsoumakas2007": "TSOUMAKAS, G.; KATAKIS, I. Multi-label classification: an overview. **International Journal of Data Warehousing and Mining**, v. 3, n. 3, p. 1-13, 2007.",
    "typed2026": "TANG, L.; ZHENG, Y. Typed decision models: an early evidence audit and evaluation checklist. **arXiv preprint** arXiv:2609.32160, 2026.",
    "typesafe2026": "TYPESAFE AI. **System One and Jev documentation**. 2026. Disponível em: https://docs.typesafe.ai. Acesso em: 25 nov. 2026.",
    "vaswani2017": "VASWANI, A. et al. Attention is all you need. In: **Advances in Neural Information Processing Systems 30 (NIPS 2017)**. 2017. p. 5998-6008.",
    "zhang2007": "ZHANG, M.-L.; ZHOU, Z.-H. ML-KNN: a lazy learning approach to multi-label learning. **Pattern Recognition**, v. 40, n. 7, p. 2038-2048, 2007.",
    "zhang2014": "ZHANG, M.-L.; ZHOU, Z.-H. A review on multi-label learning algorithms. **IEEE Transactions on Knowledge and Data Engineering**, v. 26, n. 8, p. 1819-1837, 2014.",
}

ORDER = list(REFS)  # já está em ordem alfabética
NUM = {k: i + 1 for i, k in enumerate(ORDER)}


CITED: set = set()


def cite(*keys):
    CITED.update(keys)
    return "[" + ", ".join(str(n) for n in sorted(NUM[k] for k in keys)) + "]"
