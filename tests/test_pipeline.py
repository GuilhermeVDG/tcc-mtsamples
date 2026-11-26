"""Testes rápidos (CPU, sem internet). Rodar com:  pytest -q tests/"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mtml import decision as DC  # noqa: E402
from mtml import metrics as M  # noqa: E402
from mtml import splits as SP  # noqa: E402
from mtml import stats as ST  # noqa: E402

RAW = ROOT / "data" / "raw" / "mtsamples.csv"


# ----------------------------------------------------------------- dados
@pytest.mark.skipif(not RAW.exists(), reason="CSV original ausente")
def test_corpus_numbers_match_preproject():
    from mtml import data as D

    raw = D.load_raw()
    corpus = D.build_corpus(raw)
    s = D.corpus_stats(raw, corpus)
    assert s["records_with_text"] == 4966
    assert s["distinct_texts"] == 2357
    assert s["single_label_texts"] == 209
    assert abs(s["single_label_accuracy_ceiling"] - 0.4746) < 1e-3
    b = D.build_multilabel(corpus, "B")
    a = D.build_multilabel(corpus, "A")
    assert (b.n, b.n_labels) == (2258, 23)
    assert (a.n, a.n_labels) == (2338, 29)
    c1 = D.build_single_curated(corpus, "C1")
    c2 = D.build_single_curated(corpus, "C2")
    assert (c1.n, len(c1.class_names)) == (1842, 19)
    assert (c2.n, len(c2.class_names)) == (1593, 17)
    # nenhum tipo de documento na variante B
    from mtml.labels import DOCUMENT_TYPES

    assert not set(b.label_names) & DOCUMENT_TYPES


def test_multilabel_folds_no_leak_and_balanced():
    rng = np.random.default_rng(0)
    Y = (rng.random((300, 6)) < 0.2).astype(int)
    Y[Y.sum(1) == 0, 0] = 1
    ids = np.array([f"t{i}" for i in range(300)])
    f = SP.multilabel_folds(Y)
    assert SP.check_no_leakage(ids, f) == 0
    assert np.abs(SP.label_balance_report(Y, f) - Y.mean(0)).max() < 0.05


# ----------------------------------------------------------------- decisão
def test_decision_strategies():
    S = np.array([[0.9, 0.2, 0.1], [0.3, 0.35, 0.1], [0.1, 0.1, 0.8]])
    P = DC.Decider("t0.5").fit(S, S > 0.5).predict(S)
    assert P[1].sum() == 0
    P = DC.Decider("t0.5+min1").fit(S, S > 0.5).predict(S)
    assert P[1].tolist() == [0, 1, 0]
    P = DC.Decider("top1").fit(S, S > 0.5).predict(S)
    assert (P.sum(1) == 1).all()


def test_metrics_and_calibration():
    Y = np.array([[1, 0], [0, 1], [1, 1]])
    assert M.multilabel_report(Y, Y)["macro_f1"] == 1.0
    assert M.brier(Y, Y) == 0.0
    assert M.ece(Y, Y.astype(float)) == 0.0
    assert not M.is_probabilistic(Y)
    assert M.is_probabilistic(np.array([[0.2, 0.9]]))


def test_stats():
    r = ST.corrected_resampled_ttest(np.array([.8, .82, .81, .83, .8]), np.array([.7, .71, .72, .7, .69]), 800, 200)
    assert r["p"] < 0.05
    sc = np.random.default_rng(1).random((20, 4))
    sc[:, 0] += 1
    fr = ST.friedman_nemenyi(sc, list("abcd"))
    assert fr["avg_ranks"]["a"] == 1.0 and fr["nemenyi_cd"] > 0


# ----------------------------------------------------------------- servidores falsos
class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    hits_429 = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.startswith("/limited") and _Handler.hits_429 < 2:   # 429 nas 2 primeiras chamadas
            _Handler.hits_429 += 1
            self.send_response(429)
            self.send_header("retry-after", "0.1")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.headers.get("Authorization") not in (None, "Bearer test-key"):
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path.endswith("/api/chat"):            # Ollama
            text = body["messages"][-1]["content"].lower()
            labs = ["Orthopedic", "Surgery"] if "knee" in text else ["Neurology"]
            out = {"message": {"content": json.dumps({"labels": labs})},
                   "prompt_eval_count": 100, "eval_count": 10}
        elif self.path.endswith("/systemone"):          # Strands/Jev
            st = body["state"].lower()
            ans = {}
            for q, spec in body["questions"].items():
                if spec["type"] == "noul":
                    hit = ("orthopedic" in spec["instructions"].lower() and "knee" in st) or \
                          ("neurology" in spec["instructions"].lower() and "seizure" in st)
                    ans[q] = {"type": "noul", "noul": 0.9 if hit else 0.05}
                else:
                    labs = list(spec["criteria"])
                    p = {l: 1 / len(labs) for l in labs}
                    ans[q] = {"type": "choice", "choice": labs[0], "probabilities": p, "confidence": 0.5}
            out = {"model": "fake", "answers": ans, "usage": {"input_tokens": 50, "output_tokens": 1}}
        else:
            self.send_response(404)
            self.end_headers()
            return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="module")
def fake_server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def _toy():
    texts = ["Total knee arthroplasty performed." if i % 2 == 0 else "Patient with seizure, EEG done."
             for i in range(20)]
    names = ["Neurology", "Orthopedic", "Surgery"]
    Y = np.array([[0, 1, 1] if i % 2 == 0 else [1, 0, 0] for i in range(20)])
    ids = np.array([f"x{i}" for i in range(20)])
    fold = np.arange(20) % 5
    return texts, Y, fold, ids, names


def test_decision_model_client(fake_server, tmp_path, monkeypatch):
    import mtml.decision_models as DM

    monkeypatch.setattr(DM, "RESULTS", tmp_path)
    texts, Y, fold, ids, names = _toy()
    cfg = DM.DecisionModelConfig(model="fake", base_url=fake_server)
    fp, fc = DM.run_decision_model(cfg, texts, Y, fold, ids, names, "T", log=lambda *a: None)
    P, _ = DC.apply_strategy(fp, Y, "t0.5+min1")
    assert (P[:, :2] == Y[:, :2]).all()      # Surgery não é detectado pelo servidor falso
    assert fc is not None and np.allclose(fc.scores.sum(1), 1)


def test_jev_preset_auth_and_rate_limit(fake_server, tmp_path, monkeypatch):
    """Preset do Jev: chave no cabeçalho, versão fixada, 429 respeitado, custo calculado."""
    import mtml.decision_models as DM

    monkeypatch.setattr(DM, "RESULTS", tmp_path)
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    texts, Y, fold, ids, names = _toy()
    kw = dict(DM.PRESETS["jev"], base_url=fake_server + "/limited", workers=2)
    cfg = DM.DecisionModelConfig(**kw)
    assert cfg.model == "jev-1.14.0" and cfg.run_name == "dm_jev_membership"
    fp, _ = DM.run_decision_model(cfg, texts, Y, fold, ids, names, "T", log=lambda *a: None)
    assert fp.meta["missing"] == 0 and _Handler.hits_429 == 2
    assert fp.meta["cost_usd"] >= 0 and fp.meta["input_tokens_total"] == 50 * len(texts)


def test_missing_key_is_reported(tmp_path, monkeypatch):
    import mtml.decision_models as DM

    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    cfg = DM.DecisionModelConfig(**DM.PRESETS["jev"])
    with pytest.raises(RuntimeError, match="TYPESAFE_API_KEY"):
        DM.call_decision_model("x", {}, cfg)
