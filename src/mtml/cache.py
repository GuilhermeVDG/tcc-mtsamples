"""Cache em JSONL das respostas de APIs/servidores (LLMs e modelos de decisão).

Cada chamada é gravada assim que termina, então uma sessão do Colab que cai ou
um limite de taxa da API não faz perder trabalho: basta rodar de novo.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path


class JsonlCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.data: dict[str, dict] = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        self.data[r["key"]] = r
    def __contains__(self, key: str) -> bool:
        return key in self.data

    def get(self, key: str) -> dict | None:
        return self.data.get(key)

    def put(self, key: str, record: dict) -> None:
        record = {"key": key, **record}
        with self._lock:
            self.data[key] = record
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
