"""Dataset loading and validation.

Each JSONL record:
{
  "id": "q1",
  "question": "...",
  "answer": "... [ctx-1]",
  "contexts": [{"id": "ctx-1", "text": "..."}, ...],
  "reference": "ground-truth answer text"
}
"""
from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass
class EvalRecord:
    id: str
    question: str
    answer: str
    contexts: list[dict]
    reference: str

    @property
    def context_texts(self) -> list[str]:
        return [c["text"] for c in self.contexts]

    @property
    def contexts_by_id(self) -> dict[str, str]:
        return {c["id"]: c["text"] for c in self.contexts}


def load_dataset(path: str) -> list[EvalRecord]:
    records = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            missing = {"id", "question", "answer", "contexts", "reference"} - raw.keys()
            if missing:
                raise ValueError(f"{path}:{lineno} missing fields {sorted(missing)}")
            for ctx in raw["contexts"]:
                if "id" not in ctx or "text" not in ctx:
                    raise ValueError(f"{path}:{lineno} context needs id and text")
            records.append(EvalRecord(**{k: raw[k] for k in
                ("id", "question", "answer", "contexts", "reference")}))
    if not records:
        raise ValueError(f"{path}: no records found")
    return records
