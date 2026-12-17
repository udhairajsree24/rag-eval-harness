"""Optional LLM-as-judge scoring.

Enabled only when OPENAI_API_KEY is set in the environment. The default
harness path never calls this module, so evaluation runs fully offline.
Set OPENAI_BASE_URL to point at an Azure OpenAI / compatible endpoint and
OPENAI_MODEL to choose the judge model.
"""
from __future__ import annotations

import json
import os
import urllib.request

PROMPT = """You are grading a RAG answer. Score faithfulness (0-1: is every
claim supported by the contexts?) and answer relevance (0-1: does it answer
the question?). Reply with JSON only: {{"faithfulness": x, "relevance": y}}

Question: {question}
Contexts: {contexts}
Answer: {answer}"""


def judge_available() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def judge_record(question: str, contexts: list[str], answer: str) -> dict:
    if not judge_available():
        raise RuntimeError("OPENAI_API_KEY not set; LLM judge is opt-in")
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(
            question=question, contexts="\n---\n".join(contexts), answer=answer)}],
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        f"{base}/chat/completions", data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read())
    return json.loads(payload["choices"][0]["message"]["content"])
