"""OpenAI-compatible chat client (vLLM, OpenAI, ...) with an on-disk cache.

Configure with env vars:
  CONPATH_BASE_URL  e.g. http://localhost:8000/v1 for `vllm serve Qwen/Qwen3-8B`
  CONPATH_MODEL     e.g. Qwen/Qwen3-8B
  OPENAI_API_KEY    any string for a local vLLM server
"""
import hashlib
import json
import os

from .data import ROOT


class LLM:
    def __init__(self, model=None, base_url=None, cache=ROOT / "results/cache/llm.jsonl"):
        from openai import OpenAI
        self.model = model or os.environ["CONPATH_MODEL"]
        self.client = OpenAI(base_url=base_url or os.environ.get("CONPATH_BASE_URL"))
        self.cache_path = cache
        self.cache = {}
        if cache.exists():
            for line in open(cache):
                rec = json.loads(line)
                self.cache[rec["key"]] = rec["out"]
        self.prompt_tokens = self.completion_tokens = 0

    def complete(self, prompt, max_tokens=256):
        key = hashlib.sha256(f"{self.model}\n{prompt}".encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        resp = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}],
            temperature=0, max_tokens=max_tokens)
        out = resp.choices[0].message.content or ""
        self.prompt_tokens += resp.usage.prompt_tokens
        self.completion_tokens += resp.usage.completion_tokens
        self.cache[key] = out
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "a") as f:
            f.write(json.dumps({"key": key, "out": out}) + "\n")
        return out


QA_PROMPT = """Answer the question using only the passages. Reply with the answer only, \
a short phrase with no explanation.

{passages}

Question: {question}
Answer:"""


def answer(llm, ep, chosen):
    passages = "\n\n".join(f"[{ep.units[i].title}] {ep.units[i].text}" for i in sorted(chosen))
    return llm.complete(QA_PROMPT.format(passages=passages, question=ep.query), max_tokens=32).strip()
