"""OpenAI-compatible chat client with an on-disk cache, for LLM segmentation and role labelling (G4–G6).

Configure with env vars:
  NODEREP_BASE_URL  e.g. http://localhost:8000/v1 for `vllm serve Qwen/Qwen3-8B`
  NODEREP_MODEL     e.g. Qwen/Qwen3-8B
  OPENAI_API_KEY    any string for a local vLLM server
"""
import hashlib
import json
import os

from .data import RESULTS


class LLM:
    def __init__(self, model=None, base_url=None, cache=RESULTS / "cache/llm.jsonl"):
        from openai import OpenAI
        self.model = model or os.environ["NODEREP_MODEL"]
        self.client = OpenAI(base_url=base_url or os.environ.get("NODEREP_BASE_URL"))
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
