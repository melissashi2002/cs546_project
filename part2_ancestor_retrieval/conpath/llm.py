"""OpenAI-compatible chat client (vLLM, OpenAI, ...) with an on-disk cache, parallel prefetch and
per-tag token accounting, plus the QA prompt.

Configure with env vars (CONPATH_* first, else the NODEREP_* names used by part 1):
  CONPATH_BASE_URL / NODEREP_BASE_URL   e.g. http://localhost:8000/v1 (vLLM)
  CONPATH_MODEL / NODEREP_MODEL         e.g. Qwen/Qwen2.5-7B-Instruct-AWQ
  OPENAI_API_KEY                        any string for a local server
  CONPATH_WORKERS / NODEREP_WORKERS     parallel requests (default 8)
"""
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from .data import RESULTS


def _env(name, default=None):
    return os.environ.get(f"CONPATH_{name}") or os.environ.get(f"NODEREP_{name}") or default


class LLM:
    def __init__(self, model=None, base_url=None, cache=RESULTS / "cache/llm.jsonl", workers=None):
        from openai import OpenAI
        self.model = model or _env("MODEL")
        if not self.model:
            raise RuntimeError("set CONPATH_MODEL (or NODEREP_MODEL)")
        self.client = OpenAI(base_url=base_url or _env("BASE_URL"), api_key=os.environ.get("OPENAI_API_KEY", "local"))
        self.workers = workers or int(_env("WORKERS", "8"))
        self.cache_path = cache
        self.cache = {}
        if cache.exists():
            for line in open(cache):
                rec = json.loads(line)
                self.cache[rec["key"]] = rec
        self.lock = threading.Lock()
        self.usage = {}  # tag -> {"calls", "prompt_tokens", "completion_tokens"}

    def _key(self, prompt, max_tokens):
        return hashlib.sha256(f"{self.model}\n{max_tokens}\n{prompt}".encode()).hexdigest()

    def complete(self, prompt, max_tokens=256, tag="other", count=True):
        key = self._key(prompt, max_tokens)
        rec = self.cache.get(key)
        if rec is None:
            resp = self.client.chat.completions.create(
                model=self.model, messages=[{"role": "user", "content": prompt}],
                temperature=0, max_tokens=max_tokens)
            u = resp.usage
            rec = {"key": key, "out": resp.choices[0].message.content or "",
                   "pt": u.prompt_tokens if u else 0, "ct": u.completion_tokens if u else 0}
            with self.lock:
                self.cache[key] = rec
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.cache_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if count:
            with self.lock:
                s = self.usage.setdefault(tag, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
                s["calls"] += 1
                s["prompt_tokens"] += rec.get("pt", 0)
                s["completion_tokens"] += rec.get("ct", 0)
        return rec["out"]

    def prefetch(self, jobs):
        """jobs: list of (prompt, max_tokens). Fills the cache in parallel; usage is counted
        when the caller later calls complete() on the same prompts."""
        todo = [(p, mt) for p, mt in dict.fromkeys(jobs) if self._key(p, mt) not in self.cache]
        if todo:
            with ThreadPoolExecutor(self.workers) as ex:
                list(ex.map(lambda j: self.complete(*j, count=False), todo))


QA_PROMPT = """Answer the question using only the passages. Reply with the answer only, \
a short phrase with no explanation.

{passages}

Question: {question}
Answer:"""
QA_MAX_TOKENS = 32


def answer_job(ep, chosen):
    passages = "\n\n".join(f"[{ep.units[i].title}] {ep.units[i].text}" for i in sorted(chosen))
    return QA_PROMPT.format(passages=passages, question=ep.query), QA_MAX_TOKENS
