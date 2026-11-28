"""OpenAI-compatible chat client with an on-disk cache (segmentation, role labelling,
edge inference, QA, judging).

Configure with env vars:
  NODEREP_BASE_URL  e.g. http://localhost:8000/v1 (vLLM), http://localhost:8080/v1 (mlx_lm.server),
                    or unset for api.openai.com
  NODEREP_MODEL     e.g. Qwen/Qwen2.5-7B-Instruct, gpt-4o-mini
  OPENAI_API_KEY    any string for a local server

Token usage is stored with every cached response, so extraction cost can be
reported exactly even when results are served from cache.
"""
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from .data import RESULTS


class LLM:
    def __init__(self, model=None, base_url=None, cache=RESULTS / "cache/llm.jsonl", workers=None):
        from openai import OpenAI
        self.model = model or os.environ["NODEREP_MODEL"]
        self.client = OpenAI(base_url=base_url or os.environ.get("NODEREP_BASE_URL"),
                             api_key=os.environ.get("OPENAI_API_KEY", "local"))
        self.workers = workers or int(os.environ.get("NODEREP_WORKERS", "8"))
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
        if not count:
            return rec["out"]
        with self.lock:
            s = self.usage.setdefault(tag, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
            s["calls"] += 1
            s["prompt_tokens"] += rec.get("pt", 0)
            s["completion_tokens"] += rec.get("ct", 0)
        return rec["out"]

    def prefetch(self, jobs):
        """jobs: list of (prompt, max_tokens). Fills the cache in parallel; usage is
        counted when the caller later calls complete() on the same prompts."""
        todo = [(p, mt) for p, mt in dict.fromkeys(jobs) if self._key(p, mt) not in self.cache]
        if not todo:
            return
        with ThreadPoolExecutor(self.workers) as ex:
            list(ex.map(lambda j: self._fetch(*j), todo))

    def _fetch(self, prompt, max_tokens):
        self.complete(prompt, max_tokens, count=False)

    def reset_usage(self):
        self.usage = {}
