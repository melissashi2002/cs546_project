"""Stateless GPT calls. Experiments explicitly supply every visible memory record."""

import os
from copy import copy
from threading import Lock


class GPTClient:
    def __init__(self, model: str):
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("Set OPENAI_API_KEY to run the GPT conditions.")
        try:
            from openai import OpenAI
        except ImportError as error:
            raise RuntimeError("Install the openai package to run the GPT conditions.") from error
        self._api = OpenAI(timeout=90.0, max_retries=2)
        self.model = model
        self._usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        self._usage_lock = Lock()
        self._parent = None

    @property
    def usage(self):
        with self._usage_lock:
            return self._usage.copy()

    def fork(self):
        """Share the HTTP connection pool and keep a separate usage total for this job."""
        child = copy(self)
        child._parent = self
        child._usage = dict.fromkeys(self._usage, 0)
        return child

    def _record_usage(self, usage):
        with self._usage_lock:
            scope = self
            while scope is not None:
                scope._usage["calls"] += 1
                if usage is not None:
                    scope._usage["input_tokens"] += usage.prompt_tokens
                    scope._usage["output_tokens"] += usage.completion_tokens
                scope = scope._parent

    def complete(self, system: str, user: str) -> str:
        response = self._api.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        self._record_usage(response.usage)
        if response.usage is None:
            raise RuntimeError("GPT response omitted usage. Token accounting is incomplete.")
        choice = response.choices[0]
        if choice.finish_reason != "stop" or not choice.message.content:
            raise RuntimeError(f"Incomplete GPT response (finish reason {choice.finish_reason!r}).")
        return choice.message.content.strip()
