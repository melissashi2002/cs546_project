"""Stateless local Qwen inference through vLLM's OpenAI-compatible chat endpoint."""

from copy import copy
from ipaddress import ip_address
import math
import os
import re
from threading import Lock
from urllib.parse import urlsplit


DEFAULT_MODEL = "Qwen/Qwen3-8B"
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MAX_TOKENS = 2048


def local_base_url(value):
    """Require a loopback endpoint. A remote GPU can be reached through an SSH tunnel."""
    if not isinstance(value, str) or value != value.strip() or any(ord(c) < 32 for c in value):
        raise ValueError("Expected a loopback vLLM base URL ending in /v1")
    parts = urlsplit(value)
    host = parts.hostname
    ok = host == "localhost"
    if host and not ok:
        try:
            ok = ip_address(host).is_loopback
        except ValueError:
            pass
    if (not ok or parts.scheme not in ("http", "https") or parts.username is not None
            or parts.password is not None or parts.query or parts.fragment
            or parts.path not in ("/v1", "/v1/") or "%" in parts.netloc or "\\" in parts.netloc):
        raise ValueError("Use a loopback vLLM base URL ending in /v1. For another host use an SSH tunnel.")
    # Parse and normalize the port and the host using the same representation we validated.
    authority = f"[{host}]" if ":" in host else host
    if parts.port is not None:
        if parts.port < 1:
            raise ValueError("vLLM needs a valid TCP port")
        authority += f":{parts.port}"
    return f"{parts.scheme}://{authority}/v1"


class QwenError(RuntimeError):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def qwen_settings(model=DEFAULT_MODEL, *, base_url=DEFAULT_BASE_URL, max_tokens=DEFAULT_MAX_TOKENS):
    """Pure configuration for plan preparation, provenance and the inference request."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Expected a served vLLM model name")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    return {"backend": "vllm", "model": model, "base_url": local_base_url(base_url),
            "max_tokens": max_tokens, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
            "min_p": 0.0, "chat_template_kwargs": {"enable_thinking": False}}


class QwenClient:
    """Share connections and usage counters across workers, never conversation history."""

    def __init__(self, model=DEFAULT_MODEL, *, base_url=DEFAULT_BASE_URL, max_tokens=DEFAULT_MAX_TOKENS,
                 timeout=300.0):
        settings = qwen_settings(model, base_url=base_url, max_tokens=max_tokens)
        if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds")
        self.base_url = settings["base_url"]
        self.model = model
        self.max_tokens = max_tokens
        self._parent = None
        self._lock = Lock()
        self._usage = dict(calls=0, input_tokens=0, output_tokens=0)
        try:
            import httpx
        except ImportError:
            raise RuntimeError("Install httpx for the local vLLM client") from None
        key = os.environ.get("VLLM_API_KEY")
        self._http = httpx.Client(timeout=timeout, follow_redirects=False, trust_env=False,
                                  headers={"Authorization": "Bearer " + key} if key else {})

    @property
    def settings(self):
        return qwen_settings(self.model, base_url=self.base_url, max_tokens=self.max_tokens)

    @property
    def usage(self):
        with self._lock:
            return self._usage.copy()

    def fork(self):
        child = copy(self)
        child._parent = self
        child._usage = dict.fromkeys(self._usage, 0)
        return child

    def close(self):
        if self._parent is None:
            self._http.close()

    def _request(self, method, path, payload=None):
        import httpx
        try:
            r = self._http.request(method, self.base_url + path, json=payload)
        except httpx.TimeoutException:
            raise QwenError("The local vLLM request timed out") from None
        except httpx.TransportError:
            raise QwenError("Could not reach the local vLLM server. Check its terminal and base URL.") from None
        if not r.is_success:
            # Server error bodies can contain a rendered task input or rejected generated text.
            if r.status_code == 400:
                try:
                    body = r.json()
                except ValueError:
                    body = None
                if isinstance(body, dict):
                    err = body.get("error", body)
                    msg = err.get("message") if isinstance(err, dict) else None
                    if isinstance(msg, str) and re.search(
                            r"maximum context length|context length exceeded|max_model_len|"
                            r"max(?:_completion)?_tokens.{0,50}too large", msg, flags=re.I):
                        raise QwenError("Local vLLM rejected the request's context or output token limit. "
                                        "Check the served max_model_len and the requested max_tokens.", 400)
            raise QwenError(f"Local vLLM {method} {path} returned HTTP {r.status_code}. "
                            "See the vLLM server terminal for details.", r.status_code)
        try:
            data = r.json()
        except ValueError:
            raise QwenError("Local vLLM returned a non-JSON HTTP response") from None
        if not isinstance(data, dict):
            raise QwenError("Local vLLM returned an invalid API response object")
        return data

    def check_model(self):
        """Check the exact served model name without sending inference requests."""
        rows = self._request("GET", "/models").get("data")
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and row.get("id") == self.model:
                    result = {"id": self.model}
                    n = row.get("max_model_len")
                    if type(n) is int and n > 0:
                        if self.max_tokens >= n:
                            raise QwenError("max_tokens leaves no room for a prompt in the served max_model_len")
                        result["max_model_len"] = n
                    return result
        raise QwenError(f"The local vLLM server did not advertise {self.model!r} in /v1/models")

    def complete(self, system, user):
        payload = self.settings
        del payload["base_url"], payload["backend"]
        payload["messages"] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        obj = self._request("POST", "/chat/completions", payload)
        usage = obj.get("usage")
        valid = isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0
                                                for k in ("prompt_tokens", "completion_tokens"))
        with self._lock:
            node = self
            while node is not None:
                node._usage["calls"] += 1
                if valid:
                    node._usage["input_tokens"] += usage["prompt_tokens"]
                    node._usage["output_tokens"] += usage["completion_tokens"]
                node = node._parent
        if not valid:
            raise QwenError("Local vLLM omitted valid token usage")
        choices = obj.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        if choice.get("finish_reason") == "length":
            raise QwenError("Local vLLM stopped at the output token limit")
        if choice.get("finish_reason") != "stop":
            raise QwenError("Local vLLM did not complete the response")
        msg = choice.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise QwenError("Local vLLM returned no final answer")
        if re.search(r"</?think\s*>", content, flags=re.I):
            raise QwenError("Local vLLM included a thinking block in the final answer. Check the chat template.")
        return content.strip()
