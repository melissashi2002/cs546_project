"""Atomically cache paired reuse results for one exclusively owned study directory."""

import hashlib
import json
from pathlib import Path

from prototypes.files import write_json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def protocol_id():
    # Bind prompts, graph construction, rendering, grading, and client behavior.
    here = Path(__file__).parent
    files = ("reuse.py", "reuse_scores.py", "worker_artifacts.py", "dag.py", "subgraph.py",
             "handoff.py", "gpt.py", "reuse_checkpoints.py")
    return digest({name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in files})


class Checkpoints:
    """Only one study process may use this directory. Each key has one writer thread."""

    def __init__(self, directory, identity, keys):
        self.directory = Path(directory)
        self.identity_hash = digest(identity)
        self.directory.mkdir(parents=True, exist_ok=True)
        manifest = self.directory / "manifest.json"
        common = {"schema": 1, "identity_sha256": self.identity_hash, "identity": identity}
        if manifest.is_file():
            if json.loads(manifest.read_text()) != common:
                raise ValueError("Incompatible reuse checkpoint manifest. Use its original "
                                 "study inputs and model, or choose a new directory.")
        elif any(self.directory.iterdir()):
            raise ValueError("Nonempty reuse checkpoint directory lacks a manifest")
        else:
            write_json(manifest, common, indent=2)

        self.previous = {}
        expected = {(key[0], digest(key)): key for key in keys}
        for kind in ("sources", "rows"):
            for path in (self.directory / kind).glob("*.json"):
                key = expected.get((kind, path.stem))
                if key is None:
                    raise ValueError(f"Unexpected reuse checkpoint {path}")
                try:
                    env = json.loads(path.read_text())
                    checksum = env.pop("sha256")
                    if (digest(env) != checksum or self.identity_hash != env["identity_sha256"]
                            or list(key) != env["key"] or not isinstance(env["payload"], dict)):
                        raise ValueError
                    self.previous[key] = (env["input_sha256"], env["payload"])
                except (AttributeError, KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid reuse checkpoint {path}") from exc
        for key in self.previous:
            if key[0] == "rows" and ("sources", key[1], key[2]) not in self.previous:
                raise ValueError(f"Missing frozen source for saved row {key}")

    def get(self, key, inputs):
        if key not in self.previous:
            return None
        signature, payload = self.previous[key]
        if signature != digest(inputs):
            raise ValueError(f"Reuse checkpoint inputs differ for {key}")
        return payload

    def save(self, key, inputs, payload):
        envelope = {"identity_sha256": self.identity_hash, "key": list(key),
                    "input_sha256": digest(inputs), "payload": payload}
        envelope["sha256"] = digest(envelope)
        write_json(self.directory / key[0] / (digest(key) + ".json"), envelope)

    def restored(self, kind):
        return sum(key[0] == kind for key in self.previous)
