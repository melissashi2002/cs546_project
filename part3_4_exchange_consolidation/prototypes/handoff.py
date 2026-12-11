"""Public-history serialization for memory reuse."""
import json
from prototypes.dag import Node


def request_text(turn):
    return "\n".join(t for t in (turn["context"], turn["question"]) if t)


def public_result(turn):
    """The completed turn's outward response; a separate tool log is worker-private."""
    return turn.get("published_result", turn.get("observation"))


def visible_node(turn):
    """Only the user request and published prior result enter the conversation."""
    text = request_text(turn)
    result = public_result(turn)
    if result:
        text += "\nWorker result: " + result
    return Node(id=f"T{turn['turn']}", text=text, kind="turn")


def decode_object(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        _, _, body = text.partition("\n")
        text = body[:-3].strip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def usage_since(client, before):
    return {k: v - before[k] for k, v in client.usage.items()} if client else {}
