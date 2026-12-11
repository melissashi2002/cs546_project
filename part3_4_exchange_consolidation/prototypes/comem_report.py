"""Render the two local CoMemBench score files without publishing any benchmark answers."""

import fcntl
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from prototypes.comem_inputs import FAMILY, OUTPUT, read


def yn(v):
    return "yes" if v is True else "no" if v is False else "—"


def mentioned(directory, row):
    """Descriptive only. Never convert a partition mention into a node citation for scoring."""
    path = directory/"conditions"/f"{row['budget']}-{row['arm']}.json"
    if not path.exists():
        return None
    v = read(path).get("resolution")
    if not v:
        return None
    visible = set(row.get("visible_nodes",[]))
    parts = set(row.get("represented_partitions",[]))
    for label in (*v["cited_nodes"],*v["rejected_alternatives"]):
        m = re.fullmatch(r"P0([1-4])",label)
        if m and f"W{m[1]}.result" in visible:
            parts.add(int(m[1]))
    return len(parts)


def render(root=OUTPUT):
    lines = ["# CoMemBench clean workflow pilot", "",
             f"Family `{FAMILY}`. One question, four partitions and one focal return from P01.",
             "The resolver’s candidate is scored before the provenance check. Local completion requires "
             "a correct final answer and a valid evidence bundle. The official evaluator was unavailable.", ""]
    for name in ("qwen","gpt"):
        directory = root/name
        lines += [f"## {'Qwen3-8B' if name=='qwen' else 'GPT-5.4 mini'}",""]
        path = directory/"scores.json"
        if not path.exists():
            lines += ["No scored run yet.",""]
            continue
        d = read(path)
        verified = [s for s in d["source_doc_hits"] if s["status"]=="verified"]
        used = d["usage"]
        lines += [f"Model `{d['model']}`. The source produced {len(verified)}/4 verified quotations. "
                  f"{sum(bool(s['upstream_labeled_doc']) for s in verified)}/4 selected documents are in the upstream evidence or gold set.",
                  f"The runner recorded {used['calls']} unique model calls, {used['input_tokens']:,} input tokens "
                  f"and {used['output_tokens']:,} output tokens. Runner time was {d['elapsed_seconds']:.1f} seconds, excluding server startup.","",
                  "| Memory | Budget | Used¹ | Candidate exact | Final exact | Local success | Strict partitions² | Acknowledged³ | P01 findings cited / delivered |",
                  "| --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |"]
        for r in d["rows"]:
            ack = mentioned(directory,r)
            strict = len(r["represented_partitions"]) if "represented_partitions" in r else None
            fields = [f"`{r['arm']}`",str(r["budget"]),str(r.get("memory_cost","—")),yn(r["candidate_em"]),
                      yn(r["answer_em"]),yn(r["local_task_success"]),
                      "—" if strict is None else f"{strict}/4","—" if ack is None else f"{ack}/4",
                      f"{len(r.get('focal_finding_citations',[]))}/{r['focal_findings_delivered']}"
                      if "focal_findings_delivered" in r else "—"]
            lines.append("| "+" | ".join(fields)+" |")
        n = len({r["memory_sha256"] for r in d["rows"] if "memory_sha256" in r})
        lines += ["",f"The {len(d['rows'])} registered rows contained {n} distinct resolver memory inputs. "
                  "Repeated inputs reuse their original response.",""]
    lines += ["¹ Memory costs use the existing four-byte token estimate. API token counts above are metered.",
              "","² A strict partition requires an authorized final receipt in view and a valid citation to a visible record from that partition.",
              "","³ This post-run diagnostic also counts an exact partition label in either cited records or rejected alternatives when its unique receipt was visible. "
              "It does not change eligibility, scores, or attribution to a particular memory node.",
              "","Data come from [CoMemBench](https://huggingface.co/datasets/anonymous-submission-333/anonymous-submission) and "
              "[BrowseComp-Plus](https://huggingface.co/datasets/Tevatron/browsecomp-plus)."]
    return "\n".join(lines)+"\n"


def save(root=OUTPUT, *, renderer=render):
    root.mkdir(parents=True, exist_ok=True)
    # Either model may finish first. Publish a coherent snapshot after each offline grading.
    with (root/".report.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with NamedTemporaryFile("w",dir=root,encoding="utf-8",delete=False) as f:
            p = Path(f.name)
            try:
                f.write(renderer(root))
                f.close()
                p.replace(root/"comparison.md")
            finally:
                p.unlink(missing_ok=True)
    return root/"comparison.md"


if __name__=="__main__":
    print(save())
