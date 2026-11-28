"""E0: is there a dependency gap that flat retrieval misses?

For every piece of evidence the task actually depends on (gold), measure how
highly flat retrieval (BM25 / dense) ranks it given the current query, grouped
by how far along the dependency chain it sits. No LLM calls.

  MuSiQue: memory = the 20 paragraphs, gold = per-hop supporting paragraph,
           depth = position of the hop in the decomposition DAG (#k references).
  MemoryArena bundled_shopping: memory = previous purchase steps, gold = steps
           whose purchased item is referenced by the current compatibility notes.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import tiktoken
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

PKG = Path(__file__).resolve().parent.parent          # ancestor_retrieval/
REPO = PKG.parent                                      # data/ is shared with part 1
SHOPPING = REPO / "archive/data/memoryarena/bundled_shopping.jsonl"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
ENC = tiktoken.get_encoding("cl100k_base")


def tok(text):
    return re.findall(r"\w+", text.lower())


def ntok(text):
    return len(ENC.encode(text))


def bm25_ranks(query, docs):
    scores = BM25Okapi([tok(d) for d in docs]).get_scores(tok(query))
    return rank_of_each(scores)


def dense_ranks(q_emb, d_emb):
    return rank_of_each(d_emb @ q_emb)


def rank_of_each(scores):
    """1-based rank of every doc under descending score."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def summarize(records, keys, ks):
    """records: dicts with group keys and 'rank_<method>' fields -> Recall@k tables."""
    out = {}
    methods = sorted(k[5:] for k in records[0] if k.startswith("rank_"))
    for key in keys:
        groups = defaultdict(list)
        for r in records:
            groups[r[key]].append(r)
        out[key] = {
            str(g): {
                "n": len(rs),
                **{
                    m: {f"R@{k}": round(float(np.mean([r[f"rank_{m}"] <= k for r in rs])), 3) for k in ks}
                    for m in methods
                },
            }
            for g, rs in sorted(groups.items())
        }
    return out


# ---------------------------------------------------------------- MuSiQue

def hop_depths(decomp):
    """Depth of each hop in the decomposition DAG: 0 if it references no earlier hop."""
    depths = []
    for step in decomp:
        refs = [int(x) - 1 for x in re.findall(r"#(\d+)", step["question"])]
        depths.append(1 + max(depths[r] for r in refs) if refs else 0)
    return depths


def resolve(sub_q, decomp):
    """Turn 'Green >> performer' / '#1 >> spouse' into text with #k filled by gold answers."""
    sub_q = re.sub(r"#(\d+)", lambda m: decomp[int(m.group(1)) - 1]["answer"], sub_q)
    return sub_q.replace(">>", " ")


def run_musique(model, limit):
    rows = [json.loads(l) for l in open(REPO / "data/musique/validation.jsonl")][:limit]
    para_texts = [[f"{p['title']}. {p['paragraph_text']}" for p in r["paragraphs"]] for r in rows]

    queries = []  # (row, hop, kind, text)
    for i, r in enumerate(rows):
        decomp = r["question_decomposition"]
        for h, step in enumerate(decomp):
            refs = [int(x) - 1 for x in re.findall(r"#(\d+)", step["question"])]
            ancestors = " ".join(decomp[j]["answer"] for j in refs)
            queries += [
                (i, h, "flat", r["question"]),
                (i, h, "path", f"{r['question']} {ancestors}".strip()),
                (i, h, "subq", resolve(step["question"], decomp)),
            ]

    flat_docs = [d for ds in para_texts for d in ds]
    d_emb = model.encode(flat_docs, batch_size=128, normalize_embeddings=True, show_progress_bar=True)
    offsets = np.cumsum([0] + [len(ds) for ds in para_texts])
    d_emb = [d_emb[a:b] for a, b in zip(offsets[:-1], offsets[1:])]  # paragraph counts vary
    q_emb = model.encode([QUERY_PREFIX + q[3] for q in queries], batch_size=128,
                         normalize_embeddings=True, show_progress_bar=True)

    by_hop = {}
    for (i, h, kind, text), qe in zip(queries, q_emb):
        r = rows[i]
        decomp = r["question_decomposition"]
        gold = decomp[h]["paragraph_support_idx"]
        if gold is None:
            continue
        rec = by_hop.setdefault((i, h), {
            "hop_type": r["id"].split("__")[0],
            "n_hops": len(decomp),
            "depth": hop_depths(decomp)[h],
        })
        rec[f"rank_bm25_{kind}"] = int(bm25_ranks(text, para_texts[i])[gold])
        rec[f"rank_dense_{kind}"] = int(dense_ranks(qe, d_emb[i])[gold])
    records = list(by_hop.values())

    # How many top-k flat-retrieved paragraphs are needed to cover the whole chain?
    chain = []
    for i, r in enumerate(rows):
        golds = [s["paragraph_support_idx"] for s in r["question_decomposition"]]
        if None in golds:
            continue
        qe = model.encode(QUERY_PREFIX + r["question"], normalize_embeddings=True)
        dr = dense_ranks(qe, d_emb[i])
        br = bm25_ranks(r["question"], para_texts[i])
        chain.append({
            "n_hops": len(golds),
            "k_dense": int(max(dr[g] for g in golds)),
            "k_bm25": int(max(br[g] for g in golds)),
        })
    para_tokens = float(np.mean([ntok(d) for d in flat_docs[:5000]]))
    chain_summary = {}
    for n in sorted({c["n_hops"] for c in chain}):
        cs = [c for c in chain if c["n_hops"] == n]
        chain_summary[str(n)] = {
            "n": len(cs),
            **{f"{m}_full_chain@{k}": round(float(np.mean([c[f'k_{m}'] <= k for c in cs])), 3)
               for m in ("bm25", "dense") for k in (n, 5, 10)},
            "dense_median_k": float(np.median([c["k_dense"] for c in cs])),
        }

    return {
        "n_questions": len(rows),
        "n_hop_records": len(records),
        "avg_paragraph_tokens": round(para_tokens, 1),
        "recall_by": summarize(records, ["depth", "n_hops"], ks=(1, 3, 5)),
        "full_chain_coverage": chain_summary,
    }


# ---------------------------------------------------------- bundled_shopping

def step_body(q):
    return q.split("-" * 64)[-1].strip()


def gold_option(body, attrs):
    opts = [l[2:] for l in body.splitlines() if l.startswith("- ")]
    words = " ".join(attrs).lower().split()
    return max(opts, key=lambda o: sum(w in o.lower() for w in words))


def run_shopping(model):
    rows = [json.loads(l) for l in open(SHOPPING)]
    records, history_tokens = [], []
    for r in rows:
        bodies = [step_body(q) for q in r["questions"]]
        bought = [gold_option(b, a["attributes"]) + " | " + ", ".join(a["attributes"])
                  for b, a in zip(bodies, r["answers"])]
        titles = [re.search(r"### (.+)", b).group(1) for b in bodies]
        memory = [f"Step {j + 1} ({titles[j]}): bought {bought[j]}" for j in range(len(bodies))]
        history_tokens.append(ntok("\n".join(r["questions"])))
        m_emb = model.encode(memory, normalize_embeddings=True)
        for t in range(1, len(bodies)):
            subjects = set(re.findall(r"([A-Z][\w ]*?) pairs well with", bodies[t]))
            gold = [j for j in range(t) if any(
                re.search(r"\b" + re.escape(s.lower()) + r"\b", bought[j].lower()) for s in subjects)]
            if not gold:
                continue
            q_emb = model.encode(QUERY_PREFIX + bodies[t], normalize_embeddings=True)
            br = bm25_ranks(bodies[t], memory[:t])
            dr = dense_ranks(q_emb, m_emb[:t])
            recency = np.arange(t, 0, -1)  # most recent step gets rank 1
            for g in gold:
                records.append({
                    "distance": min(t - g, 3),  # 3 means >=3
                    "rank_recency": int(recency[g]),
                    "rank_bm25": int(br[g]),
                    "rank_dense": int(dr[g]),
                })
    return {
        "n_tasks": len(rows),
        "n_dependency_records": len(records),
        "full_history_tokens": {"mean": round(float(np.mean(history_tokens))),
                                "max": int(np.max(history_tokens))},
        "recall_by": summarize(records, ["distance"], ks=(1, 2)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="MuSiQue questions to use")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    args = ap.parse_args()

    model = SentenceTransformer(args.model)
    results = {"embedder": args.model,
               "musique": run_musique(model, args.limit),
               "bundled_shopping": run_shopping(model) if SHOPPING.exists() else "skipped (data not found)"}
    out = PKG / "results/e0_diagnostics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
