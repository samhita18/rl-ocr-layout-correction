"""Evaluate every finished run on (1) the 200 held-out synthetic pages and (2) the 50 real FUNSD test forms.
Results are cached in results/*.json, so this can be re-run as more runs finish.

    python scripts/evaluate_all.py
"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))

from rlocr.core import raw_layout, heuristic_layout, set_lexicon
from rlocr.evaluate import run_policy, test_docs, score, load
from rlocr import funsd

os.makedirs("results", exist_ok=True)
SYN, REAL = "results/synthetic.json", "results/funsd.json"
syn = json.load(open(SYN)) if os.path.exists(SYN) else {}
real = json.load(open(REAL)) if os.path.exists(REAL) else {}
docs = test_docs(200)
fdocs = funsd.load_docs("test")
keep = ("CER", "WER", "ROA", "LBA")
slim = lambda rows: [{k: r[k] for k in keep} for r in rows]
block = lambda fn: [funsd.block_scores(fn(d), d) for d in fdocs]

# ---------------------------------------------------------------- baselines
if "baselines" not in syn:
    set_lexicon("english")
    syn["baselines"] = {
        "raw": slim(score(docs, raw_layout)),
        "raw+lex": slim(score(docs, raw_layout, lex=True)),
        "heuristic": slim(score(docs, heuristic_layout)),
        "heuristic+lex": slim(score(docs, heuristic_layout, lex=True)),
        "random": slim(score(docs, lambda d: run_policy(d, mode="random", seed=1))),
        "oracle": slim(score(docs, lambda d: run_policy(d, mode="oracle"))),
    }
    json.dump(syn, open(SYN, "w")); print("synthetic baselines done", flush=True)
if "baselines" not in real:
    real["baselines"] = {"raw": block(raw_layout), "heuristic": block(heuristic_layout),
                         "oracle": block(lambda d: run_policy(d, mode="oracle"))}
    json.dump(real, open(REAL, "w")); print("FUNSD baselines done", flush=True)

# ---------------------------------------------------------------- trained runs
for run in sorted(glob.glob("runs/*/final.pt")):
    d = os.path.dirname(run); name = os.path.basename(d)
    args = json.load(open(os.path.join(d, "args.json")))
    graph = not args.get("no_graph", False)
    models = {"final": load(run)}
    if os.path.exists(os.path.join(d, "imitation.pt")):
        models["imitation"] = load(os.path.join(d, "imitation.pt"))
    if not args.get("funsd") and name not in syn:
        r = {k: slim(score(docs, lambda x, m=m: run_policy(x, m, graph=graph))) for k, m in models.items()}
        if name.startswith("full_"):
            set_lexicon("english")
            r["final+lex"] = slim(score(docs, lambda x: run_policy(x, models["final"]), lex=True))
        syn[name] = r; json.dump(syn, open(SYN, "w")); print("synthetic:", name, flush=True)
    # real forms: synthetic-only agents (zero-shot) and FUNSD-trained agents
    if (name.startswith("full_") or args.get("funsd")) and name not in real:
        real[name] = {k: block(lambda x, m=m: run_policy(x, m, graph=graph)) for k, m in models.items()}
        json.dump(real, open(REAL, "w")); print("FUNSD:", name, flush=True)
