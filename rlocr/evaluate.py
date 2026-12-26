"""Run a policy on pages and score it (CER, WER, ROA, LBA).

    python -m rlocr.evaluate --runs runs/full_s0 runs/full_s1 ... --out results/synthetic.json
"""
import argparse, json, os
from collections import Counter
import numpy as np
import torch

from .core import (CFG, ACTIONS, LayoutEnv, gen_doc, evaluate_nodes, oracle_action, raw_layout,
                   heuristic_layout, set_lexicon)
from .model import ActorCritic


@torch.no_grad()
def run_policy(doc, model=None, mode="greedy", seed=0, return_actions=False, graph=True):
    env = LayoutEnv(nmax=max(CFG["nmax"], len(doc.ocr_words) + 16), seed=seed, graph=graph)
    obs = env.reset(doc); rng = np.random.default_rng(seed)
    counts = Counter(); done = False
    while not done:
        if mode == "random":
            a = int(rng.choice(np.flatnonzero(obs["amask"])))
        elif mode == "oracle":
            a = oracle_action(env)
        else:
            f, ad, nm, am = (torch.from_numpy(obs[k][None]) for k in ("feats", "adj", "nmask", "amask"))
            logits, _ = model(f, ad, nm, am)
            a = int(logits.argmax(-1)) if mode == "greedy" else int(torch.distributions.Categorical(logits=logits).sample())
        counts[ACTIONS[a % 4]] += 1
        obs, _, done, _ = env.step(a)
    return (env.nodes, counts) if return_actions else env.nodes


def test_docs(n=200, seed=12345):
    rng = np.random.default_rng(seed)                    # same held-out pages as the notebook
    return [gen_doc(rng) for _ in range(n)]


def score(docs, layout_fn, lex=False):
    rows = []
    for d in docs:
        m = evaluate_nodes(layout_fn(d), d, lex=lex); m["layout"] = d.layout; rows.append(m)
    return rows


def mean(rows, keys=("CER", "WER", "ROA", "LBA")):
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def load(path):
    m = ActorCritic(); m.load_state_dict(torch.load(path, weights_only=False)); m.eval(); return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--baselines", action="store_true")
    a = p.parse_args()
    docs = test_docs(a.n)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    if a.baselines and "baselines" not in res:
        b = {}
        b["raw"] = score(docs, raw_layout)
        b["heuristic"] = score(docs, heuristic_layout)
        b["random"] = score(docs, lambda d: run_policy(d, mode="random", seed=1))
        b["oracle"] = score(docs, lambda d: run_policy(d, mode="oracle"))
        res["baselines"] = b
        json.dump(res, open(a.out, "w"))
        print({k: {m: round(x, 3) for m, x in mean(v).items()} for k, v in b.items()}, flush=True)
    for run in a.runs:
        name = os.path.basename(run.rstrip("/"))
        if name in res: continue
        args = json.load(open(os.path.join(run, "args.json")))
        graph = not args.get("no_graph", False)
        r = {}
        if os.path.exists(os.path.join(run, "imitation.pt")):
            m = load(os.path.join(run, "imitation.pt")); r["imitation"] = score(docs, lambda d: run_policy(d, m, graph=graph))
        m = load(os.path.join(run, "final.pt")); r["final"] = score(docs, lambda d: run_policy(d, m, graph=graph))
        res[name] = r
        json.dump(res, open(a.out, "w"))
        print(name, {k: {mm: round(x, 3) for mm, x in mean(v).items()} for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
