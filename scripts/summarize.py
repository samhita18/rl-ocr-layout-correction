"""Turn results/*.json into the tables in the README (mean +- std over seeds, paired comparisons).

    python scripts/summarize.py > results/summary.md
"""
import json, re
from collections import defaultdict
import numpy as np

syn = json.load(open("results/synthetic.json"))
real = json.load(open("results/funsd.json"))
rng = np.random.default_rng(0)


def page_means(rows, k):
    return float(np.mean([r[k] for r in rows]))


def by_config(res, part, k):
    """config -> list over seeds of the page-mean metric"""
    out = defaultdict(list)
    for name, r in res.items():
        m = re.match(r"(.+)_s(\d+)$", name)
        if m and part in r:
            out[m.group(1)].append(page_means(r[part], k))
    return out


def fmt(v):
    v = np.asarray(v, float)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def paired(res, a, b, k, pa="final", pb="final"):
    """per-seed difference (a - b) of page-mean metric, with a 95% bootstrap CI over test pages pooled by seed"""
    seeds = sorted(int(n.split("_s")[1]) for n in res if n.startswith(a + "_s") and f"{b}_s{n.split('_s')[1]}" in res)
    diffs, pages = [], []
    for s in seeds:
        A = np.array([r[k] for r in res[f"{a}_s{s}"][pa]]); B = np.array([r[k] for r in res[f"{b}_s{s}"][pb]])
        diffs.append(A.mean() - B.mean()); pages.append(A - B)
    P = np.array(pages)                                           # seeds x pages
    boots = [P[:, rng.integers(0, P.shape[1], P.shape[1])].mean() for _ in range(5000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return seeds, np.array(diffs), lo, hi


print("## Synthetic pages (200 held-out pages, 5 seeds)\n")
print("| Method | LBA ↑ | ROA ↑ | CER ↓ | WER ↓ |\n|---|---|---|---|---|")
b = syn["baselines"]
for name, key in [("Raw OCR", "raw"), ("Hand-tuned rules", "heuristic"), ("Random agent", "random")]:
    print(f"| {name} | " + " | ".join(f"{page_means(b[key], k):.3f}" for k in ("LBA", "ROA", "CER", "WER")) + " |")
rows = [("Imitation only (GAT)", "full", "imitation"), ("Imitation → PPO (GAT) — main", "full", "final"),
        ("  ablation: PPO without reward shaping", "noshape", "final"),
        ("  ablation: no graph message passing", "nograph", "final"),
        ("  ablation: PPO from scratch (no imitation)", "scratch", "final")]
for label, cfg, part in rows:
    cells = [fmt(by_config(syn, part, k).get(cfg, [np.nan])) for k in ("LBA", "ROA", "CER", "WER")]
    print(f"| {label} | " + " | ".join(cells) + " |")
print(f"| Oracle (sees ground truth; upper bound) | " + " | ".join(f"{page_means(b['oracle'], k):.3f}" for k in ("LBA", "ROA", "CER", "WER")) + " |")

print("\n**Does PPO add anything over imitation?** (same seed, final − imitation; 95% bootstrap CI over pages)\n")
print("| Metric | Per-seed differences | Mean | 95% CI |\n|---|---|---|---|")
for k in ("LBA", "ROA", "CER", "WER"):
    seeds, d, lo, hi = paired(syn, "full", "full", k, "final", "imitation")
    print(f"| {k} | " + ", ".join(f"{x:+.3f}" for x in d) + f" | {d.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] |")

print("\n**Text correction with a real English dictionary** (main agent, 5 seeds)\n")
print("| | CER | WER |\n|---|---|---|")
print(f"| Agent | {fmt(by_config(syn, 'final', 'CER')['full'])} | {fmt(by_config(syn, 'final', 'WER')['full'])} |")
print(f"| Agent + correction (50k-word English list) | {fmt(by_config(syn, 'final+lex', 'CER')['full'])} | {fmt(by_config(syn, 'final+lex', 'WER')['full'])} |")

print("\n## Real scanned forms (FUNSD, 50 test forms, real Tesseract OCR)\n")
print("| Method | LBA ↑ | Word-pair F1 ↑ |\n|---|---|---|")
rb = real["baselines"]
for name, key in [("Raw Tesseract", "raw"), ("Hand-tuned rules", "heuristic")]:
    print(f"| {name} | {page_means(rb[key], 'LBA'):.3f} | {page_means(rb[key], 'pairF1'):.3f} |")
for label, cfg, part in [("Agent trained on synthetic pages only", "full", "final"),
                         ("FUNSD only: imitation", "funsd_only", "imitation"), ("FUNSD only: imitation → PPO", "funsd_only", "final"),
                         ("Synthetic → FUNSD: imitation", "funsd_ft", "imitation"), ("Synthetic → FUNSD: imitation → PPO", "funsd_ft", "final")]:
    L, P = by_config(real, part, "LBA").get(cfg), by_config(real, part, "pairF1").get(cfg)
    if L:
        print(f"| {label} | {fmt(L)} | {fmt(P)} |")
print(f"| Oracle (upper bound for this action set) | {page_means(rb['oracle'], 'LBA'):.3f} | {page_means(rb['oracle'], 'pairF1'):.3f} |")
for a, pa, b_, pb, label in [("funsd_ft", "final", "funsd_ft", "imitation", "PPO vs imitation (synthetic → FUNSD)"),
                             ("funsd_ft", "final", "funsd_only", "final", "synthetic pre-training vs none (after PPO)")]:
    if any(n.startswith(a + "_s") for n in real) and any(n.startswith(b_ + "_s") for n in real):
        seeds, d, lo, hi = paired(real, a, b_, "LBA", pa, pb)
        print(f"\n{label}: LBA difference per seed " + ", ".join(f"{x:+.3f}" for x in d) + f"; mean {d.mean():+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}]")
