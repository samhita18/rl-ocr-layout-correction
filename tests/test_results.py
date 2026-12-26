"""The README's main table must follow from the saved per-page scores, and those from the saved agent."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from rlocr.evaluate import load, run_policy, score, test_docs as held_out_pages

ROOT = Path(__file__).resolve().parents[1]
SYN = json.loads((ROOT / "results" / "synthetic.json").read_text())
REAL = json.loads((ROOT / "results" / "funsd.json").read_text())
README = (ROOT / "README.md").read_text(encoding="utf-8")


def row(start):
    line = next(x for x in README.splitlines() if x.startswith(f"| {start}"))
    return [float(re.search(r"\d\.\d+", cell)[0]) for cell in line.split("|")[2:-1]]


def over_seeds(data, runs, stage, keys):
    return [np.mean([[r[k] for r in data[f"{runs}_s{s}"][stage]] for s in range(5)]) for k in keys]


@pytest.mark.parametrize("start, runs, stage", [
    ("Imitation only", "full", "imitation"), ("Imitation → PPO", "full", "final"),
    ("  ablation: PPO without", "noshape", "final"), ("  ablation: no graph", "nograph", "final"),
    ("  ablation: PPO from", "scratch", "final")])
def test_synthetic_table(start, runs, stage):
    assert row(start) == pytest.approx(over_seeds(SYN, runs, stage, ("LBA", "ROA", "CER", "WER")), abs=.0006)


@pytest.mark.parametrize("start, runs, stage", [
    ("Agent trained on synthetic", "full", "final"), ("FUNSD only: imitation →", "funsd_only", "final"),
    ("Synthetic → FUNSD: imitation →", "funsd_ft", "final")])
def test_real_forms_table(start, runs, stage):
    assert row(start) == pytest.approx(over_seeds(REAL, runs, stage, ("LBA", "pairF1")), abs=.0006)


def test_saved_agent_still_gives_its_saved_scores():
    agent = load(ROOT / "models" / "agent_synthetic.pt")
    pages = held_out_pages(200)[:30]
    got = [r["LBA"] for r in score(pages, lambda d: run_policy(d, agent))]
    assert got == pytest.approx([r["LBA"] for r in SYN["full_s0"]["final"][:30]])
