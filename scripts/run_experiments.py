"""Train every configuration x seed. Resumable: finished runs are skipped, partial runs continue.

    python scripts/run_experiments.py --worker 0 --of 2 --budget-min 60 &
    python scripts/run_experiments.py --worker 1 --of 2 --budget-min 60
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rlocr import train

SEEDS = [0, 1, 2, 3, 4]
CONFIGS = {                     # name -> extra CLI flags
    "full": [],                 # imitation warm start -> PPO (the notebook's recipe)
    "noshape": ["--no-shaping"],
    "nograph": ["--no-graph"],
    "scratch": ["--no-warmstart"],
    # real scanned forms (FUNSD train split); fine-tune the synthetic agent of the same seed, or train from scratch
    "funsd_ft": ["--funsd", "--nmax", "96", "--init", "runs/full_s{seed}/final.pt"],
    "funsd_only": ["--funsd", "--nmax", "96"],
}
p0 = argparse.ArgumentParser(add_help=False); p0.add_argument("--only", nargs="*", default=None)
_only = p0.parse_known_args()[0].only
JOBS = [(c, s) for s in SEEDS for c in CONFIGS if (_only is None or c in _only)]

p = argparse.ArgumentParser()
p.add_argument("--worker", type=int, default=0)
p.add_argument("--of", type=int, default=1)
p.add_argument("--budget-min", type=float, default=1e9)
p.add_argument("--runs-dir", default="runs")
p.add_argument("--only", nargs="*", default=None)
a = p.parse_args()

t0 = time.time()
for k, (cfg, seed) in enumerate(JOBS):
    if k % a.of != a.worker:
        continue
    out = os.path.join(a.runs_dir, f"{cfg}_s{seed}")
    if os.path.exists(os.path.join(out, "final.pt")):
        continue
    left = a.budget_min - (time.time() - t0) / 60
    if left < 0.5:
        print("worker budget used up", flush=True); break
    print(f"== {cfg} seed {seed}", flush=True)
    flags = [f.format(seed=seed) for f in CONFIGS[cfg]]
    r = train.main(["--seed", str(seed), "--out", out, "--budget-min", str(left)] + flags)
    if r == "partial":
        break
print("worker", a.worker, "stopped after", round((time.time() - t0) / 60, 1), "min", flush=True)
