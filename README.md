# RL agent for post-OCR layout correction

[![tests](https://github.com/samhita18/rl-ocr-layout-correction/actions/workflows/tests.yml/badge.svg)](https://github.com/samhita18/rl-ocr-layout-correction/actions/workflows/tests.yml)

OCR engines read characters well but often get page **structure** wrong: paragraphs come back as loose lines,
two columns or table cells are glued into one box, and multi-column pages are read across the columns.
This project trains a reinforcement-learning agent that repairs that structure *after* OCR, by editing the OCR
boxes one action at a time:

| Action | Fixes |
|---|---|
| **Merge** a box with the one below | paragraphs/titles broken into lines |
| **Split** a one-line box at its widest gap | glued columns or table cells |
| **Reorder** a box with its successor | wrong reading order |
| **Retain** a box (freeze it) | nothing to fix: leave it alone |

The page is a graph (one node per OCR box, edges to spatial neighbours). A graph-attention actor-critic picks
an (box, action) pair; it is first trained to **imitate** a ground-truth oracle (DAgger) and then fine-tuned with
**PPO** on a reward built from the four metrics below.

Started as a course project by a team of three (Reinforcement Learning, VIT Chennai). This repository turns the
original notebook into reproducible code and adds the experiments the notebook was missing:
multiple seeds, ablations, an honest text-correction baseline, and a test on **real scanned pages**.

**Metrics.** LBA (layout block accuracy: a predicted box counts only if it is exactly one true block) ·
ROA (reading-order accuracy) · CER / WER (character / word error rate of the page text).

## Results

### Synthetic pages (200 held-out pages, mean ± std over 5 seeds)

| Method | LBA ↑ | ROA ↑ | CER ↓ | WER ↓ |
|---|---|---|---|---|
| Raw OCR | 0.192 | 0.940 | 0.272 | 0.355 |
| Hand-tuned rules | 0.774 | 0.962 | 0.163 | 0.229 |
| Random agent | 0.157 | 0.826 | 0.464 | 0.566 |
| Imitation only (GAT) | 0.964 ± 0.023 | 0.986 ± 0.007 | 0.035 ± 0.019 | 0.097 ± 0.021 |
| Imitation → PPO (GAT) — main | 0.989 ± 0.006 | 0.993 ± 0.003 | 0.035 ± 0.008 | 0.097 ± 0.009 |
|   ablation: PPO without reward shaping | 0.991 ± 0.003 | 0.995 ± 0.001 | 0.031 ± 0.008 | 0.092 ± 0.008 |
|   ablation: no graph message passing | 0.997 ± 0.003 | 0.997 ± 0.001 | 0.026 ± 0.004 | 0.087 ± 0.004 |
|   ablation: PPO from scratch (no imitation) | 0.478 ± 0.053 | 0.927 ± 0.007 | 0.216 ± 0.009 | 0.289 ± 0.010 |
| Oracle (sees ground truth; upper bound) | 1.000 | 1.000 | 0.010 | 0.069 |

**What the extra experiments showed**

- **Imitation does most of the work; PPO adds a small but consistent gain.** Same seed, PPO − imitation:
  LBA +0.025 (95% CI +0.018 to +0.033, positive for all 5 seeds), ROA +0.007; no change in CER/WER.
- **Imitation is essential.** PPO from scratch reaches only 0.48 LBA. Early on it learns the "retain everything"
  shortcut (LBA stuck at 0.156 for the first 60–90 iterations in every seed) and only partly escapes it.
- **The reward shaping is not needed** on these pages: removing it gives the same result (0.991 vs 0.989).
- **The graph message passing is not needed either**: with self-loops only the agent scores 0.997. The node
  features already describe each box's neighbours (box below, gap, alignment), so the GAT layers add nothing here.
- The original notebook's single run (LBA 0.983, CER 0.019) lies within the seed-to-seed spread.

**Text correction.** The notebook corrected low-confidence words against the generator's own 200-word vocabulary,
which always contains the right answer. Replaced with the 50,000 most frequent English words (`wordfreq`), which
knows nothing about the generator: correction still lowers WER from 0.097 to 0.051 (5 seeds), but the dictionary also
makes real mistakes (e.g. "rnodel" → "anode").

### Real scanned forms (FUNSD, real Tesseract OCR)

50 test forms; mean ± std over 5 seeds. FUNSD gives the true text blocks of each form; the OCR is real Tesseract output.

| Method | LBA ↑ | Word-pair F1 ↑ |
|---|---|---|
| Raw Tesseract | 0.265 | 0.547 |
| Hand-tuned rules | 0.408 | 0.626 |
| Agent trained on synthetic pages only | 0.240 ± 0.030 | 0.440 ± 0.029 |
| FUNSD only: imitation | 0.342 ± 0.038 | 0.535 ± 0.035 |
| FUNSD only: imitation → PPO | 0.394 ± 0.019 | 0.584 ± 0.013 |
| Synthetic → FUNSD: imitation | 0.356 ± 0.016 | 0.576 ± 0.014 |
| Synthetic → FUNSD: imitation → PPO | 0.402 ± 0.008 | 0.599 ± 0.017 |
| Oracle (upper bound for this action set) | 0.570 | 0.747 |

- **The synthetic-only agent does not transfer to real scans**: 0.240 LBA, slightly *below* raw Tesseract (0.265).
- **Fine-tuning on the 149 real training forms lifts it to 0.402 ± 0.008**, level with the hand-tuned rules (0.408)
  but not better, and still below them on word-pair F1 (0.599 vs 0.626).
- **PPO matters more on real pages than on synthetic ones:** +0.046 LBA over imitation alone (95% CI +0.023 to
  +0.071, positive for all 5 seeds). Imitating the oracle is much harder on real forms (after imitation the agent agrees with
  it on ~50–55% of states, vs ~85% on synthetic pages), which leaves more room for the reward to improve the policy.
- **Pre-training on synthetic pages helps only slightly** (+0.008 LBA, CI −0.002 to +0.021), though it makes runs
  more stable (std 0.008 vs 0.019).
- **The action set is the ceiling:** an oracle that sees the ground truth reaches only 0.570, because real errors
  (a field split mid-line, boxes that are not directly below each other) cannot all be fixed with merge-below and
  split-at-widest-gap.

## Run it

```bash
pip install -r requirements.txt            # plus the Tesseract binary for real pages
python -m pytest -q                        # 17 tests, incl. the README tables against the saved scores

# synthetic experiments: 4 configurations x 5 seeds (~7 min per run on one CPU core; resumable)
python scripts/run_experiments.py --only full noshape nograph scratch

# real scanned forms: download FUNSD, OCR every page with Tesseract, then fine-tune
python -m rlocr.funsd prepare
python scripts/run_experiments.py --only funsd_ft funsd_only

python scripts/evaluate_all.py             # -> results/synthetic.json, results/funsd.json
python scripts/summarize.py                # -> the tables above
```

Demo app (upload a PDF, compare raw Tesseract vs rules vs the agent): `cd app && streamlit run app.py`
(uses the original notebook agent, `app/rl_ocr_agent.pkl`).

## Layout

```
rlocr/core.py       environment, synthetic page generator, metrics, rules baseline, oracle
rlocr/model.py      GAT actor-critic
rlocr/train.py      imitation warm start + PPO, seeds, checkpoints, ablation switches
rlocr/evaluate.py   run a policy on pages and score it
rlocr/funsd.py      real pages: FUNSD + Tesseract -> environment documents
scripts/            run all experiments, evaluate, build the tables
results/            per-page scores behind every number in this README
models/             trained agents: synthetic pages (seed 0) and fine-tuned on FUNSD (seed 0)
app/                Streamlit demo from the original project
```

## Limits

- The main experiments use synthetic pages whose ground truth is known by construction.
- FUNSD has no reading-order annotation, so on real forms only block metrics (LBA, word-pair F1) are reported.
- The action set is narrow: even an oracle with the ground truth reaches only 0.57 LBA on real forms.
- The imitation stage needs a ground-truth oracle, so it only works where labelled pages exist.

## Data and credits

Built as a team of three for a Reinforcement Learning course at VIT Chennai; this repository adds the
reproducible code and the experiments above. FUNSD (Jaume et al., ICDAR-OST 2019) is used for non-commercial
research only and is not redistributed: `python -m rlocr.funsd prepare` downloads it.
