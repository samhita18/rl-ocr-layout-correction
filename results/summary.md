## Synthetic pages (200 held-out pages, 5 seeds)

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

**Does PPO add anything over imitation?** (same seed, final − imitation; 95% bootstrap CI over pages)

| Metric | Per-seed differences | Mean | 95% CI |
|---|---|---|---|
| LBA | +0.055, +0.026, +0.024, +0.012, +0.007 | +0.025 | [+0.018, +0.033] |
| ROA | +0.006, +0.004, +0.001, +0.014, +0.011 | +0.007 | [+0.004, +0.010] |
| CER | +0.015, +0.008, +0.013, -0.022, -0.013 | +0.000 | [-0.009, +0.010] |
| WER | +0.016, +0.008, +0.014, -0.024, -0.014 | -0.000 | [-0.010, +0.010] |

**Text correction with a real English dictionary** (main agent, 5 seeds)

| | CER | WER |
|---|---|---|
| Agent | 0.035 ± 0.008 | 0.097 ± 0.009 |
| Agent + correction (50k-word English list) | 0.029 ± 0.008 | 0.051 ± 0.009 |

## Real scanned forms (FUNSD, 50 test forms, real Tesseract OCR)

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

PPO vs imitation (synthetic → FUNSD): LBA difference per seed +0.034, +0.053, +0.064, +0.022, +0.056; mean +0.046, 95% CI [+0.023, +0.071]

synthetic pre-training vs none (after PPO): LBA difference per seed +0.024, -0.010, -0.008, +0.025, +0.007; mean +0.008, 95% CI [-0.002, +0.021]
