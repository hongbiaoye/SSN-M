# CSA Stage A@2000 — Test982 Caption Blind Eval

- Finished: 2026-12-07T04:24:05.959376+00:00
- Adapter SHA256: `b5992359d42cb4bf1e86528a304b09528c5074dd044015e915dae40f2d010535`
- Predictions SHA256: `8f12469dca275b71711ce534fb8a2364c7b97a106b8f084269860af09ae3e734`
- Prompt: `A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: <image>
Describe the scene in one short sentence. ASSISTANT:` · greedy · max_new=32
- Non-caption branches: **not re-run** (MCQ / O1 / S1 / R@1 sealed Method v1.0)

## Caption metrics (n=982)

| Metric | V2-ES (sealed) | CSA Stage A@2000 | Δ |
|---|---:|---:|---:|
| CIDEr | 0.43532541645609346 | 0.60924080633512 | 0.17391538987902655 |
| Bleu_1 | 0.5637011179327015 | 0.6239870340355932 | 0.06028591610289169 |
| Bleu_4 | 0.14705374324760995 | 0.20042438194064563 | 0.05337063869303568 |
| METEOR | 0.1683454567923673 | 0.1995618728458656 | 0.031216416053498314 |
| ROUGE_L | 0.4126507753541555 | 0.45756179275836534 | 0.04491101740420983 |
| SPICE | 0.0859872586659963 | 0.1203676321148873 | 0.034380373448891 |
| subject_omission | 0.4124236252545825 | 0.4592668024439919 | 0.04684317718940939 |
| object_hallucination | 0.5244399185336049 | 0.43686354378818737 | -0.08757637474541757 |

## Paired Bootstrap ΔCIDEr (CSA − V2-ES)

- mean Δ: **0.1739**
- 95% CI: **[0.1412, 0.2073]**
- P(Δ>0): **1.0000** · frac_positive=0.6059

## Gates

- `CIDEr_ge_0.455`: **PASS**
- `bootstrap_ci_lower_gt_0`: **PASS**
- `beat_baseline_0.435`: **PASS**

## Sealed non-caption (unchanged)

- MCQ: 0.90020366598778
- R@1: 0.10590631514787674
- LIST macro-F1 (raw V2-ES): 0.3084229574121152
