# Final comparison: evaluation data and results

Everything the final tables are computed from. It is on one branch, `boyi/final-results`, and every number can be regenerated:

```bash
BASE_MODEL=Qwen/Qwen3-4B python results/final/make_tables.py              # reuses items.csv (fast)
BASE_MODEL=Qwen/Qwen3-4B python results/final/make_tables.py --recompute  # redoes the Swahili check from the raw answers
BASE_MODEL=Qwen/Qwen3-4B python results/final/make_tables.py --votes      # rebuilds votes.csv from the English vote file (179 MB, not in git)
```

The script needs `lingua` (for `--recompute`) and `numpy`.

| File | Contents |
|---|---|
| `make_tables.py` | The script: raw eval/judge files → every CSV below and `tables.tex`. |
| `items.csv` | One row per (method, dataset, seed, question): answers sampled, Swahili-correct, correct, truncated. |
| `per_seed.csv` | One row per (method, dataset, seed): Sw acc, Any acc, Sw share, Trunc, pass@n (any / Swahili). |
| `summary.csv` | Mean and std over seeds of `per_seed.csv`. |
| `ci.csv` | Paired bootstrap: model − baseline, 95% interval, for each comparison × dataset × metric. |
| `judge.csv` | LLM-judge summary per method: score, fluency, correct %, unearned, error types, score distribution, cost. |
| `judge_ci.csv` | Paired bootstrap of judge score and Swahili fluency, model − baseline. |
| `judge_extra.csv` | Correlation of judge score with correctness; agreement of the 40-answer re-judge (identical score %, within 1 %, weighted κ, identical fluency %). |
| `votes.csv` | One row per training question (2,805): how many of the 8 English answers agree, whether the question is used, whether the vote equals gold, and the label each vote-corruption run trained with. |
| `tables.tex` | The paper's seven tables (main, CI, SFT→RL, SFT→RL CI, judge analysis, overall judge score, overall judge score CI), in the paper's layout. Copy them from here instead of editing numbers by hand. Then the label-source table: own vote vs. gold labels, with the CI as its last row (the corruption runs are in `ci.csv`, the vote agreement in `votes.csv`). |

## Setting

- Model: Qwen3-4B with LoRA. Every method is evaluated at its final checkpoint.
- AfriMGSM-sw TEST: 200 questions × 12 sampled answers.
- MSVAMP-sw: 1000 questions × 4 sampled answers.
- Decoding: temperature 1.0, top-p 0.95, thinking mode, 4096 new tokens.
- Training seeds: 42, 43, 44. The untrained model has no training seed and was evaluated once.

## Metrics

- **Sw acc**: % of sampled answers that are correct (math-verify) **and** whose prose is ≥ 70% Swahili by lingua over all languages (`votedistill/exp2/grpo.py: lid_fraction`, `LID_MIN = 0.7`). Math and LaTeX are stripped before the language check.
- **Any acc**: % of sampled answers that are correct, in any language.
- **Sw share**: Sw acc ÷ Any acc, the share of correct answers that are in Swahili.
- **Trunc**: % of answers cut off at the 4096-token budget. Lower is better.
- **pass@n** (CSV only): % of questions with at least one correct answer among the n samples (Swahili-correct for `pass_sw`).
- **mean ± std**: over the three training seeds (std with ddof = 1).
- **Rounding**: every table is computed from unrounded values and rounded once, half up (48.75 → 48.8). The CSVs keep 4 decimals.
- **CI**: paired bootstrap over questions. Each question's rate is first averaged over the three seeds; 10,000 resamples (seed 42). Sw share is resampled as a ratio of means. A difference is significant when the 95% interval excludes 0.
- **LLM judge**:
  - Judge: Claude Sonnet 4.6 on Bedrock (`global.anthropic.claude-sonnet-4-6`), rubric `v3-e57b6f192c`, code in `votedistill/judge.py`.
  - Data: seed 42, AfriMGSM-sw TEST, the first sampled answer (sample 0) of each of the 200 questions.
  - Judge score: 1–5 from a checklist of the reasoning.
  - Swahili fluency: 1–5.
  - Unearned: correct answers that the judge scored ≤ 2.
  - Error type: % of wrong answers by the judge's `error_category`. Loop / unfinished = `repetition_loop` + `unfinished`; the rest are arithmetic, answer mismatch and other.
  - Judge-score and fluency intervals: bootstrap over questions, 10,000 resamples, seed 42.
  - The judge's own `language_primary` field is unreliable, so the language columns use lingua instead.

## Where the data is

All paths are relative to the repository root. `{s}` = 42, 43, 44.

| Method | AfriMGSM-sw eval | MSVAMP-sw eval | Final step |
|---|---|---|---|
| Untrained | `results/exp2_qwen3-4b/L0/eval/base_test.jsonl` | `results/exp2_qwen3-4b/bench/base__msvamp/eval/base_test.jsonl` | – |
| COPSD (voted) | `runs/L3-voteshort__gsm8k-mt3k__exact__s{s}/eval/step100_test.jsonl` | `bench/L3-voteshort__gsm8k-mt3k__exact__s{s}__msvamp/eval/step100_test.jsonl` | 100 |
| SDRRL | `runs/sdrrl__gsm8k-mt3k__exact__s{s}/eval/step1108_test.jsonl` | `bench/sdrrl__gsm8k-mt3k__exact__s{s}__msvamp/eval/step1108_test.jsonl` | 1108 |
| Our method | `runs/grpo__gsm8k-mt3k__exact__votelidref-lr5e-6-q16-steps300__s{s}/eval/step300_test.jsonl` | `bench/grpo__…-steps300__s{s}__msvamp/eval/step300_test.jsonl` | 300 |
| SDRRL + our RL | `runs/grpo__…-steps300-initsdrrl__s{s}/eval/step300_test.jsonl` | `bench/grpo__…-steps300-initsdrrl__s{s}__msvamp/eval/step300_test.jsonl` | 300 |
| PAM | `runs/pasmr-pam__gsm8k-mt3k__exact__s{s}/eval/step92_test.jsonl` | `bench/pasmr-pam__gsm8k-mt3k__exact__s{s}__msvamp/eval/step92_test.jsonl` | 92 |
| PAM + PASMR RL | `runs/pasmr__gsm8k-mt3k__exact__s{s}/eval/step300_test.jsonl` | `bench/pasmr__gsm8k-mt3k__exact__s{s}__msvamp/eval/step300_test.jsonl` | 300 |
| PAM + our RL | `runs/grpo__…-steps300-initpasmrpam-len4096-rlhalf__s{s}/eval/step300_test.jsonl` | `bench/grpo__…-steps300-initpasmrpam-len4096-rlhalf__s{s}__msvamp/eval/step300_test.jsonl` | 300 |
| *Label source:* same RL, gold answer + gold solution (Jeff's runs) | `runs/grpo__gsm8k-mt3k__exact__goldlidref-lr5e-6-q16-steps300__s{s}/eval/step300_test.jsonl` | `bench/grpo__…goldlidref…__s42__msvamp/eval/step300_test.jsonl` (**seed 42 only**) | 300 |
| *Label source:* our method, 20% / 40% of votes corrupted (Jeff's runs) | `runs/grpo__…-steps300-cor0.2__s42/…`, `…-cor0.4__s42/…` (**seed 42 only**) | – | 300 |
| *Control:* SDRRL with an 8192-token budget (s42) | `decode/sdrrl__gsm8k-mt3k__exact__s42__L0-len8192/eval/step1108_test.jsonl` | – | 1108 |

- `runs/`, `bench/` and `decode/` are under `results/exp2_qwen3-4b/`.
- `grpo__…` stands for `grpo__gsm8k-mt3k__exact__votelidref-lr5e-6-q16-steps300`.
- Each run directory also has `eval_config.json` (the sampling settings) and `config.json` (the training settings).
- `eval/base_test.jsonl` inside a run directory is a copy of the untrained evaluation. It is byte-identical to `L0/eval/base_test.jsonl`.
- In an eval file, each line is one question. It has `item`, `gold`, and per sampled answer: `outputs`, `preds`, `correct`, `truncated`, `language`.

**LLM-judge outputs** are in `results/judge/<run name>/<step>_test.jsonl`. Untrained is `results/judge/L0/base_test.jsonl`. Each line is one judged answer, with:
- `score`, `swahili_fluency`, `error_category`, the checklist fields, `analysis`;
- `rule_correct`, `lid`, `cost_usd`;
- `status`: `ok`, or a refusal or error. Only `ok` lines are counted.

Other judge files:
- `step300_test.retest.jsonl` (our method) is the consistency re-judge.
- `phase2.log` is the log of the full judge run.

**Not on this branch** (on the shared disk, not in git):
- the LoRA checkpoints, under `/data/user_data/boyil2/votedistill_ckpt/exp2_qwen3-4b/`;
- the training rollouts. These are on `boyi/baselines` and `boyi/pasmr` in each run's `rollouts.jsonl`.

## Notes

- **Label-source CIs** use the seeds both runs have: our method vs. gold on AfriMGSM over seeds 42/43/44, on MSVAMP seed 42 only; the corruption runs vs. our method, seed 42.
- **Judge coverage**: the judge covers **seed 42 only**, at $1.9–3.5 per method. All accuracy metrics cover every seed.
- **Judge refusal**: the judge refused one COPSD answer (item 68, a false positive of its safety filter), so COPSD has 199 judged answers.
- **Budget control**: SDRRL given 8192 tokens is the preregistered check that the gain of SDRRL + our RL is not from the token budget (`results/exp2/PREREGISTRATION.md`, 2026-11-29 and 2026-12-04).
- **Where the data came from**: this branch starts from `boyi/baselines` and adds files from two other branches:
  - the PAM / PASMR / PAM + our RL evaluations from `boyi/pasmr`;
  - `results/judge/` and `votedistill/judge.py` from `boyi/llm-judge`.

## Qualitative analysis (`qualitative/`)

`BASE_MODEL=Qwen/Qwen3-4B python results/final/qualitative/make_qualitative.py` (add `--recompute` to redo the per-answer text checks). CPU only; it uses the eval and judge files above.

| File | Contents |
|---|---|
| `reasoning.csv` | The proposal's analysis: correct/wrong reasoning × correct/wrong answer per method. From the LLM judge (seed 42, first answer): correct reasoning = understood the problem and every step correct, with at most one small slip (`main`) or none (`strict`). |
| `transitions.csv` | Same question, before → after an RL stage (SDRRL → + our RL, PAM → + our RL, PAM → + PASMR RL, untrained → our method): fixed, broken, by the judge's error category. |
| `degeneration.csv` | All 12 answers × 3 seeds on AfriMGSM: truncation, loops (a 10-word sequence repeated ≥ 4 times and cut off), top-word share, Swahili share of the thinking and of the final answer, answers that pass the Swahili check but fail the distinct-function-word check, median length. |
| `outputs.csv` | The per-answer checks behind `degeneration.csv`. |
| `examples.md`, `candidates.csv` | One worked example per fixed rule (finishes instead of looping, switches to Swahili, remaining failure, regression, PASMR pivot misread vs. ours), with the Swahili and English question, both answers and the judge's comments; every candidate in the CSV. |
| `tables.tex` | Reasoning × answer, degeneration, and transition tables. |
