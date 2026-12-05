# Experiment 2 — analysis plan, fixed before any trained level is evaluated

Written 2026-11-12, before any Experiment 2 training run. Changes after this date are listed at the bottom with
their reason, so it stays clear which choices were made before seeing results.

## Question
What does the teacher transfer in crosslingual on-policy self-distillation (Qwen3-1.7B, Swahili), and does the
benefit of each kind of privileged information depend on the student's per-item capability?

## Levels (student always sees only the Swahili question)
| Level | Teacher sees | Role |
|---|---|---|
| L0 | — (no training) | baseline |
| L1 | + English question | value of the English question |
| L2 | + final answer only, in the reference slot | answer leakage (Zou et al. 2026 predict little transfer) |
| L3 | + full English reasoning trace | trace transfer (Experiment 1 when the trace is voted) |
| L3-shuffled | + trace of a different problem (fixed-seed derangement) | placebo for the content of the reference |

L2, L3 and L3-shuffled use the same COPSD reference slot and wording; only the content differs.
Gold variants (-gold) are upper bounds; label-free variants (-vote) use the model's own English majority vote.

## Evaluation (unchanged from the COPSD protocol)
AfriMGSM Swahili, fixed split (`results/splits/`): DEV 50 for checkpoint selection only, TEST 200 for reporting.
Thinking mode, n = 12, T = 1.0, top-p 0.95, 4096 new tokens, vLLM seed 42, COPSD's extraction and grader.

## Metrics
- **Primary: maj@12** on TEST (majority answer correct).
- Secondary: pass@12, mean per-sample accuracy.
- Mechanism: truncation rate, loop rate (an 8-word window repeated ≥ 5 times), format rate, accuracy among finished
  samples, share of Swahili text.
- Intervals: paired bootstrap over items (10,000 resamples, seed 42); with several seeds, report each seed and the
  seed-mean.

## Training and selection
- Same hyperparameters for every level (official COPSD, `votedistill/copsd/config.py`), same steps, same checkpoints
  (every 10 steps).
- Checkpoint selected by DEV **maj@12** (ties → earlier step). (The earlier gold-COPSD run selected by pass@12; it
  will be re-selected by maj@12 for comparison.)
- At least 2 training seeds per trained level.

## Capability groups (`votedistill/exp2/capability.py`)
From the base model only, no gold labels: L0 (Swahili, 12 samples) and L0-eng (English AfriMGSM, 12 samples) of the
same items. English confident = more than half of the 12 English samples give the English majority answer.
- A: English confident, Swahili majority ≠ English majority (the "access" gap; transfer should help most)
- B: English confident, Swahili majority = English majority
- C: English not confident
Group sizes are reported on DEV and TEST from base outputs alone. Hypothesis test: gain over L0 per level within each
group (paired bootstrap within group). With TEST 200, group-level comparisons are exploratory unless a group has
≥ 60 items; Yoruba is the planned extension for power.

## Pre-training screen (`votedistill/exp2/screen.py`)
For every teacher context, on the same student rollouts of the 500 COPSD training problems (2 per problem):
Zou et al.'s D (mean |log p_student − log p_teacher| of the sampled token) and the step-0 COPSD loss. Prediction to
test: the ranking of contexts by D predicts the ranking of TEST maj@12 gains (Spearman over levels; per item later).

## Open decisions (to be resolved before the label-free runs)
1. Training data for voted references: COPSD olympiad set (vote precision 0.79 at ≥ 5/8), machine-translated
   GSM8K questions (vote precision 0.93), or both.
2. Vote threshold for accepting a voted reference.
3. Whether to keep COPSD's right-padded teacher prompt layout in training (faithful to the official code:
   `multilingual_opsd_trainer.py` concatenates right-padded teacher prompts and generations with a pad-only mask and
   no position ids) or score each sequence unpadded. Measured on the screen rollouts (`padcheck_L3-gold.json`): for
   L3-gold, 75% of teacher prompts carry pads (mean 394, max 1378) and the teacher distribution moves by
   KL 0.0104 per token, against an L3-gold teacher signal of fkl 0.030; correct position ids remove ~80% of it.
4. Capability groups as defined above are nearly degenerate on AfriMGSM-swa: TEST A/B/C = 174/15/11 (DEV 42/4/4), and
   within A, 159 of 174 items have no Swahili sample matching the English answer. Only A reaches 60 items, so the
   planned group analysis has no power at the base model; an alternative capability axis is needed.

## Changes after writing
- 2026-11-12, before any result of a trained level (found by reading the code and checking prompts token by token):
  removed the level "L0+instr". COPSD's `language_config.py` ends with
  `for code, cfg in AFRICAN_LANGUAGE_CONFIG.items(): cfg["teacher_final_instruction"] = cfg["student_instruction"]`,
  so for Swahili the teacher prompt without English question and reference is token-identical to the student prompt:
  training it is a no-op, and L1 vs L0 differs only by the English question. The identical context is kept in the
  pre-training screen as a correctness check ("L0-same", D must be ~0).
- 2026-11-13, before any trained level was evaluated (decisions with the user):
  - Padding (open decision 3): two L3-gold runs, `official` layout (faithful to COPSD) and `exact` layout (pads
    stripped before the completion is appended; `copsd/train.py:LAYOUTS`). All other runs use `exact`.
  - Training data (open decision 1): all three, as separate runs of L3-vote: `copsd`, `gsm8k-mt` (500 GSM8K *train*
    questions, NLLB-200 3.3B sentence-level translation, number-preservation QC; `exp2/translate.py`) and `mix`
    (half each). To compare data and not data size, every vote-context dataset is subsampled to the same size
    N = min(accepted copsd, accepted gsm8k-mt), seed 42 (`exp2/trainsets.py`).
  - Vote threshold (open decision 2): the proposal's 5/8 (unique majority), English thinking-mode consensus, n = 8,
    T = 0.6, 16384 tokens. Rejected questions are dropped. Reference = text after `</think>` of the first finished
    sample agreeing with the majority (matches the format of COPSD's gold `solution`, a worked solution, not a trace).
  - Steps: the official 100 (the earlier gold run used 60), checkpoints every 10, DEV maj@12 selection over all ten.
  - Training seed is now a parameter (data order, LoRA init, sampling); first seed 42, second seed after the first
    round. Evaluation sampling seed stays 42 for every model.
  - Capability axis (open decision 4): undecided. Candidate (gold-free, varies across items): number of the 12 L0
    samples that finish (do not hit the 4096-token limit). TEST distribution 0: 38, 1-2: 74, 3-5: 57, 6-12: 31 items;
    L0 pass@12 rises 0.00 / 0.08 / 0.21 / 0.39 across these bins.
- 2026-11-13, after seeing DEV curves but before any TEST result: DEV maj@12 barely moves across checkpoints
  (0.08-0.14 for every run, base 0.12; one item = 0.02), so DEV maj@12 selection is close to random. The primary
  analysis stays as written (DEV maj@12 selection); added a selection-free analysis: every run is also evaluated on
  TEST at its final checkpoint (step 100), and all contrasts are reported for both.
- 2026-11-13 ~15:30, loss-clip ablation (decided with the user after the D screen, before any ablation TEST result):
  runs `<ctx>__copsd__exact__{noclip,clip0.5}__s{42,43}` for L1 and L3-gold, plus L3-shuffled-gold without clip.
  Contrasts in `summary.py` ("no clip: ...", "clip 0.5: ...", "clip effect ..."). Clip diagnostics:
  `exp2/clipstats.py`, results/exp2/screen/*/clipstats.txt.
- 2026-11-13 ~16:00, two-stage gold-free experiment (written before any TEST result of the clip ablation or of these
  runs; known at the time: TEST of the official-clip grid and of 3 L3-vote runs, the clip diagnostics, and the
  *training-rollout* curves of the ablation runs, in which clipped runs learn to finish, boxed 0.28-0.40 at steps
  31-60, and unclipped / clip-0.5 runs do not, 0.09-0.19).
  Hypothesis: the official clip produces COPSD's gain on Swahili (learning to terminate) and blocks the teacher's
  information; stage 1 with the clip teaches termination, stage 2 without it transfers information.
  Everything is gold-free except evaluation: the teacher reference is the English majority vote (L3-vote), the
  self-SFT filter is agreement with that vote, and the **primary analysis uses the fixed final checkpoint (step 100;
  self-SFT alone: step 30)**, since DEV selection uses gold labels (DEV-selected numbers are reported as secondary).
  - Switch step N = 30, by a gold-free rule fixed now: the first checkpoint after which the boxed rate of the clipped
    runs' training rollouts stops rising (L3-vote/L3-gold copsd s42/s43, 10-step windows: 0.20-0.22, 0.32-0.38,
    0.50-0.57, then 0.46-0.54 and lower).
  - Stage 2 continues the stage-1 run (adapter, AdamW state, LR schedule, RNG) to step 100 with the arm's context
    and clip; data copsd (vote-accepted rows for vote contexts), exact layout, seeds 42 and 43.
  - Arms: A (method) stage 1 = clipped L3-vote 30 steps, stage 2 no clip with L3-vote / L1 / L3-shuffled-vote;
    A-oracle the same with L3-gold in both stages; B = plain clipped L3-vote 100 steps (existing runs); C = L3-vote
    without clip from step 0; D stage 1 = vote-filtered self-SFT 30 steps (`exp2/selfsft.py`: base model, 8 samples
    per vote-accepted question with the student prompt and training sampling, keep finished answers equivalent to
    the vote, at most 2 per question; NLL with the COPSD optimizer, batch and schedule), then stage 2 as A (L3-vote);
    D-alone = the self-SFT checkpoint at step 30.
  - Primary contrasts (TEST, step 100, paired bootstrap, per seed and pooled over seeds): (1) A L3-vote - A placebo,
    (2) A L3-vote - A L1, (3) A L3-vote - B, (4) A L3-vote - A-oracle; secondary: A - C, D - A, D-alone - B.
    Metrics as before (maj@12 primary, pass@12, mean_acc), plus the mechanism table (truncation, loops, accuracy of
    finished answers, distinct-word degeneration measure, language).
  - Degeneration measure added to the mechanism table (calibrated on existing step-100 outputs before these runs):
    truncated and (verbatim loop or distinct-word share of the last 300 words < 0.3); the verbatim loop detector alone
    misses the word salad of L1 runs.
- 2026-11-13 ~21:00, deviation (decided with the user after seeing the step-100 TEST results of arm A, A-oracle and
  part of the clip ablation): arm D stage 2 (`L3-vote__copsd__exact__s1sft30-noclip__s{42,43}`) cancelled before it
  started. Reason: unclipped training was harmful in every completed run (no clip vs clip, L3-gold: pass@12 -17.2;
  two-stage vs plain COPSD: -9.8), and arm A's stage 2 undid stage 1, so the arm could not answer its question and
  the compute was better spent elsewhere. D-alone (self-SFT, step 30) is kept. Contrast "stage 1: self-SFT - clipped
  COPSD (then no clip)" is therefore not reported.
- 2026-11-13 ~23:45, mechanism follow-ups (before any result of these runs; known: the two-stage and clip-ablation
  TEST results, the token-level mechanism diagnostic `exp2/mechanism.py`, teacher generation `exp2/teachergen.py`).
  Hypothesis: the official clip acts as an entropy regularizer (clipped loss = m x forward KL to the teacher with its
  strongly preferred tokens removed; clipped checkpoints: student entropy +0.70 nats, loop escape x12, p(</think>)
  x70-100 on the base model's text), and this, not the teacher's information, produces COPSD's Swahili gain.
  1. Think in English (copsd/styles.py; Swahili question, English instruction and COPSD's English thinking prefix):
     base-model levels L0-enthink-sw (answer in Swahili), L0-enthink-en, L0-selftrans-sw (translate the question
     first); COPSD with English thinking for student, teacher and evaluation: L1 and L3-vote (official clip) and
     L3-vote without clip, s42/s43. Prediction: the teacher's information can transfer only when the student's text
     is coherent, i.e. L3-vote > L1 here although not with Swahili thinking.
  2. Translation ability of the model itself (exp2/translation.py), before any translate-own-reasoning pipeline.
  3. Teacher-free controls on the official Swahili prompt, s42/s43, no clip: hot-self distillation (teacher = the
     base model on the student's prompt at temperature 1.5 or 2.5) and unlikelihood on verbatim 8-token loops; and
     decoding-only levels (sampling temperature 1.3 / 1.5, repetition penalty 1.1 / 1.3). Prediction: if the clip
     is an entropy regularizer, hot-self (and perhaps higher temperature) reaches COPSD's pass@12 gain over L0
     (+7 to +12 at step 100) without any teacher information. Primary comparison: step-100 TEST, each control - L0
     and each control - clipped COPSD L3-gold (contrasts in summary.py).
- 2026-11-14 ~01:15, decoding x training follow-up. Post hoc: motivated by an observed result, L0-reppen1.1 (base
  model, repetition penalty 1.1, no training) TEST pass@12 0.285 / mean_acc 0.081 / truncation 0.018, above every
  COPSD run (best step-100 mean_acc 0.052). Also known at this point: L0-reppen1.3 and L0-temp1.3/1.5 DEV only,
  L0-selftrans-sw TEST (pass@12 0.24, but answers mostly English), translation ability (EN->SW unusable), self-SFT s42.
  1. Dose curve: base-model levels L0-reppen1.05, L0-reppen1.2 (with 1.1 and 1.3 already queued).
  2. Does COPSD stack with the penalty? `exp2 decode-eval`: TEST at step 100 of L3-gold__copsd__exact and
     L3-vote__copsd__exact (s42/s43) and L3-gold__copsd__official (s42/s43), sampled with repetition penalty 1.1.
     Comparisons: vs the same checkpoint with default decoding, and vs the base model with penalty 1.1 (L0-reppen1.1).
     The second is the one that matters: does training add anything once decoding already prevents loops?
     No prediction committed (post hoc); reported descriptively, all runs listed, no selection.
  Caveat for every repetition-penalty result: vLLM's penalty also counts prompt tokens, and 1.1 was chosen a priori
  but the follow-up exists because it worked; the dose curve is the check against a lucky single setting.
- 2026-11-14 ~01:40, bigger models (requested by the user; no result of these runs known). Base models of the same
  family, no training, same TEST/DEV items, prompt and sampling as L0 (n 12, T 1.0, 4096 tokens): Qwen3-4B and
  Qwen3-8B at default decoding and with repetition penalty 1.1 (levels L0-qwen3-{4b,8b}[-reppen1.1]). Questions:
  is the Swahili looping specific to 1.7B, does the penalty still help a bigger model, and how does Qwen3-1.7B
  with the penalty compare with a 2.4x / 4.7x bigger model. Expectation (not a test): bigger models loop less and
  gain less from the penalty. Descriptive; no checkpoint selection involved.
- 2026-11-14 ~10:00, Qwen3-4B and penalty-rollout self-distillation (requested by the user: a gold-free, on-policy
  method that keeps Swahili output while breaking loops; written before any result of these runs). Known: all
  Qwen3-1.7B results above, base Qwen3-4B/8B with and without repetition penalty 1.1.
  Hypothesis: the teacher's information has not transferred in any setting because the teacher scores degenerate
  student text; if the student's own rollouts are coherent, it can. Method "rp" (penalty-rollout self-distillation):
  COPSD's trainer unchanged except that the student's on-policy rollouts are sampled with repetition penalty 1.1
  (vLLM; evaluation decoding is separate). Teacher = the same model with its *own* English majority-vote solution
  (L3-vote; gold-free). Second candidate "penalty-decoded self-SFT" (selfsft-vote ... __rp): the model's own Swahili
  answers sampled with penalty 1.1, kept if finished, in Swahili, and equal to its English majority vote; 30 SFT steps.
  Grid, seeds 42/43, 100 steps (self-SFT 30), official hyperparameters otherwise:
    Qwen3-4B: L3-vote, L1, L3-vote no clip (default rollouts); L3-vote rp, L1 rp, L3-vote rp-noclip; hot-self τ1.5
              (teacher-free control); penalty-decoded self-SFT. Qwen3-4B's voted references come from its own English
              thinking consensus (same settings as the 1.7B consensus: 500 COPSD items, n 8, T 0.6, 16384 tokens,
              vote threshold 5/8), run in 5 shards (items[i::5]) and merged.
    Qwen3-1.7B: L3-vote rp, L1 rp, L3-vote rp-noclip, penalty-decoded self-SFT (default-rollout runs exist).
  Evaluation (selection-free, no DEV sweep): TEST at the final checkpoint with default decoding and with repetition
  penalty 1.1 (`exp2 eval-final`); existing 1.7B runs L1, L3-vote noclip and hot-self τ1.5 also get the penalty
  evaluation. 4B training runs on RTX PRO 6000 (does not fit an A6000 next to vLLM); all evaluation on A6000.
  Primary outcomes (paired bootstrap, per seed), for each model:
    P1 beats the training-free baseline: rp L3-vote with penalty decoding - base + penalty 1.1, and rp L3-vote with
       default decoding - base + penalty 1.1 (loop-breaking internalised); on maj@12, pass@12, mean_acc.
    P2 Swahili kept: answer-language share of rp L3-vote >= that of base + penalty 1.1 (descriptive, with CI).
    P3 transfer: rp L3-vote - rp L1 (information effect when rollouts are coherent).
    P4 clip: rp L3-vote - rp L3-vote no clip.
  Predictions: P3 > 0 on Qwen3-4B (and smaller or none on 1.7B); P1 >= 0; P4 smaller than with default rollouts
  (with coherent rollouts the clip's entropy effect matters less). A method "works" only if P1 > 0 on mean_acc or
  maj@12 with the CI excluding zero in both seeds and P2 holds.
- 2026-11-14 ~15:10, implementation note (before any Qwen3-4B voted run started): Qwen3-4B has only a COPSD
  consensus (no GSM8K one), so its vote contexts are not size-equalised with GSM8K: 487 voted COPSD rows (vote share
  >= 5/8; the 1.7B voted runs had 442 after equalisation). Qwen3-1.7B rows unchanged (verified identical qids).
  4B consensus: maj@8 0.882 vs gold, coverage at 5/8 0.974, precision 0.893 (1.7B thinking-mode: 0.889 precision).
- 2026-11-14 ~20:30, self-SFT filter ablation (agreed with the user; written before any of these runs started).
  Known: every result above. COPSD with the voted reference does not transfer (P3 failed on both models, by ~18
  maj@12 points on 4B); penalty-decoded self-SFT is the only method that breaks loops and keeps Swahili, and with
  penalty decoding it ties base + penalty 1.1. Open question: is the English majority vote what makes self-SFT work,
  or would any finished Swahili answer do? That decides whether the result supports the proposal (the model's own
  English understanding teaches its Swahili) or is plain penalty-decoded self-training.
  Arms (selfsft.FILTERS): one shared sample pool per model (the existing penalty-1.1 generation, 8 samples per
  question over the vote-accepted COPSD questions); a sample is eligible if it finished, has an answer after
  </think> and is in Swahili. It is kept if its answer equals:
    vote      the English majority vote (the method; gold-free)
    swvote    the majority of the question's own eligible Swahili samples (>= 2 agreeing, strictly more than any
              other answer; gold-free, no English)
    nofilter  anything (no answer check)
    gold      the gold answer (oracle upper bound; analysis only, not a candidate method)
  at most 2 per question, then subsampled (seed 1234) to the smallest arm (gold on both models): 208 rows on 1.7B,
  305 on 4B. Run names selfsft-vote__copsd__exact__rp-<filter>__s{42,43}; training and evaluation exactly as the
  existing penalty-decoded self-SFT (30 SFT steps; TEST at step 30 with default decoding and with penalty 1.1).
  The vote arm is re-run at the equalised size (the existing runs used 228 / 308 rows).
  Known before training (descriptive, computed with gold on the kept training answers; not an outcome): share of
  kept answers that are correct: 1.7B vote 0.865, swvote 0.250, nofilter 0.178; 4B vote 0.902, swvote 0.443,
  nofilter 0.239. Kept sets cover different questions (1.7B 135 / 158 / 191 / 125; 4B 181 / 204 / 256 / 180).
  Primary outcomes (TEST, default decoding, mean_acc and maj@12, paired bootstrap per seed, each model):
    F1 English vote vs Swahili self-vote: vote - swvote      (does English understanding add over self-consistency?)
    F2 English vote vs no filter:         vote - nofilter    (does any answer filter matter?)
    F3 gap to the oracle:                 gold - vote        (how much a perfect verifier would add)
  Secondary: the same with penalty-1.1 decoding; truncation and Swahili share per arm.
  Predictions: F1 > 0 and F2 > 0 on mean_acc (the filter's precision gap is large); F3 small (|F3| < F2).
  The proposal's claim is supported if F1 > 0 with the CI excluding zero in both seeds on at least one model.
  If F1 ~ 0 and F2 ~ 0, the self-SFT gain is loop-breaking from penalty-decoded data, not English knowledge, and is
  reported as such. Next step (iteration / more questions to beat base + penalty) is decided after these results.
- 2026-11-14 ~22:30, large self-SFT filter ablation (agreed with the user: larger set, more steps, a bigger model;
  written before any of these runs or their data exist). Known: the small ablation above: F1, F2, F3 all ~0 on
  both models (gold-correct training answers = 18%-correct ones). Question: is answer correctness irrelevant only
  because 30 steps on 200-300 examples teach form (finish, no loops) but not reasoning?
  Data: gsm8k-mt3k = a 3000-question GSM8K *train* sample (data.gsm8k_items n 3000, seed 42; may overlap the
  500-question gsm8k-mt sample), NLLB-200 3.3B translation with the same QC; English thinking-mode consensus per
  model on the 3000 English questions (n 8, T 0.6, 16384 tokens, threshold 5/8, as before; sharded and merged).
  Sample pool per model: 8 Swahili samples per QC-passing question with repetition penalty 1.1 (COPSD training
  sampling, 2048 tokens), over *all* questions (the gold / no-filter / Swahili-vote arms are not restricted to
  questions the English vote accepted). Arms as before (vote / swvote / nofilter / gold, at most 2 per question,
  equalised to the smallest arm, seed 1234). Training: 100 SFT steps (batch 32; LR schedule over 100 steps as
  before), seeds 42/43. Models: Qwen3-1.7B (A6000) and Qwen3-8B (RTX PRO 6000; results/exp2_qwen3-8b; its base
  L0 / L0-reppen1.1 evaluations copied from results/exp2/L0-qwen3-8b[-reppen1.1]). Qwen3-4B is not repeated (cost).
  Run names selfsft-vote__gsm8k-mt3k__exact__rp-<filter>__s{42,43}. Evaluation: TEST at step 100, default decoding
  and penalty 1.1 (eval-final), as before.
  Primary outcomes, same as before: F1 vote - swvote, F2 vote - nofilter, F3 gold - vote (mean_acc and maj@12,
  default decoding, paired bootstrap per seed, each model); plus G = gold - nofilter (does correctness matter at all).
  Predictions: G > 0 at this scale on at least one model (if correctness ever matters, it should with ~10x the
  training examples); F1, F2 > 0 if G > 0. If G ~ 0 on both models, the conclusion is that penalty-decoded
  self-SFT teaches form, not reasoning, at the scale this project can afford, and the write-up says so.
- 2026-11-14 ~23:45, round 2 of self-SFT (user asked to keep experimenting overnight; written before any round-1
  result of the large ablation exists). Question: does on-policy iteration (sample -> filter -> train, again from
  the improved model) beat base + penalty 1.1 (P1, never met so far), and does the filter start to matter once the
  model is better (in round 2 the model's own Swahili answers are more often finished and correct)?
  Method: for each large round-1 run selfsft-vote__gsm8k-mt3k__exact__rp-<f>__sN, run ..rp-<f>-r2__sN: sample
  its step-100 checkpoint with exactly the round-1 pool's questions, prompts, sampling (penalty 1.1) and seeds;
  keep with the same filter f (at most 2 per question); subsample (seed 1234) to the round-1 equalised size of
  that model (fewer if fewer kept, reported); train the round-1 adapter for 100 more SFT steps with a fresh
  optimizer and LR schedule. Arms: Qwen3-1.7B all four filters; Qwen3-8B vote, nofilter, gold (cost); seeds 42/43.
  Evaluation as before (TEST, step 100 of round 2, default and penalty-1.1 decoding).
  Outcomes: R1 = round 2 - round 1 (same filter, seed); P1 = round 2 - base + penalty 1.1 (default decoding and
  penalty decoding); F1/F2/F3/G as before within round 2. Predictions: R1 > 0 for vote and gold, ~0 for nofilter
  (iterating on unchecked answers should not keep improving reasoning); P1 still <= 0 with default decoding.
- 2026-11-15 ~11:30, round 3 of self-SFT on Qwen3-8B (user asked to test how far the English-vote advantage keeps
  growing; written after the round-2 results, before any round-3 run or pool exists). Known: Qwen3-8B round 2
  (commit 53c6b4d) gave the first non-null filter effect: F2 vote - nofilter +2.3 / +2.5 and G gold - nofilter
  +3.0 / +2.5 mean_acc (CIs exclude 0, both seeds), vote ~ gold; R1 +2.6..+4.3 for vote / gold, +1.1..+2.5 for
  nofilter; round-2 vote still -1.6 / -1.8 vs base + penalty 1.1 (n.s.). Qwen3-1.7B round 2: filter null.
  Method: identical to round 2, one round on: ..rp-<f>-r3__sN samples ..rp-<f>-r2__sN step 100 with the round-1
  pool's questions, prompts, sampling (penalty 1.1) and seeds; same filter, at most 2 per question; subsample (seed
  1234) to the round-1 equalised size (3166; fewer if fewer kept, reported); train the round-2 adapter 100 more SFT
  steps, fresh optimizer and LR schedule. Arms: vote, nofilter, gold; seeds 42/43; Qwen3-8B only (1.7B was null).
  Evaluation as before. Outcomes: F2(r3) = vote - nofilter and its change from round 2 (F2(r3) - F2(r2), descriptive,
  per seed); G(r3); F3(r3) = gold - vote; R2 = round 3 - round 2 per filter; P1(r3) = vote round 3 - base +
  penalty 1.1. Predictions: F2(r3) >= F2(r2) (the advantage keeps growing: nofilter compounds its own errors);
  F3(r3) ~ 0; R2 > 0 for vote, smaller than R1 (diminishing returns); P1(r3) for vote reaches ~0 or above.
  "The advantage keeps growing" is supported if F2(r3) > F2(r2) in both seeds with F2(r3) CIs excluding 0.
  If F2(r3) <= F2(r2), the effect is a one-step separation that saturates, and the write-up says so.
- 2026-11-15 ~15:45, post hoc check of the Qwen3-8B round-2 filter effect (after seeing round 2 and the round-3
  sampling pool, before any round-3 TEST result). Prompted by language drift: the whole-output English share rises
  from ~10% (round 1) to 16-22% (round 2), mostly English reasoning with a Swahili final answer, and usable
  Swahili samples in the next pool fall 15361 -> 13627 -> 8354. Recomputed per item: share of the 12 samples that are
  correct AND in Swahili (answer language; and whole-output language). Result (s42 / s43, paired bootstrap):
  F2 vote - nofilter +2.3 / +2.5 (any language) -> +1.4 / +1.5 (answer in Swahili, CIs include 0) -> +1.4 / +0.3
  (whole output in Swahili); G +3.0 / +2.5 -> +1.8 / +0.9 -> +1.8 / +0.2; F3 ~0 throughout. R1 (round 2 - round 1)
  for vote +3.5 / +2.6 -> +2.4 / +2.3 -> -0.3 / -2.0. Reading: about 40% of the round-2 vote advantage, and all of
  the round-2 iteration gain in fully-Swahili outputs, comes from more English in the output. Round 3 is reported on
  both metrics (any language, and correct with the whole output in Swahili).
- 2026-11-15 ~17:00, RL with verifiable rewards (user: "find something that works when the model is very bad at
  the language; gold as privileged information is fine"; start on Qwen3-1.7B, move to 4B if 1.7B is too small).
  Written before any run of this kind exists. Known: everything above, including the language drift of iterated
  self-SFT and the Swahili-only re-analysis of the 8B round-2 effect (no significant filter effect remains).
  Model choice (decided now by a rule computed on existing pools, before training): reward signal on the 3000
  GSM8K-MT questions, 8 penalty-1.1 samples per question: Qwen3-1.7B 5.3% of samples correct and Swahili, only 17%
  of questions with mixed outcomes (0 < correct < 8); Qwen3-8B 30.6% / 60%. 1.7B is too sparse for group-relative
  RL, so the experiment runs on Qwen3-4B (between the two; base TEST mean_acc 0.144).
  Method (votedistill/exp2/grpo.py): on-policy GRPO, one optimizer step per batch (ratio 1, no clipping, no KL),
  advantage = reward - group mean (no std division), loss normalised by a constant (rollouts x 2048; Dr. GRPO).
  8 questions x 8 rollouts per step, 200 steps (1600 questions, one pass), student Swahili prompt (COPSD style,
  thinking), T 1.0, top-p 1.0, no repetition penalty, 2048 tokens; LoRA r 64 / alpha 128 as before, lr 1e-5
  constant, AdamW, grad clip 1.0; checkpoints every 25 steps. Run names grpo__gsm8k-mt3k__exact__<reward>__s{42,43}.
  Rewards: gold (correct answer, any language; ceiling), goldsw (correct AND whole output Swahili by
  copsd.evaluate.language_of; the main arm), and later, once Qwen3-4B's English consensus on gsm8k-mt3k exists,
  votesw (answer = own English majority vote AND whole output Swahili; gold-free) and goldswv (goldsw + 0.5 x votesw).
  Evaluation (selection-free): TEST at step 200, default decoding and penalty 1.1 (eval-final). Both metrics are
  primary from now on: mean_acc (any language) and Swahili accuracy = share of the 12 samples that are correct AND
  whose whole output is Swahili; maj@12 and pass@12 secondary.
  Primary contrasts (paired bootstrap, per seed): goldsw - base + penalty 1.1 (Swahili accuracy; does anything
  beat the decoding baseline on Swahili?), gold - base + penalty 1.1 (mean_acc), goldsw - gold (Swahili accuracy
  and mean_acc: cost/benefit of the language reward). Predictions: gold raises mean_acc above base + penalty but
  drifts toward English (Cross-lingual Collapse, arXiv 2506.05850); goldsw keeps Swahili >= 0.9 and beats base +
  penalty on Swahili accuracy; goldsw - gold < 0 on mean_acc by a few points. "Something works" = goldsw beats base
  + penalty 1.1 on Swahili accuracy with the CI excluding 0 in both seeds.

## 2026-11-15 ~18:45 — GRPO amendment: higher learning-rate arm (decided before any GRPO evaluation)

Observed (training log only, `goldsw` s42 at lr 1e-5, steps 1–26): batch reward flat at about 0.17
(0.180 / 0.172 / 0.167 over steps 1–10 / 11–20 / 21–26), whole-output Swahili share 0.95 → 0.90, about 3 of 8
questions per step carrying signal. With Adam the step size is set by the learning rate, not by the loss
normaliser, and 1e-5 is at the low end for LoRA RL (LoRA's best learning rate is typically about 10× full fine-tuning's).

Added arm: `grpo__gsm8k-mt3k__exact__goldsw-lr5e-5__s42`, identical except learning rate 5e-5 (variant suffix
`-lr<value>`; plain names keep 1e-5). Rule fixed now: if the lr-1e-5 `goldsw` run's mean reward over steps 41–50
is not above its steps 1–10 mean (0.180), the lr-1e-5 run is stopped and the remaining arms (gold, s43, votesw,
goldswv) move to the learning rate that learns; the lr-1e-5 checkpoints that exist are still evaluated and reported.
Both learning rates are reported; the success criterion is unchanged and is judged on the arm(s) that complete.

### ~19:05 — step-50 rule applied
`goldsw` lr 1e-5 s42: steps 41–50 mean reward 0.141 vs steps 1–10 0.180 (0.172 / 0.173 / 0.144 in between) →
stopped at step 51. Its step-50 checkpoint is evaluated (TEST, default and penalty-1.1 decoding) as
`EXP2_FINAL_STEP=50`. The other lr-1e-5 arms (gold s42, gold s43, goldsw s43) are held, not yet moved: they move to
lr 5e-5 only if the lr-5e-5 run learns by the same rule (steps 41–50 mean reward above its steps 1–10 mean).

### ~19:50 — lr 5e-5 passes the step-50 rule; remaining arms moved to lr 5e-5
`goldsw` lr 5e-5 s42: steps 41–50 mean reward 0.208 vs steps 1–10 0.167 → passes. (Both learning rates use the same
seed-42 question schedule, so steps 41–50 are the same questions: 0.208 at 5e-5 vs 0.141 at 1e-5.) The held lr-1e-5
arms are cancelled and resubmitted as `gold-lr5e-5` s42, `gold-lr5e-5` s43 and `goldsw-lr5e-5` s43. Success criterion
unchanged, judged on the lr-5e-5 arms.

## 2026-11-16 ~00:00 — GRPO amendment: larger batch (decided before any GRPO test evaluation)

Observed (training log only, `goldsw` lr 5e-5 s42, 200 steps): batch reward about 0.19 over steps 1–75, then
0.11–0.16; Swahili share 0.95 → 0.99; steps 151–175 unstable (finished 0.67, length 1370). Only about 2.5–3 of the
8 questions per step had mixed rewards, so each update came from about 20 informative samples.

Added arm: `grpo__gsm8k-mt3k__exact__goldsw-lr5e-5-q32-steps150__s42` (and s43): 32 questions per step (about 10
informative per update), 150 steps (4800 question visits, about 1.6 passes over the 3000 questions), lr 5e-5;
everything else unchanged. Variant suffixes `-q<n>` and `-steps<n>`; plain names keep their earlier settings.
Evaluated like the other arms (TEST of step 150, default and penalty-1.1 decoding). Success criterion unchanged.

## 2026-11-16 ~00:30 — GRPO amendment: the `goldsw` reward was hacked; hack-resistant reward `goldswr`

Result (TEST, `goldsw` lr 5e-5 s42, step 200; paired bootstrap over items, 95% CI):
- default decoding: mean_acc 12.5 vs base 14.4 (−1.9 [−5.0, +1.2]); majority 14.5 vs 26.5.
- penalty 1.1: mean_acc 13.6 vs base+penalty 23.2 (−9.6 [−13.0, −6.5]); Swahili accuracy 12.8 vs 18.0 (−5.1 [−8.2, −2.2]).
- Reward hacking: the policy passes `language_of` (Swahili vs English function-word COUNTS) by repeating one Swahili
  function word: "jibu" is 51% of all words in its test outputs, surrounded by pseudo-words ("toto", "totali",
  "soali"). Median distinct Swahili function words per correct output: 3 (base 12, base+penalty 20).

Change: reward `goldswr` = correct AND `robust_sw` (at least 8 DISTINCT Swahili function words, more distinct Swahili
than English ones, and no word above 35% of all words). On existing TEST outputs it keeps 92% / 91% of base /
base+penalty `goldsw` successes and 0% of the hacked run's. Runs: `goldswr-lr5e-5-q32-steps150` s42 and s43.
The q32 `goldsw` runs (0 steps logged) and the queued `goldsw-lr5e-5` s43 are cancelled. `gold-lr5e-5` s42/s43
(language-free reward, cannot hack the check) stay as the control.
Evaluation: Swahili accuracy is reported with BOTH `language_of` and `robust_sw`; for GRPO arms the `robust_sw`
version is primary, since `language_of` is the quantity that was gamed.

### 2026-11-16 ~08:50 — goldswr s42 training finished; second hack suspected; exploratory step-50 evaluation
Training log, 25-step blocks: correct 0.197 / 0.242 / 0.216 / 0.167 / 0.178 / 0.207; language_of Swahili share
0.92 / 0.99 / 0.99 / 0.87 / 0.95 / 0.57. In the last block the reward (correct AND robust_sw, 0.165) exceeds correct AND
language_of-Swahili (0.145), so robust_sw accepts outputs language_of calls English: suspected code-switching (English
text with at least 8 distinct Swahili function words). The preregistered evaluation stays TEST of step 150. Added,
EXPLORATORY and chosen after seeing the training log: TEST of step 50 (training-log peak), job 11173016.

## 2026-11-16 ~10:30 — NEW EXPERIMENT (replaces the GRPO arms above): self-play transfer with a privileged English reference

The earlier GRPO arms are cancelled (user decision). Reason: two reward hacks of word-list language checks, and
no accuracy gain. The design follows SP3F (Sutawika, Swamy, Wu, Neubig, ACL 2026, "Gained in Translation"): RL with
gold-answer + language-fidelity rewards plus a judge that sees an English reference as privileged information. The
change that makes it test THIS project's claim: in the gold-free arms the privileged reference is the model's OWN
English solution (majority vote of 12 English thinking-mode samples), not a gold one.

Arms (Qwen3-4B, LoRA r64, thinking mode, gsm8k-mt3k Swahili questions, 8 rollouts per question, 32 questions per
step, 300 steps, constant lr 5e-6, temperature 1.0, Dr. GRPO advantages, one update per batch, no KL):
- A `goldlid`:     gold-correct + lid_ok                                       (gold ceiling, answer only)
- B `goldlidref`:  gold-correct + lid_ok + ref_f1 vs the gold English GSM8K solution   (SP3F-like, gold privilege)
- C `votelid`:     equals own English vote + lid_ok      (vote-accepted questions only; gold-free)
- D `votelidref`:  equals own English vote + lid_ok + ref_f1 vs own English voted answer text  (THE PROPOSAL)
lid_ok = at least 70% of the prose is Swahili by lingua (all languages; calibrated: 88% of base TEST outputs pass, 9%
of the "jibu"-hacked outputs). ref_f1 = F1 of the number sets in the rollout and the reference (judge-free stand-in
for SP3F's pairwise judge; an LLM judge is a later step only if D or B shows something).
Deviations from SP3F: LoRA instead of full fine-tuning (lr 5e-6 ≈ 10× their 5e-7), no SFT stage (the
translated-reasoning SFT is outside supervision; the gold-free arms must not use it), 300 steps instead of 500, one
update per batch (so no PPO clipping), number overlap instead of an LLM judge. One seed (42) first; seed 43 after.

Primary metric: TEST (AfriMGSM swa) accuracy of outputs that pass lid_ok ("Swahili accuracy, LID"), step 300, default
decoding; also any-language mean_acc and the penalty-1.1 decoding, vs base and base+penalty, paired bootstrap.
Contrasts: D − C (does own English reasoning help beyond its answer), D − B and C − A (cost of no gold),
B − A (does the reference help with gold), each arm − base. Success for the proposal: D > base on Swahili accuracy
(LID) with the CI excluding 0. Rollout texts are saved every 10 steps and read for hacking at step 50.

### 2026-11-16 ~20:35 — amendment: 16 questions per step (before any result)
Arm D at 32 questions/step took about 6.5 min/step (3 steps run, then aborted and deleted): with the continuous
ref_f1 term every group carries signal, so all 256 rollouts are back-propagated, and 300 steps would take ~33 h.
All arms now use 16 questions per step (128 rollouts), 300 steps, lr 5e-6 (same number and size of updates; 16
informative groups per update, more than any earlier run): `<reward>-lr5e-6-q16-steps300`. Compute: D and C on the
interactive node's A6000 (one after the other), A and B on the shared preempt queue (they start whenever it allows;
moved to the interactive node if D finishes first). Everything else as in the ~10:30 entry.

### 2026-11-17 ~00:20 — exploratory step-150 DEV check of arm D (before any evaluation of it)
Step-50 training logs: language pass and finish rates rise, accuracy flat (0.13-0.20 among finished outputs); ~2/3 of
groups have all 8 rollouts wrong, so most of the signal is form (lid_ok, ref_f1). To decide early whether the method
learns reasoning, arm D's step-150 checkpoint is evaluated on DEV (50 items x 12 samples), default decoding and
penalty 1.1, into results/exp2_qwen3-4b/devcheck/ (training paused ~1 h, then resumed from step 150). Compared with
base and base+penalty on DEV (L0 / L0-reppen1.1 base_dev.jsonl). Reading, fixed now: "promising" = Swahili accuracy
(LID) under default decoding above base+penalty's, and above base with the paired CI excluding 0. DEV is small, so
this only steers effort (whether C, A, B and seed 43 are worth the GPU time); it changes nothing in the primary
analysis, and D still trains to step 300 regardless.

### 2026-11-17 ~03:40 — result of the step-150 DEV check (arm D)
DEV, 50 items x 12, Swahili accuracy (LID) / any-language mean_acc / LID pass / truncated:
base 12.5 / 14.0 / 89.2 / 26.5; base+penalty 13.5 / 23.0 / 66.0 / 5.2; D step 150 22.8 / 23.3 / 96.8 / 1.2;
D step 150 + penalty 23.2 / 24.2 / 92.2 / 0.8. D − base, Swahili accuracy +10.3 [+5.8, +15.2]; D − base+penalty
+9.3 [+4.7, +14.3] -> "promising" by the rule above. But any-language mean_acc only ties base+penalty (+0.3
[−4.0, +5.2]): so far D reaches the accuracy that penalty decoding reaches, while staying in Swahili, rather
than reasoning better. C, A and B proceed as planned.

### 2026-11-17 ~09:30 — TEST results, arms A and B (s42, step 300); compute note for C
TEST, 200 items x 12; Swahili accuracy (LID) / any-language mean_acc / LID pass / truncated:
base 11.9 / 14.4 / 85.8 / 31.0; base+penalty 14.8 / 23.2 / 63.2 / 6.6;
A goldlid 23.5 / 24.5 / 96.9 / 6.0; B goldlidref 26.1 / 27.6 / 96.0 / 1.7.
B − base+penalty: Swahili accuracy +11.2 [+8.3, +14.3], mean_acc +4.4 [+1.7, +7.1]. A − base+penalty: +8.7 [+6.3,
+11.2], mean_acc +1.3 [−1.1, +3.8]. B − A: +2.6 [+0.8, +4.5], mean_acc +3.1 [+1.3, +4.9]. Penalty decoding:
A+pen 24.9 / 25.9, B+pen 25.9 / 27.9.
Compute: preempt RTX PRO 6000 ran 300 steps in ~4 h (local A6000 ~13 h), so arm C moved from the interactive node to
preempt (train 11186698, eval 11186699); D finishes and is evaluated locally.

### 2026-11-17 ~12:45 — TEST result, arm D (votelidref, s42, step 300, default decoding)
Session loss: interactive job 11180064 ended 09:51 at step 288; D resumed from step-275 on babel-u9-32.
D: Swahili accuracy (LID) 25.2 / mean_acc 26.1 / LID pass 98.0 / truncated 2.1.
D − base: +13.4 [+10.4, +16.5] (preregistered success criterion met), mean_acc +11.7 [+8.8, +14.6].
D − base+penalty: +10.4 [+7.9, +13.0], mean_acc +2.8 [+0.4, +5.3]. D − B (gold): −0.8 [−2.7, +1.0], mean_acc −1.5
[−3.3, +0.2]. D − A: +1.8 [−0.1, +3.5]. Penalty decoding and arm C pending.
D, penalty 1.1 decoding: 25.7 / 27.0 / 96.3 / 0.7. D+pen − base+pen: +10.8 [+8.3, +13.5], mean_acc +3.8 [+1.4, +6.3];
D+pen − B+pen: −0.2 [−2.2, +1.7], mean_acc −0.9 [−2.9, +1.0].

### 2026-11-17 ~15:00 — TEST result, arm C (votelid, s42, step 300, default decoding)
C: Swahili accuracy (LID) 25.0 / mean_acc 25.6 / LID pass 98.1 / truncated 7.0.
C − base +13.1 [+10.2, +16.1]; C − base+penalty +10.1 [+7.7, +12.7], mean_acc +2.3 [+0.0, +4.7]; C − A +1.5
[−0.2, +3.1]. D − C: +0.3 [−1.3, +1.9], mean_acc +0.5 [−1.1, +2.1] — the own-English-solution reference adds
nothing measurable on top of the own-English-vote answer reward (unlike the gold reference: B − A +3.1 [+1.3, +4.9]),
though it lowers truncation (2.1 vs 7.0). C penalty decoding pending.

### 2026-11-17 ~15:30 — follow-up: two controls for "does the model's own ENGLISH ability teach it?" (before any result)
C and D gain ~+13 Swahili accuracy over base, but C's reward has two parts (agree with own English vote, lid_ok). Two
controls, same settings as C (vote-accepted questions, lr 5e-6, q16, 300 steps, s42, preempt RTX PRO 6000):
- E `lidonly`: reward = lid_ok only. Tests whether the gain is just staying in Swahili / finishing.
- F `selfvotelid`: reward = agrees with the group's own Swahili majority answer (TTRL-style, most common answer among
  the 8 finished samples, needs >= 2 votes) + lid_ok. Tests whether English is needed or any self-consistency works.
Primary: TEST Swahili accuracy (LID), default decoding, step 300; also mean_acc. Contrasts C − E and C − F, paired
bootstrap. Reading: English ability teaches = C > E and C > F, CIs excluding 0. If C ≈ F, self-consistency suffices;
if C ≈ E, the gain is form (language + finishing). Rollout texts read at step 50 for hacking (E may collapse to
short Swahili with no math).

### 2026-11-17 ~22:00 — follow-up batch (before any result): prior-work reward, offline vs online, transfer
Related work found 2026-11-17 (PASMR, arXiv 2601.17671; cross-lingual self-consistency, arXiv 2606.01464) already
rewards target-language answers by agreement with the model's own English answer, without a language reward.
Three additions, all s42, Qwen3-4B, gsm8k-mt3k:
- G `grpo__..__voteonly-lr5e-6-q16-steps300`: reward = agrees with own English vote only (no lid_ok), C's
  questions and settings. Prediction: any-language mean_acc up, Swahili accuracy (LID) below C. Contrast C − G.
- RFT `selfsft-vote__gsm8k-mt3k__exact__lidvote__s42`: C's reward applied OFFLINE. Base model samples 8 Swahili
  answers per question once (self-SFT generation: T 1.1, top-p 0.95, top-k 20, 2048 tokens); keep those agreeing
  with the English vote AND lid_ok (<= 2 per question); SFT 100 steps (COPSD optimizer, LoRA r64, lr 5e-6, 32/step).
  Contrast C − RFT: same signal, online vs offline.
- Transfer and forgetting: base, C and D (step 300) on AfriMGSM TEST in English (eng) and Hausa (hau), default
  decoding, any-language mean_acc, paired bootstrap vs base. Exploratory.
Evaluation as before (TEST, final checkpoint, default + penalty 1.1 decoding for G and RFT).

### 2026-11-17 ~22:40 — two new arms built on D (before any result)
Diagnosis of D (its rollouts): ref_f1 is mostly copying and correctness — the question's own numbers alone score
0.44 against the own English solution (30% of the reference's numbers are in the question), and rollouts with the
vote answer score 0.89 vs 0.63 without. About 2/3 of groups have no rollout matching the vote, so they carry no
answer signal. Two arms, settings as C/D (vote-accepted questions, lr 5e-6, q16, 300 steps, s42, preempt):
- H `votelidstep`: C + step_f1 = F1 between the numbers the rollout introduces (not in the Swahili question) and
  the own English solution's intermediate results (its numbers not in the question). Process credit that copying
  the question cannot earn and number spam lowers. Contrast H − C (does own English reasoning help when the credit
  targets intermediate steps?) and H − D.
- I `votelidrefanc`: D + self-translated anchors. For each group where no rollout matches the English vote, the
  current policy translates its own English solution into Swahili (non-thinking, greedy, <= 1536 tokens); the
  anchor = that translation as the thinking + "**Jibu:** \boxed{vote}". It joins the group as a 9th sample only if
  it keeps the vote answer, passes lid_ok and fits 2048 tokens; advantage over all 9; no importance weighting
  (one update per batch). Anchors tried/accepted are logged per step; texts of rejected anchors are saved.
  Contrast I − D (do self-translated demonstrations rescue all-wrong groups?).
Primary metric and evaluation as before. Rollout texts read at step 50 for hacking (I: is the policy learning to
copy translated solutions verbatim? H: number padding?).

### 2026-11-17 ~22:10 — TEST result, control E (lidonly, s42, step 300)
E: Swahili accuracy (LID) 9.4 / mean_acc 9.4 / LID pass 99.9 / truncated 11.8; penalty decoding 8.8 / 9.0.
C − E: +15.6 [+12.2, +19.2], mean_acc +16.2 [+12.7, +19.8]. E − base: −2.5 [−4.3, −0.7], mean_acc −5.0 [−6.9, −3.2].
Reading (as preregistered): the language reward alone does not produce C's gain; it lowers accuracy below the
untrained model. F (Swahili self-vote) pending.

### 2026-11-18 ~00:50 — TEST results: control F (selfvotelid) and English / Hausa transfer
F (Swahili self-vote + lid_ok): Swahili accuracy (LID) 17.8 / mean_acc 19.0 / truncated 0.7; penalty 18.2 / 19.5.
C − F: +7.2 [+4.6, +9.9], mean_acc +6.6 [+4.0, +9.3]. With C − E (+15.6) both preregistered conditions for "the
model's own English ability teaches" hold (C > E and C > F, CIs excluding 0).
AfriMGSM TEST mean_acc, default decoding, vs base (paired bootstrap): English base 94.9, D 95.5 (+0.6 [−0.1, +1.4]),
C 95.5 (+0.5 [−0.1, +1.3]) — no forgetting. Hausa (never trained) base 3.6, D 5.3 (+1.8 [+0.6, +3.0]), C 5.7
(+2.1 [+1.0, +3.4]) — small transfer.

### 2026-11-18 ~01:20 — follow-ups (before any result): longer training, and Swahili + Hausa
1. Longer training of the method (D). Training accuracy was still rising at step 300 (blocks of 50: 0.15, 0.16,
   0.20, 0.21, 0.22, 0.24). `grpo__gsm8k-mt3k__exact__votelidref-lr5e-6-q16-steps600__s42` continues D exactly:
   step-300 checkpoint (adapter, optimizer state) copied; constant LR and per-step sampling seeds, and the 600-step
   question order starts with the 300-step order (verified). TEST at steps 450 and 600 (default + penalty 1.1).
   Reading: D600 − D300 and D450 − D300 on Swahili accuracy (LID); descriptive (more steps chosen post hoc).
2. One English teacher for two languages (design entry to follow once the Hausa data and language check exist).

### 2026-11-18 ~11:40 — TEST results: G, offline RFT, H, and D at 450 / 600 steps (s42)
Swahili accuracy (LID) / mean_acc / LID pass, default decoding (paired bootstrap, 200 items):
- G `voteonly` (PASMR-style, no language term): 10.0 / 32.2 / 28.0. C − G: Swahili accuracy +15.0 [+11.5, +18.5],
  mean_acc −6.6 [−9.9, −3.4]. Without a language term the policy answers in English (72% of outputs): any-language
  accuracy rises, Swahili accuracy falls below base+penalty. The language check is what keeps the gain in Swahili.
- Offline RFT `selfsft-vote__gsm8k-mt3k__exact__lidvote` (C's reward as a filter, 100 SFT steps): 13.0 / 15.3 / 87.6
  (truncated 26.0). RFT − base +1.2 [−0.1, +2.5]; C − RFT +11.9 [+9.3, +14.7]. Same signal offline ≈ nothing: the
  on-policy delivery is what works.
- H `votelidstep`: 27.7 / 28.3 / 98.2. H − C +2.8 [+0.8, +4.8]; H − D +2.5 [+0.7, +4.3]. Credit on the own English
  solution's intermediate numbers helps where D's whole-reference F1 did not (D − C +0.3 n.s.).
- D continued: step 450 29.4 / 30.0; step 600 32.5 / 33.0 / 98.8. D600 − D300 +7.2 [+4.5, +10.0]; D600 − D450
  +3.1 [+1.1, +5.1]; D600 − base+pen +17.7 [+14.1, +21.2], mean_acc +9.7 [+6.7, +12.8]; D600 − B (gold, 300
  steps, unequal compute) +6.4 [+3.9, +9.0]. Still rising at 600.
- I `votelidrefanc`: the eval job was cancelled (its dependency was the crashed first attempt); resubmitted 11200188.

### 2026-11-18 ~11:40 — design (before training): Swahili + Zulu, one English teacher
Second language Zulu, not Hausa (lingua has no Hausa) and not Yoruba (NLLB writes numbers as words; only 155/3000
Yoruba translations pass the number QC vs 1131 Zulu). Language check calibration: lingua labels 16% of QC-passed
Zulu questions <70% Zulu, mostly as Xhosa; for Zulu, chunks labelled ZULU or XHOSA count (questions then pass 98.5%;
Swahili check unchanged). Base Qwen3-4B on AfriMGSM Zulu TEST: mean_acc 2.5, Zulu accuracy (LID) 2.2, LID pass 91.
Run `grpo__gsm8k-mt3k-zul__exact__votelidref-lr5e-6-q32-steps300__s42`: D's reward (vote_ok + lid_ok in the
question's language + ref_f1 vs the own English vote solution), vote-accepted questions of both languages (2752
Swahili + 1109 Zulu, same English vote per qid), uniform sampling, q32, 300 steps (≈6900 Swahili question draws ≈
D at ~430 steps). Evaluation: Swahili TEST (compare to D450 as the closest compute match, and to D300), Zulu TEST
(vs base, Zulu accuracy by LID), Hausa (unseen) and English (forgetting). Reading: Zulu − base > 0 with CI excluding
0 = the recipe works on a second, much weaker language; Swahili ≥ D450 − 2 = no interference.

### 2026-11-18 ~12:00 — main-conference plan (before any of these results)
Goal: turn the single-seed Qwen3-4B Swahili result into a paper. All settings as D (lr 5e-6, q16, 300 steps, LoRA
r64, Dr. GRPO) unless stated; primary metric Swahili accuracy (LID) on AfriMGSM TEST; paired bootstrap over items,
seeds averaged per item where a run has several seeds; Holm correction over the paper's main contrasts (listed below).
Wave 1 (existing code, launched now):
1. Seeds 43 and 44 for A goldlid, B goldlidref, C votelid, D votelidref, E lidonly, F selfvotelid, G voteonly,
   H votelidstep, and offline RFT (selfsft lidvote). Main claims are re-tested on 3 seeds.
2. Equal compute: B, G and H continued to 600 steps from their step-300 checkpoints (as D600). The claim "gold-free
   ≥ gold" is judged at equal steps (D600 vs B600); "language check needed" at G600 vs D600/C.
3. Model scale: Qwen3-1.7B and Qwen3-8B, s42, runs B, C, D, F, G (own English vote from each model's own consensus
   file). Prediction: D − base > 0 and C − G > 0 on Swahili accuracy for both sizes.
Wave 2 (code to be written, design entries before launch): more training languages (single-language runs, lingua-
supported: Zulu, Yoruba with number words allowed, Shona, Sotho); baselines (translate-test with NLLB, SFT on
NLLB-translated gold solutions, prompting "think in English, answer in Swahili", PASMR-style SFT warm-up + vote
reward); second test sets (MGSM Swahili, MSVAMP Swahili); language-check ablation (Swahili-vs-English detector,
word-list check, thresholds 0.5/0.9) with hacking rates; vote-corruption (10/20/40% of vote answers replaced by a
wrong answer); a non-Qwen model; a blinded native-speaker rating sheet of 100 outputs; full TEST curve of D600.
Main contrasts (Holm): D − base, D − base+pen (any-language), D600 − B600, C − G, C − E, C − F, C − RFT, H − D.

### 2026-11-18 ~12:30 — wave 2a design (before any result): language-check ablation, vote noise, more languages
All on Qwen3-4B, D's reward and settings (votelidref, lr 5e-6, q16, 300 steps), s42; evaluation metric unchanged
(Swahili accuracy by lingua over all languages ≥ 0.7), so a check the policy games shows up as low LID pass / low
Swahili accuracy. Reported per run: Swahili accuracy, any-language accuracy, LID pass, the share of training rollouts
that pass the training check but fail the evaluation check ("hack rate").
- Language check: `-lid0.5`, `-lid0.9` (threshold), `-detsw2` (lingua limited to Swahili vs English), `-detwl` (the
  word-list check robust_sw used by goldswr). Prediction: detsw2 and detwl have higher hack rates and lower Swahili
  accuracy than D; thresholds change little.
- Vote noise: `-cor0.1`, `-cor0.2`, `-cor0.4` — that fraction of vote-accepted questions (seed 1234) get the vote
  answer and own solution of another question with a different answer (vote accuracy 94.9% → 85.5/76.0/57.0% approx).
  Reading: Swahili accuracy as a function of vote accuracy; where it falls to C − (C − E)/2 is the usable limit.
- Single-language runs (no Swahili): `gsm8k-mt3k-<lang>only` for Zulu (QC'd 1109 vote-accepted), Yoruba, Shona, Sotho,
  each graded by the same English votes; lingua check in that language (Zulu also accepts Xhosa). Yoruba QC relaxed:
  NLLB writes numbers as words, so only digit-numbers absent from the English question fail (2710/3000 pass; risk: a
  mistranslated number makes the vote wrong for that question — noted, not filtered). Shona and Sotho translated now,
  LID calibrated on base outputs before training. Per language: D and G (no language check), s42; evaluated on that
  language's AfriMGSM TEST (Swahili-style LID accuracy), Swahili and English.

### 2026-11-18 ~14:10 — Shona and Sotho calibration (before training)
NLLB QC: Shona 1343/3000, Sotho 1313/3000. Base Qwen3-4B AfriMGSM TEST: Shona mean_acc 2.4 (LID pass 62.4), Sotho 2.3
(59.7). lingua passes 98.3% of QC'd Shona questions; Sotho only 85% (misses labelled Tswana), so for Sotho chunks
labelled SOTHO or TSWANA count (as Zulu/Xhosa). Runs `gsm8k-mt3k-{sna,sot}only` × {votelidref, voteonly}, s42, as
wave 2a. Also logged (descriptive): D TEST curve every 50 steps is monotone within noise (300: 25.2, 450: 29.4,
600: 32.5); MSVAMP Swahili (1000 items, 4 samples): D 62.3 vs base+pen 41.3 Swahili accuracy (+20.9 [+19.1, +22.8]),
any-language +6.7 [+5.0, +8.5]; B (gold) 59.6.

## 2026-11-18 15:30 — MSVAMP Swahili results (1000 items, maj-free mean of 4, s42)

| run | Swahili acc | any-language acc | LID pass |
|---|---|---|---|
| base + rep. penalty 1.1 | 41.3 | 55.8 | 74.9 |
| gold + gold solution (B), 300 | 59.6 | 60.7 | 98.5 |
| vote + Swahili check (C), 300 | 55.9 | 56.3 | 99.5 |
| vote, no Swahili check (G), 300 | 24.0 | 66.7 | 36.3 |
| our method (D), 300 | 62.3 | 62.5 | 99.5 |
| D + step credit (H), 300 | 59.6 | 59.7 | 99.6 |
| our method (D), 600 | 65.1 | 65.3 | 99.7 |

Paired bootstrap (items), Swahili acc: D − base+pen +20.9 [19.1, 22.8]; D600 − base+pen +23.8 [21.7, 26.1] (any-language +9.5 [7.4, 11.6]); C − G +31.9 [29.8, 33.9]; D − B +2.7 [1.0, 4.3]; D600 − D300 +2.9 [1.2, 4.5]; **H − D −2.7 [−4.2, −1.1]** — the step-credit gain on AfriMGSM (+2.5) does NOT replicate on MSVAMP; claim 3 (step credit) is downgraded to "mixed" pending seeds. G has the highest any-language accuracy (66.7) but answers mostly in English, as on AfriMGSM.

## 2026-11-18 ~23:30 — EXPLORATORY: why does the own-English-vote reward match gold? (logs/why_vote.py, CPU only)

- The labels are almost gold. English thinking-mode vote (Qwen3-4B, n=8): accepts 2783/2805 GSM8K-mt3k questions
  (99.2%) and equals gold on 96.6% of them; on the COPSD olympiad set it accepts 487/500, 89.9% equal gold. Selection
  is not the mechanism (B also trains 99.3% on vote-accepted questions).
- Same answer signal: share of groups where the answer reward varies is 32.7/32.5/32.0% (B) vs 32.8/31.9/32.0% (D)
  for steps 1–100/101–300/301–600; Swahili gold accuracy of rollouts is 16.8→28.7 (B) vs 17.4→28.4 (D).
- Wrong votes are resisted: on the 3.4% vote-wrong questions D rewards only 7–12% of rollouts (vs 18–29% on
  vote-right ones); gold accuracy there is 4–7%, i.e. these are hard questions.
- The own-solution reference is NOT a better shaping signal than the gold rationale: in mixed groups, the
  highest-ref_f1 rollout is gold-correct 78.7/82.6/85.4% (D) vs 80.1/86.1/88.0% (B).
- TEST step 300 (s42): A 23.5, B 26.1, C 25.0, D 25.2 Swahili acc — D ≈ B at 300; D > B appears at 600 (32.5 vs
  30.1) and on MSVAMP (+2.7 [1.0, 4.3]).
Reading: "self-vote beats gold" is the wrong claim. The defensible claim is that the model's English competence
(96.6% vote accuracy vs ~17% Swahili accuracy at step 1) is a near-gold label source, so gold answers, gold
rationales and translated SFT (SP3F's supervision) are replaceable; the Swahili check is what makes it work.
Implication for a round-2 vote: on GSM8K at most 3.4% of labels can change, so round 2 vs D600 is expected null.

## 2026-11-18 ~23:50 — PREREGISTERED: self-translated training questions (no external MT system)

User decisions tonight: (1) cancel ~39 non-essential jobs (1.7B, step-credit seeds/600, no-check 600, secondary-control
seeds, lid0.5, cor0.1, Yoruba/Shona/Sotho); kept: seeds 43/44 of B/C/D/G, 8B B/C/D/G, Zulu-only D/G, Swahili+Zulu,
lid0.9/detsw2/detwl, cor0.2/0.4. (2) Round-2 re-voting dropped: GSM8K votes are already 96.6% gold, and the vote errors
on harder data sit on olympiad problems needing 4k–9k+ tokens (COPSD: 88.2% maj-correct; errors concentrated at median
length ≥ 3k tokens) against our 2,048-token rollout cap.

Design: Qwen3-4B base (non-thinking, greedy) translates the same 3000 gsm8k-mt3k English questions into Swahili
(translate.self_translate; prompt in its SELF_PROMPT). QC = the NLLB QC (numbers, length ratio, loops) + lid_fraction
>= 0.7. Train our method D (`grpo__gsm8k-st3k__exact__votelidref-lr5e-6-q16-steps300__s42`) on the QC-passing,
vote-accepted questions, everything else identical to D300 (same English votes, same hyperparameters, s42). Evaluate
TEST step 300, default decoding.
Primary contrast: D(self-translated) − D(NLLB), Swahili acc (LID) on AfriMGSM TEST, paired bootstrap; also vs base+pen.
Claim if the CI of D(self) − base+pen excludes 0 and D(self) − D(NLLB) CI includes 0 or is positive: the method needs
only unlabeled English questions and the model itself (no gold answers, no gold rationales, no MT system, no judge,
no SFT stage) — the separation from SP3F. Report translation QC pass rate vs NLLB (2805/3000).

## 2026-11-19 — PREREGISTERED (Person C): SDRRL baseline, translated self-distillation SFT (before any SDRRL run)

Purpose: the supervised, offline baseline of the proposal (SDRRL, Zhang et al. 2024) and the main-conference plan's
"SFT on NLLB-translated solutions" slot, on the same questions and the same English votes as our method (D).
Data: the 2783 vote-accepted gsm8k-mt3k questions (QC-passing NLLB Swahili question; Qwen3-4B English thinking-mode
vote, share >= 5/8; vote = gold on 2687, 96.6%). Reference per question = the shortest finished English sample that
agrees with the vote (thinking + final answer). NLLB-200-3.3B (beam 4) translates it sentence by sentence with math
masked; the translation is used only if all math survives, it reads as Swahili (function-word check) and its mean
sentence CometKiwi (wmt22-cometkiwi-da) is >= 0.8. SFT set per question: {English, Swahili} question x {English
reference, Swahili reference if accepted}; questions code-switched with FreeDict (p = 0.15 per dictionary word); plus
200 MAFAND-MT sentence pairs as translation and completion instructions. No gold answers, gold rationales or judge.
Training: Qwen3-4B, LoRA r64 / alpha 128 on all projections (as every run), cross-entropy on the assistant turn, AdamW
lr 5e-5, linear schedule with 10% warmup, batch 32, 4 epochs, examples over 4096 tokens dropped, s42
(`sdrrl__gsm8k-mt3k__exact__s42`; seeds 43/44 only if s42 is informative). Compute is not matched to D: SDRRL's
recipe sets the step count (~1300 steps of SFT vs 300 RL steps); both are reported in the write-up.
Evaluation as every Qwen3-4B run: AfriMGSM TEST (200 x 12), final checkpoint only, default decoding and repetition
penalty 1.1; primary metric Swahili accuracy (LID >= 0.7, lingua over all languages), also any-language mean_acc;
paired bootstrap over items (logs/sp3f_compare.py). Reported with it: translation acceptance rate and CometKiwi
distribution (build_report.txt), share of TEST outputs that think in English.
Contrasts: SDRRL − base+pen (does translated SFT beat penalty decoding?); D − SDRRL (on-policy RL with the model's
own votes vs the MT-based SFT recipe, same votes); C − SDRRL; SDRRL − RFT (two offline SFTs: own Swahili samples vs
translated English traces).
Reading: D − SDRRL with the CI excluding 0 in D's favour = the method beats the standard translate-and-fine-tune
baseline without needing an MT system for the solutions. SDRRL >= D = the write-up must state what RL adds over
translated SFT. Note: the tgt_en subset trains Swahili questions -> English answers, so SDRRL may lose Swahili accuracy
(LID) while gaining any-language accuracy; both are reported and the primary metric stays Swahili accuracy.
Prediction: none recorded. Person C chose (2026-11-19, before any SDRRL training or evaluation) to run the paper's
design as specified without a directional prediction; the contrasts and reading rule above are fixed.

## 2026-11-21 — EXPLORATORY (Person C): SDRRL warm start, then our method's RL (chosen after seeing SDRRL s42)

SDRRL s42 (TEST, default decoding): Swahili accuracy (LID) 48.8 vs D 25.2 (D − SDRRL −23.6 [−29.0, −18.1]); of its
finished Swahili outputs 78.6% are correct (D 26.2%); 34.5% of its outputs hit the 4096-token limit (long Swahili
solutions, 1.3% loops). Question: does our method's RL add anything on top of translated SFT?
Run `grpo__gsm8k-mt3k__exact__votelidref-lr5e-6-q16-steps300-initsdrrl__s42`: D exactly (votelidref, lr 5e-6, q16,
300 steps, 2048-token rollouts, fresh AdamW, s42), except that the LoRA adapter starts from SDRRL s42's final
checkpoint (step 1108) and step 1 samples from it. Known before training: under the 2048-token rollout cap SDRRL
finishes only 35.7% of TEST samples (median finished length 1962 tokens vs D's 1004), so the answer reward is 0 for
most early rollouts and the RL will push towards shorter outputs; the cap is kept to change one thing only.
Evaluation as every Qwen3-4B run (TEST, final checkpoint, default + penalty 1.1). Contrasts: SDRRL→D − SDRRL (what RL
adds on top), SDRRL→D − D (what the warm start adds), both on Swahili accuracy (LID) and any-language accuracy, with the
finish / Swahili / correct-when-finished breakdown. Descriptive: one seed, chosen post hoc; no prediction recorded.
## 2026-11-19 03:50 — self-translation run STOPPED (before any evaluation)
Qwen3-4B's own Swahili translations fail QC on 1954/3000 questions (loops 1662, length 1429, numbers 1144, LID 276;
reasons overlap), and a manual read of QC-passing ones shows changed meaning ("twice" -> "kumi" (ten), "three times
more" -> "tano" (five)), so the English vote no longer answers the Swahili question. The training run (step 75) and
its eval were cancelled; no TEST result exists. Finding: at 4B the model cannot replace the MT system, so NLLB stays
an outside component (stated as a caveat).

## 2026-11-19 03:50 — wave-2 ablation results (TEST step 300, s42, Swahili acc LID / any-language; D = 25.2 / 26.1)
lid threshold 0.9: 24.2 / 24.2 · Swahili-vs-English-only detector (detsw2): 23.6 / 29.6 · word-list detector (detwl):
24.3 / 29.0 · 40% of votes replaced by another question's vote (cor0.4): 23.6 / 24.4. 8B gold answer + gold solution:
20.2 -> 49.8 / 52.7. Seed 44: goldlid 25.5, lidonly 5.0. CIs to be computed with the seed analysis.

## 2026-11-19 ~12:30 — seed, 8B, Zulu and cor0.2 results (TEST step 300; Swahili acc LID / any-language)
4B, three seeds (s42/s43/s44; mean):
B gold 26.1/27.5/26.5 = 26.7 (any 28.3) · C votelid 25.0/24.7/23.4 = 24.4 (25.2) · D votelidref (ours)
25.2/26.2/25.0 = 25.5 (26.6) · G voteonly 10.0/5.0/6.5 = 7.2 (33.2).
Paired item bootstrap on the 3-seed item means (5000 resamples, unadjusted 95%):
D − B −1.2 [−2.5, +0.2] · D − C +1.2 [−0.0, +2.4] · D − G +18.4 [+15.0, +21.9].
Reading: at 300 steps the gold-free method is within ~1 point of gold answers + gold rationales (CI includes 0);
the single-seed D600 > B600 (+2.4 [−0.3, +5.1]) is not evidence that it beats gold. Claim is "matches gold".
The language check is the robust effect (+18, all seeds). The reference term (D vs C) is marginal.
Qwen3-8B (s42): base 20.2/28.5 · B 49.8/52.7 · D 47.6/52.1 · F selfvotelid 41.2/43.2 · G 14.5/60.7 · C pending.
Same ordering as 4B (B ≳ D > F; G best any-language but drifts to English).
cor0.2 (20% of votes replaced): 25.7/26.7, = D.
Zulu (AfriMGSM zul TEST, LID=Zulu): base 2.2 · Zulu-only D 6.0 · Zulu-only G 6.0/6.5 · Swahili+Zulu D 6.0. Negative:
Qwen3-4B cannot produce Zulu math, so no reward helps; a stated limit (method needs some base competence).
D learning curve (s42, TEST): 50 18.5 · 100 22.6 · 200 24.8 · 300 25.2 · 400 26.3 · 500 32.1 · 600 32.5;
the same model in English scores 94.9 on these questions, so the Swahili ceiling is far above 32.5.

## 2026-11-19 ~13:30 — PREREGISTERED: where does the gain stop? D and B continued to 1200 steps (s42)
Motivation: D's TEST curve (s42) 25.2 @300 → 32.1 @500 → 32.5 @600; the same model scores 94.9 on these questions in
English, so the Swahili ceiling is far away. Training is descriptive (step count chosen after seeing the curve).
Runs: `grpo__gsm8k-mt3k__exact__{votelidref,goldlidref}-lr5e-6-q16-steps1200__s42`, exact continuations of the
600-step runs: step-600 adapter + optimizer/RNG state copied, constant LR, the 1200-step question order starts with
the 600-step order (verified). Note: 600 steps ≈ 3.4 passes over the ~2.8k questions, 1200 ≈ 6.9.
Evaluation: TEST every 100 steps (700…1200) for both, default decoding (+ penalty 1.1 via eval-final), and B600's
saved steps 350/400/450/500/550 so B and D curves are paired at every 50 steps from 300 to 600.
Readings (Swahili acc LID, paired bootstrap): D1200 − D600 (does it keep improving), D1200 − B1200 (does gold-free
keep pace with gold at the end), and the shape of both curves. Overfitting check: training reward vs TEST trend.
"Plateau" = last three evals within ±1.5 points. Single seed; no claim beyond description.

## 2026-11-22 — PREREGISTERED (Person C): PASMR baseline (before any PASMR training beyond a smoke test)

PASMR (Zhao et al. 2026, "Align to the Pivot", arXiv 2601.17671): the published method that rewards a target-language
answer for agreeing with the model's own English answer; D's novelty is argued against it. Arm G is its reward alone;
this is the full method, adapted to Experiment 2 (code: votedistill/pasmr; authors' code github.com/Rover912/PASMR).
Data: the 2,805 QC-passing gsm8k-mt3k questions split in disjoint halves (seed 1234: SFT 1,402 / RL 1,403), as the
paper splits SFT and RL data. Stage 1 PAM (SFT): Swahili question -> "<translation_start> English question
<translation_end>" + Swahili solution, inside the thinking after the Swahili think prefix (the evaluation prompt is
fixed); the English question is the GSM8K original, the Swahili solution SDRRL's NLLB translation of the model's own
voted English solution (CometKiwi >= 0.8): 774 examples (709 within 4096 tokens). Label-free: vote agreement replaces
the paper's answer-correctness filter; NLLB replaces their Qwen2.5-32B translator. SFT recipe = SDRRL's (LoRA r64,
lr 5e-5, batch 32, 4 epochs = 92 steps; the authors publish none). Stage 2 SRL: from PAM, 128 RL-half prompts x 1
sample per step (the authors' n_samples_per_prompt 1, train batch 128), 300 steps (= D's 38,400 rollouts), Swahili
rollouts T 1.0 / top-p 1.0 / 2048 tokens; the pivot English question is answered online by the current policy
(thinking, T 1.0, 4096 tokens); reward 1 if the answers agree, 0.1 if not, 0 on a format error (no pivot, no finished
boxed Swahili answer); REINFORCE++: batch-normalised reward, per-token KL penalty 0.01 to PAM, gamma 1.0, advantages
whitened over the batch's tokens, LoRA lr 5e-6 (authors 5e-7 full fine-tuning), one update per batch. No language
check in the reward (as the paper). Deviations from the paper, all decided before training: gamma 1.0 (0.99^L leaves
early tokens of 1-2k-token thinking outputs no reward), boxed answers instead of '###', thinking mode, LoRA, Swahili
only, NLLB, the lr and token limits above.
Evaluation as every Qwen3-4B run: TEST final checkpoint, default + penalty 1.1, Swahili accuracy (LID >= 0.7) and
any-language accuracy, paired bootstrap; PAM-only (the paper's "wo. SRL") evaluated too. Logged per step: pivot rate,
format errors, agreement, English-answer finish rate, KL.
Contrasts: D − PASMR (our method vs the published method on the same signal), PASMR − G (the full method vs its reward
alone), PASMR − PAM (what SRL adds), SDRRL − PASMR, PASMR − base and − base+pen. Known risk, from Szu-Ju's reading
study: Qwen3-4B's own English translations of Swahili questions are mediocre (chrF++ 46.5) and solving from them is no
better than from Swahili, so the self-generated pivot, and with it the reward, may be noisy.
Prediction: none recorded. One seed (42) first.

### 2026-11-24 — PASMR amendment: token caps fixed by a rule on the real PAM checkpoint (before SRL training)
A length check with the 40-step smoke PAM (s1, 64 RL-half questions, T 1.0, 8192-token cap) found Swahili answers with
median 5,866 tokens (8% within 2048, 30% within 4096) and pivot English answers with median 2,596 (78% within 4096):
under the preregistered 2048-token Swahili cap nearly every SRL rollout would be a format error (reward 0), a limit the
authors' short non-thinking outputs never met. Rule, fixed now, applied to the real PAM s42 checkpoint (same check,
logs/pasmr_lendiag.py) before any SRL training: Swahili rollout cap = 2048 (D's) if >= 50% of its Swahili answers finish
within 2048 tokens, else 4096 (the evaluation limit); English pivot cap = 4096 if >= 80% of its English answers finish
within 4096, else 8192. The chosen caps are recorded in the SRL run's config.json.

### 2026-11-24 — PREREGISTERED (Person C): PAM -> D's RL, the controlled PASMR comparison (before any RL from PAM)
Both RL stages start from the same PAM s42 checkpoint, so PASMR's RL and our RL differ only in the RL stage. Run
`grpo__gsm8k-mt3k__exact__votelidref-lr5e-6-q16-steps300-initpasmrpam[-len<N>]-rlhalf__s42`: D exactly (votelidref
reward with the English vote and the Swahili check, Dr. GRPO, groups of 8, 16 questions x 8 x 300 steps = 38,400
rollouts = PASMR's budget, lr 5e-6, fresh AdamW), started from PAM's LoRA, on the vote-accepted questions of the PASMR
RL half only (PAM never trained on them), with the same Swahili rollout cap as the PASMR SRL run (set by the rule of the
token-cap amendment above; -len<N> when it is not 2048). Differences that remain belong to the methods: English signal
(fixed vote on the original English question vs online answer to the model's own pivot), the Swahili check (D only),
group baseline vs batch-normalised REINFORCE++.
Primary contrast: (PAM -> D's RL) − PASMR on Swahili accuracy (LID), paired bootstrap; also any-language accuracy, and
each − PAM. Evaluation as every run. Prediction (Person C, 2026-11-24, before either RL run starts): (PAM -> D's RL) − PASMR > 0 on Swahili accuracy
(LID), with the 95% CI excluding 0; on any-language accuracy the two are within ±5 points. Reasons: PASMR's reward
has no language check (arm G, its reward alone, drifted to 72% English answers), and its English answer comes from
the model's own pivot translation rather than the original English question (the vote is 96.6% correct).

### 2026-11-25 — cap rule applied to the real PAM s42 checkpoint (before any SRL or PAM -> D's RL training)
PAM s42 (92 steps, 709 examples), 64 RL-half questions, T 1.0, 8192-token cap: Swahili answers finished 72%, median
5,722 tokens, 9% within 2048, 34% within 4096, pivot written 92%; English pivot answers median 2,398, 34% within 2048,
78% within 4096 (base model: 92%). By the rule: Swahili rollout cap 4096 (9% < 50% within 2048), English cap 8192
(78% < 80% within 4096). PASMR SRL runs with 4096 / 8192; PAM -> D's RL with -len4096
(`grpo__gsm8k-mt3k__exact__votelidref-lr5e-6-q16-steps300-initpasmrpam-len4096-rlhalf__s42`). Even at 4096 about two
thirds of PAM's Swahili answers are unfinished at the start, so both RL runs begin with mostly zero answer reward.
2026-11-20 00:04 — logistics only: D1200 runs from step 600 inside the interactive neulab-mini allocation 11217934
(A6000; ~187 s/step) while preempt job 11212778 is held; when the allocation ends, 11212778 is released and resumes from
the latest checkpoint. Hardware may differ across segments (A6000 / RTX PRO 6000); design unchanged.

## 2026-11-20 — PREREGISTERED: can the model judge its own Swahili answers? (offline test, before any RL)
Scope (advisor, 2026-11-20): half analysis (COPSD failure; does the model understand Swahili questions), half a gold-free
RL method that must be novel. Candidate novel piece: the model as its own privileged judge — SP3F's judge (GPT-4o-mini
+ gold English solution) replaced by Qwen3-4B + its own English voted solution. Step 1 tests the judge offline; RL
only if it passes. Decisions taken with the user, one by one:
- Questions: 200 vote-accepted gsm8k-mt3k training questions, random.Random(2026).sample (the RL judge works on training
  questions; D300 has seen them in training).
- Answers: 8 Swahili answers per question from each policy — untrained Qwen3-4B and D step 300
  (votelidref-lr5e-6-q16-steps300__s42) — sampled exactly like RL rollouts (student prompt, thinking mode, T 1.0,
  top-p 1.0, 2048 tokens). Labels from gold (never shown to the judge): correct = finished AND gold-correct AND lid_ok;
  wrong = finished AND wrong AND lid_ok. Unfinished answers: separate easy group only.
- Judge format: POINTWISE. Non-thinking chat prompt (English instructions): Swahili problem, [reference: own English
  voted solution, text after </think>], one answer; "Are the reasoning and the final answer correct? Reply with one
  word: Yes or No." Score = P(Yes)/(P(Yes)+P(No)) from the first generated token (one forward pass, temperature 0).
  Pairwise judging was considered and dropped (cost; user decision).
- Pairs (SP3F Table 3 analogues; up to 4 per type per question and policy, seeded):
  P1 correct vs wrong (real answers)  — the go-rule pair type;
  P2 correct vs wrong-reasoning-with-gold-number (a wrong answer whose final number is replaced by gold);
  P3 correct-reasoning-with-wrong-number (a correct answer whose final number is replaced by a wrong answer's) vs that
     same wrong answer (both end in the same number; only the reasoning differs);
  P0 correct vs unfinished (easy group, reported separately).
  Splice: replace the \boxed{} content after </think> only. (Amended before any judge score existed: replacing the
  old number everywhere after </think> also rewrote the solution's arithmetic, e.g. "68 - 4 = 220".)
  A pair is judged right if the better answer gets the higher score (tie = 0.5).
- Conditions (2×2×2): judge ∈ {untrained 4B, D300}; reference ∈ {own English solution, none};
  answer text ∈ {full (thinking + solution), final solution only}.
- Go rule (untrained 4B judge, own solution): P1 accuracy ≥ 65% AND P1 accuracy(with solution) − (without) has a
  question-clustered bootstrap 95% CI above 0, for full OR final-only input. RL uses the input with higher P1 accuracy
  (final-only if within 2 points). D300-as-judge results are analysis only (does Swahili RL make a better judge?).
- If the rule fails: no judge RL; report as a comprehension result. Not decided yet: in RL, frozen vs current-policy judge.
Code: votedistill/exp2/judge.py (sample / score / report). Output: results/exp2_qwen3-4b/judge/.

## 2026-11-20 ~14:40 — self-judge offline test: RESULTS (results/exp2_qwen3-4b/judge/report.txt)
Answers: base 223 correct / 884 wrong / 370 unfinished / 123 not Swahili; D300 413 / 1087 / 81 / 19 (of 1600 each).
Pairs: P1 495, P2 495, P3 495, P0 214. Pair accuracy, untrained 4B judge, with own English solution vs without:
- P1 correct vs wrong: full 99.0 vs 67.6 (+31.4 [+25.9, +37.2]); final-only 99.4 vs 69.1 (+30.3 [+24.3, +36.4]).
- P2 correct vs wrong-reasoning-with-gold-number: full 97.6 vs 98.4; final 93.3 vs 97.0.
- P3 correct-reasoning-with-wrong-number vs the wrong answer with that number: full 41.6 vs 7.3; final 57.4 vs 8.5.
- P0 correct vs unfinished: full 97.7 vs 99.1; final 59.8 vs 90.7.
- D300 as judge: within ~±5 of the untrained judge everywhere (e.g. P3 final 58.8, P1 99.4).
GO RULE: PASS (full 99.0%, final 99.4%; own-none CIs > 0); preregistered RL input = final.
Exploratory (not preregistered), base judge with own solution: P(Yes) for correct answers 0.91 (final) / 0.97 (full),
for wrong answers 0.003 / 0.11; 100% (final) / 75% (full) of wrong answers get P(Yes) < 0.01. Among the 439 wrong
answers, Spearman(P(Yes), intermediate-step F1 vs the GOLD rationale) = +0.12 for both inputs.
Reading: with its own English solution the judge checks whether the final answer matches the reference — the same
information vote_ok already gives — and is near chance (P3) at crediting correct reasoning that ends in a wrong number.
Without the reference it judges correctness at 68-72% (partial comprehension of Swahili solutions) and flags answers
whose box contradicts their own reasoning (P2 ~98%, P3 ~8%). In all-wrong groups (52-64% of RL groups) the judge gives
almost no spread, so a judge reward would mostly duplicate vote_ok. The go rule passed, but it was specified on P1,
which measures answer matching; judge RL is NOT launched pending a decision with the user.

## 2026-11-20 ~15:30 — PREREGISTERED: second judge test — can a self-judge rank WRONG answers?
Motivation: the yes/no judge with its own English solution only matches the final number (wrong answers P(Yes)
~0.003). The user wants the limit of self-judging tested. Same 200 questions, same sampled answers and pairs, plus a new
pair type. Judges (user choices; cheap one-forward-pass judges only):
- B reasoning-only likelihood: context = the policy's student prompt + the answer's thinking (text up to </think>;
  all of it if unfinished) + "</think>\n\n$\boxed{"; score = log P(own vote answer + "}") (prompt logprobs, no
  generation). Uses the vote, not the English solution text. Judges: untrained 4B, D300.
- D masked reference: the yes/no judge (PROMPT_REF) with the own English solution's \boxed{} answer and every
  standalone occurrence of the vote number replaced by "?". Judges: untrained 4B, D300; inputs full, final.
- Comparators scored on the same pairs (no GPU): the first test's yes/no judge, and number overlap ref_f1 vs the own
  English solution (D's current term, full text).
New pair type P4 wrong vs wrong: two real wrong answers (finished, Swahili, wrong) to the same question from the same
policy; "better" = higher intermediate-step F1 vs the GOLD rationale (step_f1, question numbers excluded; gold only
labels), pairs only if the F1 difference >= 0.25; up to 4 per question and policy (seed 11).
GO RULE 2 (per judge variant: B-base, B-d300, D-{base,d300}-{full,final}): P4 accuracy >= 60% with question-clustered
bootstrap 95% CI lower bound > 50%, AND P1 >= 90%. If several pass, the RL candidate is the one with the highest P4.
Six variants are tested, so a pass with CI lower bound in 50-52% is treated as weak. P3 (credits correct reasoning
with a wrong number) reported for all.

## 2026-11-20 ~15:15 — second judge test: RESULTS (results/exp2_qwen3-4b/judge/report2.txt)
Pairs: P1 495, P3 495, P4 137 (wrong vs wrong). Pair accuracy (question-clustered 95% CI):
- B reasoning-only likelihood: P1 87.3 / 87.9 (base / D300 judge), P3 88.1 / 87.3, P4 54.0 [45.0, 63.3] / 51.1 [40.4, 61.8].
- D masked reference: P1 83.2-91.3, P3 13.9-18.8, P4 52.9-61.3 (best D-base-final 61.3 [49.6, 72.5]).
- Comparators: yes/no judge P4 53.3-59.9; number overlap (D's current term) P1 86.0, P3 83.5, P4 90.9 [85.5, 95.5].
GO RULE 2: no variant passes (no P4 CI above 50%). No judge RL.
Caveat: the P4 label (intermediate-number F1 vs the gold rationale) is itself a number-overlap measure, so number
overlap's 90.9% is partly by construction; P4 cannot show that a judge is worse than number overlap at real partial
correctness, only that neither self-judge tracks this proxy. Reading: the model, used as its own judge, recognises
correct answers (B credits correct reasoning even when the written number is wrong: P3 88%; the yes/no judge matches
final answers: P1 99%), but no cheap self-judge ranks wrong answers above chance. Masking the reference's final number
makes the judge reward answers whose box agrees with their own reasoning (P3 14-19%), not reasoning quality.

## 2026-11-20 ~15:40 — PREREGISTERED: third judge test — stronger self-judges, independent wrong-vs-wrong labels
User choices: judges A, C, E, F (below); wrong-vs-wrong labels from Qwen3-8B (thinking) with the gold solution, used
ONLY to label evaluation pairs. Same 200 questions and sampled answers. All judges: untrained Qwen3-4B (D300 was within
~±5 of it in both earlier tests), own English voted solution as reference, final solution only (median ~100 words;
cheaper; the yes/no judge was no worse on it).
- A graded: non-thinking; "how much of the reasoning is correct, 0 (nothing) to 9 (fully correct)? one digit";
  score = expected digit from the first token's top-20 logprobs.
- C pairwise: non-thinking; "which answer is closer to a fully correct solution? A or B"; P(A) normalised; both
  orders; preference for the better answer = mean of P(better) over the two orders; right if > 0.5.
- E translate-then-judge: the 4B translates the final solution into English (non-thinking, greedy, <= 1024 tokens),
  then judge A's graded prompt on the English translation (same reference).
- F thinking judge: judge A's question in thinking mode (T 0.6, top-p 0.95, top-k 20, <= 3072 new tokens), ending
  "Score: k"; score = expected digit at the token after the last "Score:" (top-20 logprobs).
Labels P5 (wrong vs wrong): up to 3 random pairs of real wrong answers per question and policy (seed 13). Qwen3-8B,
thinking mode (T 0.6, top-p 0.95, top-k 20, <= 6144 tokens), sees the Swahili problem, the GOLD English solution and
both final solutions, and answers "Verdict: A/B" = more correct reasoning before the first mistake. Both orders; a pair
is kept only if both orders agree (agreement rate reported).
Evaluated: P1, P3, P4 (gold-number label), P5 (8B label). Comparators on the same pairs: number overlap, yes/no-final,
B, D-final. GO RULE 3 (A, C, E, F): P5 accuracy >= 60% with question-clustered 95% CI lower bound > 50%, AND P1 >= 90%.
Four variants tested; a pass with CI lower bound < 52% is weak. RL cost noted: E and F need generation per answer.

## 2026-11-20 ~19:30 — third judge test: RESULTS (results/exp2_qwen3-4b/judge/report3.txt)
P5 labels: Qwen3-8B (thinking, gold solution), 285 wrong-vs-wrong candidates, both verdicts parsed 281, agreed 189.
Untrained 4B judge, own English solution, final solution only. Pair accuracy [question-clustered 95% CI]:
           P1 correct-vs-wrong   P3 correct reasoning+wrong number   P5 wrong-vs-wrong (8B label)
A graded   97.8                  74.1                                57.7 [50.5, 65.2]
C pairwise 99.6                  55.4                                70.9 [64.1, 77.7]
E transl.  94.9                  80.8                                62.4 [54.0, 70.7]
F thinking 95.4                  88.5                                60.7 [53.2, 68.1]  (1.7% unparsed scores)
yes/no 64.6, B 50.3, D-masked 63.0, number overlap 70.1 [64.2, 75.8] (15% ties) on P5.
GO RULE 3: C PASS (70.9, lo 64.1); E PASS (62.4, lo 54.0); F PASS (60.7, lo 53.2); A fails. RL candidate: C.
Exploratory: C − number overlap on P5 = +0.8 [−7.1, +8.9] (no difference); the two agree on only 61% of untied pairs,
and at least one is right on 91% — complementary signals. C has a strong position bias (P("A") 0.58 when the better
answer is first, 0.12 when second), removed by averaging both orders. Thinking (F) and translation (E) make the judge
credit correct reasoning with a wrong number (P3 88.5 / 80.8 vs 55-57 for one-pass judges) but rank wrong answers no
better than pairwise.

## 2026-11-20 ~19:50 — PREREGISTERED: fourth judge test — listwise multiple choice (user choice)
Judge LW: untrained 4B, own English solution, final solutions only, non-thinking. For each (policy, question), the items
in any P1/P3/P5 pair of that group are put into random lists of 4 (A-D; fewer if the group has < 4 items) so each item
appears ~3 times at random positions (seed 17); prompt = test 3's header + the answers + "Which answer is closest to a
fully correct solution? Reply with one letter." Item score = mean over its appearances of P(its letter) x list size
(1 = chance), letters renormalised over the list's letters from the first token's top-20 logprobs.
Same pairs and 8B labels. GO RULE 4: P5 >= 60% with CI lower bound > 50%, AND P1 >= 90%. Replacement rule: if LW passes
and LW − C on P5 >= −3 points (point estimate), LW replaces C as the RL candidate (~10x fewer judge passes).

## 2026-11-20 ~19:35 — fourth judge test: RESULTS (results/exp2_qwen3-4b/judge/report4.txt)
Listwise (1110 lists of 4): P1 87.7 [83.7, 91.5], P3 41.4, P5 59.3 [51.4, 66.8]; LW − C on P5 = −11.6 [−21.4, −2.1].
GO RULE 4: fail; C stays the RL candidate. Strong position bias: mean score by position A 0.03, B 1.68, C 0.82,
D 1.47 (1 = chance) — the 4B judge almost never picks the first answer, and random positions only partly average it out.

## 2026-11-21 ~01:15 — PREREGISTERED: RL with the pairwise self-judge (J), plus overnight seeds/evals
User: "do all overnight". The four judge-RL design choices were left to Claude's recommended defaults (to be reviewed
by the user): (1) ADD the judge to D's reward (exploratory: judge and number overlap agree on only 61% of
wrong-vs-wrong pairs); (2) judge ONLY groups where no rollout matches the English vote (52-64% of groups, where the
answer reward carries no signal); (3) judge = the FROZEN untrained model (no LoRA; the D300 judge was within ~±5);
(4) three seeds at once (42/43/44), as B/C/D have.
J `grpo__gsm8k-mt3k__exact__votelidrefpw-lr5e-6-q16-steps300__s{42,43,44}`: reward = vote_ok + lid_ok + ref_f1
(= D) + win rate of the pairwise self-judge (judge test 3's judge C: PAIRWISE prompt, own English voted solution,
final solutions truncated to 3000 chars, both orders, P(A) renormalised over A/B) among the group's finished rollouts;
unfinished rollouts get 0; groups with < 2 finished rollouts are not judged. Everything else identical to D.
Smoke test (2 steps, deleted): 11-12 of 16 groups judged per step, ~+10 s per step.
Primary: J − D, Swahili accuracy (LID) on AfriMGSM TEST at step 300, paired bootstrap on 3-seed item means. Also J − B,
J − C, and MSVAMP (3 seeds) once evaluated. Claim "the self-judge helps" only if the J − D CI excludes 0.
Also launched tonight: MSVAMP evals of B/C/D/G seeds 43/44 (3-seed MSVAMP table); Qwen3-8B B and D seed 43 (the 8B
"matches gold" comparison had one seed).

## 2026-11-22 — RESULTS: overnight runs (1200-step curves, MSVAMP 3 seeds, 8B s43, judge RL J)
Judge RL J (3 seeds, TEST step 300, Swahili accuracy by LID): J 28.0 / 26.5 / 28.7 (mean 27.8; any-language 29.8,
LID 94.9, truncated 0.5) vs D 25.5, B 26.7, C 24.3. Paired bootstrap on 3-seed item means:
J − D = +2.2 [+0.8, +3.8] (any-language +3.2 [+1.8, +4.7]) — PRIMARY: CI excludes 0, "the self-judge helps" holds.
J − B = +1.1 [−0.3, +2.6] (any-language +1.5 [+0.1, +3.0]); J − C = +3.4 [+2.0, +4.9].
MSVAMP for J not yet run.
1200-step curves (s42, TEST Swahili acc, D / B): 600 32.5/30.1, 700 32.6/32.0, 800 30.2/33.2, 900 33.1/33.0,
1000 33.2/33.4, 1100 36.1/33.4, 1200 34.5/35.9. D − B CI includes 0 at every step except 800 (−3.1 [−6.0, −0.2]).
Slow gain of ~2-4 points after step 600; no divergence between gold and vote rewards.
MSVAMP 3 seeds (Swahili acc): B 59.6/61.8/61.5, C 55.9/58.6/56.2, D 62.3/60.2/59.9, G 24.0/13.5/17.5.
D − B = −0.2 [−1.1, +0.8]; D − C = +3.9 [+3.0, +4.9]; D − G = +42.5 [+40.6, +44.2].
Qwen3-8B s43: B 50.4, D 50.3; 2 seeds D − B = −1.1 [−3.2, +1.0].

## 2026-11-22 ~00:30 — PREREGISTERED: exploit the self-judge (user: "yes do them"; before any of these runs)
Reading of J: the gain comes from groups with no vote-matching rollout (no answer signal), so the judge should help most
where those groups dominate. Three runs, all with J exactly as in the 2026-11-21 ~01:15 entry:
1. MSVAMP Swahili (1000 x 4) for J s42/43/44 (logs/bench_eval.py). Contrasts J − D, J − B on 3-seed item means.
   Prediction: J − D > 0 (point estimate); no CI requirement stated in advance beyond reporting it.
2. Zulu mechanism test: `grpo__gsm8k-mt3k-zulonly__exact__votelidrefpw-lr5e-6-q16-steps300__s42` vs the existing D run
   `grpo__gsm8k-mt3k-zulonly__exact__votelidref-lr5e-6-q16-steps300__s42` (same data, seed, settings). Code change: the
   judge prompt names the training language (PAIRWISE with "Swahili" -> "Zulu"; identical for Swahili). Smoke test
   (2 steps, deleted): 14-15 of 16 groups judged per step (Swahili: 11-12). Primary: J − D, Zulu accuracy by LID on
   AfriMGSM Zulu TEST, paired bootstrap over items. PREDICTION: J − D (Zulu) > +2.2 (the Swahili 3-seed gain).
   Single seed: reported as one seed; if J − D (Zulu) <= 0, the write-up states the judge does not rescue a language
   the 4B model barely reads (a limitation, consistent with the comprehension analysis).
3. Scale: Qwen3-8B J s42 and s43 (8B judges itself, frozen). Contrasts J − D and J − B on 2-seed item means (8B D/B
   s42+s43 exist). Prediction: J − D > 0 (point estimate).
No other variants (user: no more ablations).

## 2026-11-22 — EXPLORATORY (post hoc, not preregistered): where J's Swahili gain comes from
TEST items binned by the untrained model's any-language accuracy (3-seed item means, Swahili acc by LID):
base 0% (n=103): D 4.9, J 6.5, J − D +1.6 [+0.5, +2.9]; base 1-33% (n=70): D 33.3, J 37.3, +4.0 [+0.6, +7.6];
base > 33% (n=27): D 84.2, J 84.3, +0.1 [−3.7, +3.6]. The gain is on hard items; none on easy ones.
Training: 58% of J's groups were judged (62% in steps 1-50, 52-56% in steps 251-300).

## 2026-11-22 — RESULTS: MSVAMP for J (3 seeds) and Qwen3-8B J (2 seeds)
MSVAMP Swahili acc: J 61.6/62.3/62.1 (mean 62.0, any 63.5) vs D 60.8, B 61.0. J − D = +1.2 [+0.2, +2.2]
(any +2.2 [+1.3, +3.2]); J − B = +1.0 [+0.0, +2.0]. Prediction J − D > 0: HOLDS (and its CI excludes 0).
Qwen3-8B TEST Swahili acc: J 47.3/47.4 (mean 47.4, any 52.1) vs D 49.0, B 50.1. J − D = −1.6 [−3.3, −0.0]
(any −1.1 [−2.7, +0.5]); J − B = −2.8 [−4.6, −0.9]. Prediction J − D > 0: FAILS.
Diagnostic (post hoc): only 29-30% of 8B groups are judged (4B: 58%), and the 8B win-rate spread is smaller (sd 0.17-0.18
vs 0.25). Consistent with the mechanism reading (the judge adds signal where the answer reward has none, and 8B has
far fewer such groups), but this is an after-the-fact explanation; the write-up reports 8B as a negative result.

## 2026-11-22 — PREREGISTERED: our RL on COPSD's own training set (user: "yes"; before any of these runs)
Purpose: rule out "the RL beats COPSD only because it trains on GSM8K". Same data, same eval as the existing COPSD runs.
Data: the released COPSD set (500 OpenThoughts olympiad problems, COPSD's Swahili translation); Qwen3-4B English
thinking-mode vote accepts 487/500 (89.9% = gold); D / J train on those 487. Code change: grpo.question_rows loads
`copsd` via trainsets._copsd_rows (answers compared with the evaluation's equivalence check, as before).
Matched to the COPSD runs (L1 / L3-vote, results/exp2_qwen3-4b/runs/*__copsd__exact__s{42,43}): rollout length 2048
(= COPSD max_completion_length), lr 5e-6 (= COPSD), problem draws 16 x 200 steps = 3200 (= COPSD 32 x 100 steps).
Everything else as D / J on GSM8K (8 rollouts, Dr. GRPO, LoRA r64, frozen untrained judge for J).
Runs: `grpo__copsd__exact__{votelidref,votelidrefpw}-lr5e-6-q16-steps200__s{42,43}`.
Evaluation: AfriMGSM Swahili TEST (200 x 12, max 4096 new tokens), final checkpoint, as the COPSD runs (scored the same
day with the same scorer: L1 s42/s43 Swahili acc 7.0/7.6, any 20.4/20.0, pass@12 51.0/53.5; L3-vote 7.3/8.2,
8.9/10.5, 37.5/45.5). Metrics: Swahili accuracy (primary), any-language accuracy, pass@12 (COPSD's metric).
Predictions: (1) D − COPSD-L1 > 0 and D − COPSD-L3-vote > 0 on Swahili accuracy, 2-seed item means, CI excluding 0.
(2) J − D on this set > +2.2 (the GSM8K gain): olympiad problems leave more groups with no vote-matching rollout.
Smoke test (J, 2 steps, deleted): 41% of rollouts finish within 2048 tokens; 11 and 5 of 16 groups judged; ~4.5 min/step on A6000.
Reported either way; no other variants.

### 2026-11-22 ~16:20 — COPSD-setup J: judge-prompt overflow fix (no change to design)
J s43 crashed at step 69 (vLLM: judge prompt 4097 > max_model_len 4096; olympiad problem + two 3000-char solutions).
Fix: if a judge prompt exceeds 4000 tokens, both solutions are shortened by 20% steps until it fits. Prompts that already fit
are byte-identical, so all GSM8K/Zulu/8B J runs are unaffected (none ever overflowed). J s43 resumed from step-50
(train 11248959, eval 11248960); J s42 requeued onto the fixed code from its step-50 checkpoint. Predictions unchanged.

## 2026-11-23 — RESULTS: our RL on COPSD's own setup (TEST AfriMGSM Swahili, 2 seeds, default decoding)
Swahili acc (correct AND LID >= 0.7) s42 / s43; any-language; truncation:
D 21.5 / 21.6 (any 23.2, trunc 0.2%); J 21.0 / 23.7 (any 23.9, trunc 0.5%);
COPSD L1 7.0 / 7.6 (any 20.2, trunc 39%); COPSD L3-vote 7.3 / 8.2 (any 9.7, trunc 15%).
Paired bootstrap, 2-seed item means, 200 items:
(1) D − L1 +14.3 [+11.3, +17.4]; D − L3-vote +13.8 [+10.7, +17.1]  -> PREDICTION (1) MET.
    (any-language: D − L1 +2.9 [+0.3, +5.6], D − L3-vote +13.4 [+10.3, +16.6]; Swahili pass@12 D − L1 +18.8, D − L3 +13.5)
(2) J − D +0.7 [−0.5, +2.0]  -> PREDICTION (2) NOT MET (J ties D on this set).
Zulu J: the default eval of the run is the Swahili test; the Zulu test eval (logs/lang_eval.py, job 11256564) was
not queued with the training and was submitted now. Zulu J − D is reported when it finishes.
Script: logs/exp2_copsd_setup_numbers.py.

## 2026-11-23 ~10:35 — RESULT: Zulu J (AfriMGSM Zulu TEST, s42, Zulu-only training, step 300)
Zulu acc (correct AND LID Zulu >= 0.7): base 2.2, D 6.0, G 6.0, J 7.0 (any-language 7.1; trunc 0.2%).
J − D +1.1 [−0.3, +2.5] -> preregistered prediction (J − D > +2.2) NOT MET (direction positive, CI includes 0).
J − base +4.9 [+3.0, +7.0]; D − base +3.8 [+2.0, +5.8]. Zulu pass@12 (Zulu outputs): J − D +5.0 [+0.0, +10.5].
Script: logs/exp2_zulu_numbers.py.

## 2026-11-23 — PREREGISTERED: does number ORDER matter for the number-matching judge? (offline, CPU; teammate's idea)
Question: the number-overlap judge (numF1: F1 between the SETS of numbers in a candidate and in the model's own
English vote solution) ignores order. Two wrong answers often use the same numbers combined differently.
Variants, same items/pairs/labels/CI as the third judge test (report3; P1, P3, P4, P5), full text vs own reference:
- numF1   existing set F1 (comparator, unchanged)
- numLCS  numbers as ordered sequences (first occurrence of each value kept, so the multiset equals numF1's sets
          and only ORDER differs); score = 2 * LCS / (len a + len b)
- numMix  0.5 * numF1 + 0.5 * numLCS (order as a tie-breaker / partial credit)
Primary: P5 (wrong vs wrong, independent Qwen3-8B label) accuracy, numLCS − numF1 and numMix − numF1, paired per
pair, question-clustered bootstrap (5000, seed 0). Secondary: P1/P3/P4, P5 tie rate, each vs pairwise LLM judge C.
Prediction: numMix − numF1 > 0 on P5 with CI lower bound > 0 (fewer ties); numLCS − numF1 ≥ 0; P1 stays ≥ 85%.
Decision rule fixed now: an RL run with a number-matching reward is proposed only if the best order-aware variant
reaches P5 ≥ C (70.9) with P1 ≥ 90%; otherwise it is reported as one analysis line and nothing more is run.
Caveat: P4's label is itself number-based (gold numbers), so P4 favours number judges; P5 is the fair test.

### 2026-11-23 — RESULT: number order (results/exp2_qwen3-4b/judge/report_numorder.txt)
P5 (wrong vs wrong, 8B label): numF1 70.1, numLCS 62.4, numMix 66.9, pairwise C 70.9.
numLCS − numF1 −7.7 [−13.7, −1.4]; numMix − numF1 −3.2 [−7.1, +0.3]. Ties fall (15.3% -> 11.6% / 10.1%), but the
broken ties are decided wrongly more often than rightly. P1 also drops (86.0 -> 74.8 / 81.9).
PREDICTION NOT MET: enforcing number order hurts. Decision rule: no RL run. Likely reason (not tested): a candidate
and the reference reach the same numbers in different orders (restating givens, different but valid step order),
so order penalises correct structure more than it separates wrong answers.

## 2026-11-23 — DESIGN SELECTION (exploratory, offline): a gated self-judge (J-gate)
Motivation: J beats D at 4B/GSM8K but is −1.6 at 8B and ties on Zulu / COPSD data; the judge is right on ~71% of
wrong-vs-wrong pairs and every comparison counts equally. Idea: use a judge comparison only where it is trustworthy,
else fall back to D (no signal). Offline on the third judge test's pairs (scores3 C records: P(A) in both orders):
per pair, pref = 0.5 (P(A|better first) + 1 − P(A|better second)); confidence = |pref − 0.5|; order-consistent = both
orders pick the same answer; agree = numF1 ranks the pair the same way (strict). Report accuracy and coverage on
P1/P3/P5 for confidence thresholds 0/0.1/0.2/0.3/0.4, with/without order consistency and numF1 agreement.
The gate for RL is chosen from this table by a rule fixed now: the setting with the highest P5 accuracy among those
keeping >= 40% of P5 pairs and P1 >= 95%. This selection is exploratory; the RL predictions are preregistered after it.
The on-policy / refreshed judge is not pursued (trained D300 judge was within ±5 of base offline; feedback-loop risk).

### 2026-11-23 — gate selection RESULT and PREREGISTERED RL runs (before any training of these)
Offline (results/exp2_qwen3-4b/judge/report_gate.txt): judge confidence alone barely helps (P5 70.1 -> 75.2 at
|pref−0.5| >= 0.4, coverage 47%). Agreement with number overlap does: P5 88.5 [81.7, 94.2] at 54% coverage, P1 99.8,
P3 87.5. Selected by the fixed rule: "conf >= 0 + numF1 agree" (no confidence threshold).
Runs (same as J otherwise: lr 5e-6, 16 questions/step, 300 steps, GSM8K-MT 3k, eval-final on AfriMGSM-swa TEST):
- J-gate  votelidrefpwg: J, but a judge comparison counts only where it ranks the pair the same way as ref_f1
          (strictly); a group with no such comparison keeps exactly D's reward. Qwen3-4B s42/43/44, Qwen3-8B s42/43.
- D-more  votelidrefmore: D + 8 extra rollouts (same sampling) for groups with no vote-matching rollout; no judge.
          Compute control (8 x 2048-token rollouts cost more than J's 1-token judge calls). Qwen3-4B s42/43/44.
Predictions (Swahili accuracy, paired bootstrap, seeds averaged per item, vs existing D/J runs of the same seeds):
(1) 4B: J-gate − D > 0, CI excludes 0.  (2) 4B: J-gate − J >= 0 (not worse; point estimate).
(3) 8B: J-gate − D >= −0.5 (point estimate; J was −1.6): the gate removes J's harm at 8B.
(4) 4B: J-gate − D-more > 0 and J − D-more > 0 (the judge beats just sampling more).
Secondary: MSVAMP for the 4B runs; share of judged groups and kept comparisons per step from the train logs.

## 2026-11-25 — PREREGISTERED (Person C): baselines on the same setting as D, three seeds each (before any of these runs)
So that D, SDRRL and COPSD differ only in the method: Qwen3-4B, the 2,783 vote-accepted gsm8k-mt3k questions, the same
English vote file (gsm8k3k_en_thinking, Qwen3-4B thinking mode, n = 8, share >= 5/8), AfriMGSM Swahili TEST, final
checkpoint, default + penalty 1.1 decoding, Swahili accuracy (LID) and any-language accuracy, seeds 42 / 43 / 44, paired
bootstrap with each method's three seeds averaged per item. Each method keeps its own training recipe and budget
(GPU-hours reported), by decision of Person C.
- COPSD with the proposal's Experiment 1 reference (section 3.1): teacher context L3-voteshort = English question + the
  shortest finished English sample that agrees with the vote, thinking and final solution (tags removed); student sees
  the Swahili question; official COPSD recipe (100 steps x 32, lr 5e-6, clip 0.05, exact layout). Runs
  `L3-voteshort__gsm8k-mt3k__exact__s{42,43,44}`. Replaces Jeff's 4B L3-vote runs (COPSD olympiad questions, first
  agreeing final solution) in the main comparison.
- SDRRL seeds 43 and 44 (`sdrrl__gsm8k-mt3k__exact__s{43,44}`), same data and recipe as s42; the SFT checkpoints now keep
  only the latest state, every 100th step and epoch boundaries.
- D: Jeff's votelidref-lr5e-6-q16-steps300 s42 / s43 / s44 (s43 / s44 per-item outputs requested from Jeff).
Main contrasts: D − SDRRL, D − COPSD(L3-voteshort), SDRRL − COPSD, on both metrics. No directional prediction recorded
(reruns for comparability; the s42 results of D and SDRRL are known).
### 2026-11-24 — RESULT (partial): J-gate at 8B (logs/exp2_jgate_numbers.py)
Qwen3-8B, 2 seeds, AfriMGSM-swa TEST, Swahili acc: D 48.9 (47.6/50.3), J 47.4 (47.3/47.4), J-gate 47.6 (47.8/47.5).
J-gate − D −1.4 [−3.1, +0.3]; J-gate − J +0.3 [−1.1, +1.7]; J − D −1.6 [−3.3, −0.0].
Prediction (3) NOT MET (point −1.4 < −0.5): the gate does not remove J's 8B gap. Truncation drops (D 1.6% -> 0.2%).
Judged groups/step: 8B J-gate 4.6-4.7 of 16; 4B J-gate 9.1-9.6 (J 4B ~9.3). The gate keeps comparisons in about as
many 4B groups as J judges, so it mostly re-weights within groups rather than skipping them.
4B predictions (1), (2), (4) pending: 4 of 6 4B trains done, evals queued (Priority); J-gate s43 / D-more s42 at
steps ~212 / ~177.

## 2026-11-29 — PREREGISTERED (Person C): D's RL as a second stage on SDRRL, three seeds, and a budget control
Claim under test: D's RL further improves a supervised (translation SFT) start and keeps the reasoning in Swahili.
- SDRRL -> D's RL seeds 43 / 44 (`grpo__gsm8k-mt3k__exact__votelidref-lr5e-6-q16-steps300-initsdrrl__s{43,44}`), each
  initialised from the SDRRL checkpoint of the same seed (step 1108); recipe identical to s42 (finished 2026-11-22:
  60.4 Swahili acc vs SDRRL s42 48.8). TEST default + penalty 1.1, and MSVAMP-sw.
- Budget control: SDRRL s42 (step 1108) on TEST with max_new_tokens 8192 instead of 4096 (decode level L0-len8192),
  otherwise the TEST sampling config. SDRRL truncates 34.0% at 4096; SDRRL -> D's RL truncates 3.5%.
Predictions (Swahili accuracy, AfriMGSM TEST, paired bootstrap, seeds averaged per item):
(1) SDRRL -> D's RL − SDRRL > 0 over seeds 42-44, CI excludes 0.
(2) SDRRL -> D's RL (s42, 4096) − SDRRL at 8192 (s42) > 0, CI excludes 0: D's RL adds more than room to finish.
Reading: if (2) fails (SDRRL at 8192 reaches SDRRL -> D's RL), the gain of D's RL on SDRRL is reported as finishing
within the budget (shorter solutions), not as better solving.
### 2026-12-04 — RESULT: D's RL as a second stage on SDRRL (entry 2026-11-29)
AfriMGSM-sw TEST, Swahili accuracy, paired bootstrap (seeds averaged per item):
(1) MET. SDRRL -> D's RL 61.6 ± 2.2 (3 seeds) vs SDRRL 48.8 ± 0.3: +12.8 [+10.5, +15.2] (any-language +9.6 [+7.3, +11.9]).
    MSVAMP-sw 75.1 ± 1.3 vs 66.0 ± 0.3: +9.1 [+8.0, +10.3]. Truncation 34.0% -> 6.5%.
(2) MET. SDRRL s42 at 8192 tokens: 53.0 (any 58.9, truncated 17.4%; +4.1 [+2.0, +6.2] over 4096).
    SDRRL -> D's RL s42 (4096) − SDRRL s42 (8192) = +7.5 [+4.3, +10.7] (any +3.5 [+0.6, +6.5]): D's RL adds more
    than room to finish.
E / F reward ablations now with 3 seeds (lidonly s43, selfvotelid s43/s44 completed by Person C, Jeff's runs had
stopped at steps 104 / 87 / 8; lidonly s44 is Jeff's run): D − E +18.6 [+15.1, +22.4], D − F +6.5 [+4.2, +8.9].

## 2026-12-04 — gold-label runs rerun by us, for MSVAMP on every seed (before any result)
The label-source table (our method vs. the same RL with gold answer + gold solution, `goldlidref`) has MSVAMP-sw for
seed 42 only: the seed-43/44 checkpoints are in another user's directory. We retrain `goldlidref` (lr 5e-6, q16, 300
steps) for seeds 42/43/44 under the name suffix `-len2048` (the default rollout cap, so the configuration is identical
and Jeff's run directories are not overwritten), then evaluate each final checkpoint on AfriMGSM-sw TEST and MSVAMP-sw
with the usual protocol. The table then uses these three runs for both datasets. Analysis unchanged: our method −
gold, paired item bootstrap over seed-averaged items. Reproducibility check: our seed 42 vs. Jeff's seed 42 on
AfriMGSM-sw (26.1 Swahili accuracy); expected within run-to-run noise (about ±1.5 points), not identical (vLLM sampling).
