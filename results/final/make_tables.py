"""Every number of the final comparison, recomputed from the raw evaluation and judge files on this branch.

Run from the repository root (needs lingua and numpy):
    BASE_MODEL=Qwen/Qwen3-4B python -m results.final.make_tables            # or: python results/final/make_tables.py
    ... --recompute    recompute the per-item language check (slow: lingua over every sampled answer)

Writes into results/final/:
    items.csv        one row per (method, dataset, seed, item): Swahili-correct / correct / truncated rates
    per_seed.csv     one row per (method, dataset, seed): Sw acc, Any acc, Sw share, Trunc, pass@n
    summary.csv      mean and std over seeds of the per-seed numbers
    ci.csv           paired item bootstrap, model minus baseline (seeds averaged per item first)
    judge.csv        LLM-judge summary per method (seed 42, 200 AfriMGSM TEST items, sample 0)
    judge_ci.csv     paired item bootstrap of the judge score and Swahili fluency
    tables.tex       the LaTeX tables
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from decimal import Decimal, ROUND_HALF_UP

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT = REPO / "results/final"
R = REPO / "results/exp2_qwen3-4b"
J = REPO / "results/judge"
SEEDS = (42, 43, 44)
N_BOOT, BOOT_SEED = 10_000, 42      # same resample indices as votedistill.stats.paired_bootstrap
LID_MIN = 0.7                       # votedistill.exp2.grpo.LID_MIN

OURS = "grpo__gsm8k-mt3k__exact__votelidref-lr5e-6-q16-steps300"
# key: (label, run name pattern, final checkpoint step). The final step is explicit: sorting file names would put
# step50 after step300.
METHODS = {
    "untrained":  ("Untrained", None, None),
    "copsd":      ("COPSD (voted)", "L3-voteshort__gsm8k-mt3k__exact__s{s}", 100),
    "sdrrl":      ("SDRRL", "sdrrl__gsm8k-mt3k__exact__s{s}", 1108),
    "ours":       ("Our method", OURS + "__s{s}", 300),
    "sdrrl_ours": ("SDRRL + our RL", OURS + "-initsdrrl__s{s}", 300),
    "pam":        ("PAM", "pasmr-pam__gsm8k-mt3k__exact__s{s}", 92),
    "pasmr":      ("PAM + PASMR RL", "pasmr__gsm8k-mt3k__exact__s{s}", 300),
    "pam_ours":   ("PAM + our RL", OURS + "-initpasmrpam-len4096-rlhalf__s{s}", 300),
    # label-source comparison: the same RL with gold labels, and with part of the English votes corrupted
    "gold":       ("Same RL, gold labels", "grpo__gsm8k-mt3k__exact__goldlidref-lr5e-6-q16-steps300__s{s}", 300),
    "cor02":      ("Our method, 20% of votes corrupted", OURS + "-cor0.2__s{s}", 300),
    "cor04":      ("Our method, 40% of votes corrupted", OURS + "-cor0.4__s{s}", 300),
}
# evaluations that exist for the label-source runs (every other method: all three seeds on both datasets)
AVAIL = {"gold": {"afrimgsm": (42, 43, 44), "msvamp": (42,)}, "cor02": {"afrimgsm": (42,)}, "cor04": {"afrimgsm": (42,)}}
JUDGED = ["untrained", "copsd", "sdrrl", "ours", "sdrrl_ours", "pam", "pasmr", "pam_ours"]   # LLM judge, seed 42
CORRUPTION = {"cor02": 0.2, "cor04": 0.4}
VOTES_SRC = R / "consensus/gsm8k3k_en_thinking.jsonl"   # 179 MB, gitignored: votes.csv keeps what the tables need
# Budget control (PREREGISTRATION 2026-11-29): SDRRL seed 42 decoded with 8192 new tokens instead of 4096.
CONTROL = ("sdrrl_8192", "SDRRL, 8192-token budget", R / "decode/sdrrl__gsm8k-mt3k__exact__s42__L0-len8192/eval/step1108_test.jsonl")
DATASETS = {"afrimgsm": "AfriMGSM-sw", "msvamp": "MSVAMP-sw"}
# (model, baseline): the CI rows, read "model vs. baseline", difference = model - baseline
COMPARISONS = [("ours", "untrained"), ("ours", "copsd"), ("ours", "sdrrl"),
               ("sdrrl_ours", "sdrrl"), ("pam_ours", "pam"), ("pam_ours", "pasmr")]
# label source: compared on the seeds both runs have (MSVAMP gold and the corruption runs: seed 42 only)
LABEL_COMPARISONS = [("ours", "gold"), ("cor02", "ours"), ("cor04", "ours")]
METRICS = ["sw_acc", "any_acc", "sw_share", "trunc"]
N_JUDGE_ITEMS = 200
RETEST = J / (OURS + "__s42/step300_test.retest.jsonl")
# judge error_category -> column of the judge table (% of wrong answers); the rest are arithmetic, answer_mismatch, other
ERROR_COLUMNS = {"misread": ["misread_question"], "wrong_method": ["wrong_method"],
                 "loop_unfinished": ["repetition_loop", "unfinished"], "incoherent": ["incoherent_text"]}
HIGHER_BETTER = {"sw_acc": True, "any_acc": True, "sw_share": True, "trunc": False}


def eval_file(method, dataset, seed):
    _, run, step = METHODS[method]
    if method == "untrained":
        return R / ("L0/eval/base_test.jsonl" if dataset == "afrimgsm" else "bench/base__msvamp/eval/base_test.jsonl")
    name = run.format(s=seed)
    if dataset == "afrimgsm":
        return R / f"runs/{name}/eval/step{step}_test.jsonl"
    return R / f"bench/{name}__msvamp/eval/step{step}_test.jsonl"


def runs():
    """(method, dataset, seed, file) of every evaluation; the untrained model has one (seed '-')."""
    for m in METHODS:
        for d in DATASETS:
            for s in (["-"] if m == "untrained" else AVAIL[m].get(d, ()) if m in AVAIL else SEEDS):
                yield m, d, s, eval_file(m, d, s)


def item_rows(path):
    from votedistill.exp2.grpo import lid_fraction
    for line in open(path):
        r = json.loads(line)
        sw = [bool(c) and lid_fraction(o) >= LID_MIN for c, o in zip(r["correct"], r["outputs"])]
        yield dict(item=r["item"], n=len(r["correct"]), sw_correct=sum(sw), correct=sum(map(bool, r["correct"])),
                   truncated=sum(map(bool, r["truncated"])))


def load_items(recompute):
    """Per-question rates of every evaluation, cached in items.csv; only evaluations missing from it are computed."""
    path = OUT / "items.csv"
    rows = list(csv.DictReader(open(path))) if path.exists() and not recompute else []
    have = {(r["method"], r["dataset"], str(r["seed"])) for r in rows}
    todo = [t for t in list(runs()) + [(CONTROL[0], "afrimgsm", 42, CONTROL[2])] if (t[0], t[1], str(t[2])) not in have]
    for i, (m, d, s, f) in enumerate(todo):
        print(f"[{i + 1}/{len(todo)}] language check {f.relative_to(REPO)}", file=sys.stderr)
        rows += [dict(method=m, dataset=d, seed=s, file=str(f.relative_to(REPO)), **x) for x in item_rows(f)]
    if todo:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["method", "dataset", "seed", "file", "item", "n", "sw_correct", "correct", "truncated"])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        for k in ("item", "n", "sw_correct", "correct", "truncated"):
            r[k] = int(r[k])
    return rows


def load_votes(rebuild):
    """votes.csv: one row per QC-passed training question (2,805): agreement of the 8 English answers, whether the
    question is used (>= 5/8 agree and an agreeing finished solution exists), whether the vote equals gold, and the
    label each vote-corruption run trained with (votedistill.exp2.grpo.corrupt_votes, same seed) and whether it equals gold."""
    path = OUT / "votes.csv"
    if path.exists() and not rebuild:
        return list(csv.DictReader(open(path)))
    from votedistill.exp2.grpo import question_rows, corrupt_votes, _same
    used = question_rows("gsm8k-mt3k", "votelidref")          # the rows our method trains on, in training order
    label = {key: {r["qid"]: r["vote_answer"] for r in corrupt_votes(used, f)} for key, f in CORRUPTION.items()}
    vote = {r["qid"]: r["vote_answer"] for r in used}
    gold = {r["qid"]: r["Answer"] for r in question_rows("gsm8k-mt3k", "goldlidref")}
    cons = {r["question_id"]: r for r in map(json.loads, open(VOTES_SRC))}
    out = []
    for qid in sorted(gold):
        c = cons[qid]
        row = dict(qid=qid, gold=gold[qid], majority_answer=c["majority_answer"],
                   top_votes=max(c["vote_counts"].values()) if c["vote_counts"] else 0, used=int(qid in vote),
                   vote_equals_gold=int(bool(c["majority_correct"])))
        for key in CORRUPTION:
            row[f"{key}_label"] = label[key].get(qid, "")
            row[f"{key}_label_equals_gold"] = int(_same(str(gold[qid]), str(label[key][qid]))) if qid in vote else ""
        out.append(row)
    write_csv("votes.csv", out)
    return list(csv.DictReader(open(path)))


def metrics(a):
    """a: array (items, 3) of per-item Swahili-correct, correct, truncated rates -> the four table metrics in %."""
    sw, anyc, tr = a.mean(0)
    return {"sw_acc": 100 * sw, "any_acc": 100 * anyc, "sw_share": 100 * sw / anyc if anyc else 0.0, "trunc": 100 * tr}


def by_item(rows):
    """{item: [sw, any, trunc] rates averaged over the given rows (several seeds -> seed average per item)}"""
    acc = defaultdict(list)
    for r in rows:
        acc[r["item"]].append([r["sw_correct"] / r["n"], r["correct"] / r["n"], r["truncated"] / r["n"]])
    return {i: np.mean(v, 0) for i, v in acc.items()}


def bootstrap(model, base):
    """Paired item bootstrap of model - baseline for the four metrics (Sw share as a ratio of means)."""
    items = sorted(set(model) & set(base))
    a, b = np.array([model[i] for i in items]), np.array([base[i] for i in items])
    point = {k: metrics(a)[k] - metrics(b)[k] for k in METRICS}
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(items), size=(N_BOOT, len(items)))
    boots = {k: [] for k in METRICS}
    for ix in idx:
        ma, mb = metrics(a[ix]), metrics(b[ix])
        for k in METRICS:
            boots[k].append(ma[k] - mb[k])
    return {k: (point[k], *np.percentile(boots[k], [2.5, 97.5])) for k in METRICS}, len(items)


def write_csv(name, rows):
    """Floats are rounded to 4 decimals only here, in the file; every table is computed from the unrounded values."""
    rnd = lambda v: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: rnd(v) for k, v in r.items()} for r in rows)


# ---------------------------------------------------------------- judge
def judge_file(method):
    _, run, step = METHODS[method]
    return J / ("L0/base_test.jsonl" if method == "untrained" else f"{run.format(s=42)}/step{step}_test.jsonl")


def load_judge():
    out = {}
    for m in JUDGED:
        recs = [json.loads(l) for l in open(judge_file(m))]
        out[m] = {"ok": {r["item"]: r for r in recs if r["status"] == "ok"}, "all": recs}
    return out


def mean_ci(x):
    """Mean and 95% bootstrap interval over questions (own fixed-seed resamples, so independent of call order)."""
    x = np.asarray(x, float)
    b = x[np.random.default_rng(BOOT_SEED).integers(0, len(x), size=(N_BOOT, len(x)))].mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def retest_stats():
    """Consistency re-judge (same settings, 40 answers of our method judged twice), as votedistill.judge consistency."""
    from votedistill.judge import qwk
    a = {(r["item"], r["sample"]): r for r in map(json.loads, open(judge_file("ours"))) if r["status"] == "ok"}
    b = {(r["item"], r["sample"]): r for r in map(json.loads, open(RETEST)) if r["status"] == "ok"}
    keys = sorted(set(a) & set(b))
    sa, sb = np.array([a[k]["score"] for k in keys]), np.array([b[k]["score"] for k in keys])
    return dict(n=len(keys), score_identical_pct=100 * np.mean(sa == sb), score_within1_pct=100 * np.mean(abs(sa - sb) <= 1),
                weighted_kappa=qwk(sa, sb),
                fluency_identical_pct=100 * np.mean([a[k]["swahili_fluency"] == b[k]["swahili_fluency"] for k in keys]))


def paired(model, base, key):
    items = sorted(set(model) & set(base))
    d = np.array([model[i][key] - base[i][key] for i in items], float)
    b = d[np.random.default_rng(BOOT_SEED).integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
    return d.mean(), *np.percentile(b, [2.5, 97.5]), len(items)


# ---------------------------------------------------------------- LaTeX (the paper's seven tables)
def fx(x, nd):
    """Round half up (48.75 -> 48.8) after removing float noise; Python's format rounds 48.75 to even (48.7)."""
    v = Decimal(repr(round(float(x), 9))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    return f"{v:.{nd}f}"


def pct(x):
    """92.5 -> '92.5', 100.0 -> '100' (a percentage of 40 answers is exact; no rounding to a whole number)."""
    return fx(x, 0) if abs(x - round(x)) < 1e-9 else fx(x, 1)


def num(x, nd=1, plus=False):
    """LaTeX number: $-$ for minus, optional + sign."""
    v = fx(x, nd)
    v = ("+" + v) if plus and not v.startswith("-") else v
    if v.lstrip("+-").strip("0.") == "":       # -0.0 -> 0.0
        v = v.replace("-", "+" if plus else "")
    return v.replace("-", "$-$")


def cell(S, m, d, k, bold):
    mean, std = S[(m, d, k)]
    v = num(mean)
    v = f"\\textbf{{{v}}}" if bold else v
    return v if std is None else v + f"{{\\scriptsize$\\pm${fx(std, 1)}}}"


def best(S, methods, d, k):
    vals = {m: fx(S[(m, d, k)][0], 1) for m in methods}
    b = (max if HIGHER_BETTER[k] else min)(vals.values(), key=float)
    return {m for m, v in vals.items() if v == b}


def ci_tex(d, lo, hi, higher_better=True, nd=1):
    win = (lo > 0) if higher_better else (hi < 0)
    v = num(d, nd, plus=True)
    return (f"\\textbf{{{v}}}" if win else v) + f" {{\\scriptsize [{num(lo, nd)}, {num(hi, nd)}]}}"


HEAD8 = r"""\toprule
\multirow{2}{*}{%s} & \multicolumn{4}{c}{AfriMGSM-sw} & \multicolumn{4}{c}{MSVAMP-sw} \\
\cmidrule(lr){2-5} \cmidrule(lr){6-9}
 & Sw acc $\uparrow$ & Any acc $\uparrow$ & Sw share $\uparrow$ & Trunc.\ $\downarrow$
 & Sw acc $\uparrow$ & Any acc $\uparrow$ & Sw share $\uparrow$ & Trunc.\ $\downarrow$ \\
\midrule"""
DEFS = r"""\textit{Sw acc}: correct final answer and $\geq$70\% of the prose identified as Swahili;
\textit{Any acc}: correct final answer in any language;
\textit{Sw share}: Swahili accuracy divided by any-language accuracy, i.e.\ the percentage of correct answers written in Swahili;
\textit{Trunc.}: outputs that reach the token limit."""


def acc_rows(S, blocks):
    """blocks: list of [(method, label)]; bold = best within the block."""
    out = []
    for bi, block in enumerate(blocks):
        if bi:
            out.append("\\midrule")
        ms = [m for m, _ in block]
        bests = {(d, k): best(S, ms, d, k) for d in DATASETS for k in METRICS}
        for m, label in block:
            cells = [[cell(S, m, d, k, m in bests[(d, k)]) for k in METRICS] for d in DATASETS]
            out.append(f"{label:<18} & " + " & ".join(cells[0]) + "\n" + " " * 18 + " & " + " & ".join(cells[1]) + " \\\\")
    return out


def ci_rows(C, rows):
    out, all_excl = [], True
    for model, base, label in rows:
        cells = []
        for d in DATASETS:
            for k in METRICS:
                diff, lo, hi = C[(model, base, d)][k]
                all_excl &= (lo > 0 or hi < 0)
                cells.append(ci_tex(diff, lo, hi, HIGHER_BETTER[k]))
        out.append(label + "\n" + "\n".join(f" & {c}" for c in cells) + " \\\\")
    return out, all_excl


def latex(S, C, JR, JC, JROW, corr, rt):
    T = ["% Generated by results/final/make_tables.py from the raw evaluation and judge files -- do not edit by hand.",
         "% preamble: \\usepackage{booktabs} \\usepackage{multirow} \\usepackage{graphicx}", ""]
    # 1 main
    T += [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
          r"\begin{tabular}{l cccc cccc}", HEAD8 % "Method"]
    T += acc_rows(S, [[("untrained", "Untrained"), ("copsd", "COPSD (L3)"), ("sdrrl", "SDRRL"), ("ours", "our method")]])
    # the paper's main table separates our method with a rule
    i = next(j for j, t in enumerate(T) if t.startswith("our method"))
    T.insert(i, "\\midrule")
    T += [r"\bottomrule", r"\end{tabular}",
          r"""\caption{Qwen3-4B trained on gsm8k-mt3k, evaluated at the final checkpoint with a 4096-token budget
(AfriMGSM-sw: 200 items $\times$ 12 samples; MSVAMP-sw: 1000 items $\times$ 4 samples).
""" + DEFS + r"""
Mean $\pm$ standard deviation over three training seeds (42, 43, 44).}""", r"\label{tab:main}", r"\end{table*}", ""]
    # 2 CI vs base-model baselines
    rows, excl = ci_rows(C, [("ours", "untrained", "vs.\\ Untrained"), ("ours", "copsd", "vs.\\ COPSD (L3)"),
                             ("ours", "sdrrl", "vs.\\ SDRRL")])
    T += [r"\begin{table*}[t]", r"\centering", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{%",
          r"\begin{tabular}{l cccc cccc}", HEAD8 % "Ours $-$ baseline"] + rows + [
          r"\bottomrule", r"\end{tabular}%", "}",
          r"""\caption{Differences between our method and each baseline in Table~\ref{tab:main}
(our score minus the baseline's, in points), with 95\% paired bootstrap confidence intervals over test items
(10{,}000 resamples; per-item scores averaged over the three seeds and all samples).
\textbf{Bold}: ours is better (positive difference for $\uparrow$ metrics, negative for Trunc.\ $\downarrow$).""" +
          ("\nEvery interval excludes 0.}" if excl else "}"), r"\label{tab:ci}", r"\end{table*}", ""]
    # 3 SFT -> RL
    T += [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
          r"\begin{tabular}{l cccc cccc}", HEAD8 % "Method"]
    T += acc_rows(S, [[("sdrrl", "SDRRL (SFT)"), ("sdrrl_ours", "\\quad + our RL")],
                      [("pam", "PAM (PASMR SFT)"), ("pasmr", "\\quad + PASMR RL"), ("pam_ours", "\\quad + our RL")]])
    T += [r"\bottomrule", r"\end{tabular}",
          r"""\caption{RL as a second stage after supervised fine-tuning (Qwen3-4B, gsm8k-mt3k). Each block starts from an SFT model;
``+ X RL'' applies that RL stage to it with the same training questions. PAM is the first (SFT) stage of PASMR and
``+ PASMR RL'' its second stage, so that row is the original two-stage PASMR.
Final checkpoint, 4096-token budget (AfriMGSM-sw: 200 questions, 12 sampled answers each; MSVAMP-sw: 1000 questions,
4 sampled answers each).
""" + DEFS + r"""
Mean $\pm$ standard deviation over three training seeds (42, 43, 44).
Bold: best within each block.}""", r"\label{tab:sft_rl}", r"\end{table*}", ""]
    # 4 SFT -> RL CI
    rows, excl = ci_rows(C, [("sdrrl_ours", "sdrrl", "SDRRL + our RL vs.\\ SDRRL"),
                             ("pam_ours", "pasmr", "PAM + our RL vs.\\ PAM + PASMR RL"),
                             ("pam_ours", "pam", "PAM + our RL vs.\\ PAM")])
    T += [r"\begin{table*}[t]", r"\centering", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{%",
          r"\begin{tabular}{l cccc cccc}", HEAD8 % "Ours vs.\\ baseline"] + rows + [
          r"\bottomrule", r"\end{tabular}%", "}",
          r"""\caption{Our RL as a second stage after SFT: differences between our model (left of ``vs.'') and a baseline with the
same SFT starting point (right of ``vs.'') in Table~\ref{tab:sft_rl}, as our score minus the baseline's, in points,
with 95\% paired bootstrap confidence intervals over test items (10{,}000 resamples; per-item scores averaged over
the three seeds and all samples).
\textbf{Bold}: ours is better (positive difference for $\uparrow$ metrics, negative for Trunc.\ $\downarrow$).""" +
          ("\nEvery interval excludes 0.}" if excl else "}"), r"\label{tab:sft_rl_ci}", r"\end{table*}", ""]
    # 5 judge analysis
    jblocks = [[("untrained", "Untrained"), ("copsd", "COPSD (L3)"), ("ours", "our method")],
               [("sdrrl", "SDRRL"), ("sdrrl_ours", "\\quad + our RL")],
               [("pam", "PAM"), ("pasmr", "\\quad + PASMR RL"), ("pam_ours", "\\quad + our RL")]]
    star = lambda m: "$^*$" if JROW[m]["not_judged"] else ""
    T += [r"\begin{table*}[t]", r"\centering", r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\textwidth}{!}{%",
          r"\begin{tabular}{l c c c c c cccc}", r"\toprule",
          r"\multirow{2}{*}{Method} & \multirow{2}{*}{Correct} & Swahili & Score if & Unearned & Score if",
          r" & \multicolumn{4}{c}{Error type (\% of wrong answers)} \\", r"\cmidrule(lr){7-10}",
          r" & & fluency $\uparrow$ & correct $\uparrow$ & correct $\downarrow$ & wrong $\uparrow$",
          r" & Misread & Wrong method & Loop / unfinished & Incoherent \\", r"\midrule"]
    for bi, block in enumerate(jblocks):
        if bi:
            T.append(r"\midrule")
        for m, label in block:
            r, flu = JROW[m], JR[m][1]
            T.append(f"{label + star(m):<16} & {fx(r['rule_correct_pct'], 1)} & {fx(flu[0], 2)} {{\\scriptsize [{fx(flu[1], 2)}, {fx(flu[2], 2)}]}} & "
                     f"{fx(r['score_if_correct'], 2)} & {r['unearned_of_correct']} & {fx(r['score_if_wrong'], 2)} & "
                     + " & ".join(fx(r[f"err_{k}_pct"], 1) for k in ERROR_COLUMNS) + " \\\\")
    within = "all within 1 point" if rt["score_within1_pct"] == 100 else f"{pct(rt['score_within1_pct'])}\\% within 1 point"
    T += [r"\bottomrule", r"\end{tabular}%", "}",
          r"""\caption{LLM-judge analysis (Claude Sonnet 4.6) of one sampled answer per question on AfriMGSM-sw (200 questions, seed 42).
\textit{Correct}: \% of answers with a correct final answer (rule-based grader).
\textit{Swahili fluency} (1--5), mean with 95\% bootstrap CI: 1 = no meaningful Swahili (e.g.\ English only),
2 = largely broken, 3 = understandable with frequent errors, 4 = minor errors, 5 = natural.
\textit{Score} (1--5): reasoning quality, combining the rule-based correctness with the judge's checklist on the
reasoning; shown separately for correct and wrong answers.
\textit{Unearned correct}: correct final answers whose reasoning does not support them (score $\leq 2$).
\textit{Error type}: the judge's main failure category for wrong answers; the remainder are arithmetic slips,
answer mismatches and other.
""" + f"Re-judging {rt['n']} answers gave the identical score for {pct(rt['score_identical_pct'])}\\% ({within}; weighted $\\kappa$ = {fx(rt['weighted_kappa'], 2)}) and the\n"
          + f"identical fluency for {pct(rt['fluency_identical_pct'])}\\%. $^*$One answer refused by the judge (199 judged).}}",
          r"\label{tab:judge}", r"\end{table*}", ""]
    # 6 overall judge score
    allm = [m for b in jblocks for m, _ in b]
    bsc = max((fx(JR[m][0][0], 2) for m in allm), key=float)
    bco = max(JROW[m]["rule_correct_pct"] for m in allm)
    T += [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{l c c}", r"\toprule",
          r"Method & Overall judge score $\uparrow$ & Correct (\%) $\uparrow$ \\", r"\midrule"]
    for bi, block in enumerate(jblocks):
        if bi:
            T.append(r"\midrule")
        for m, label in block:
            sc = JR[m][0]
            v = f"{fx(sc[0], 2)}"
            v = f"\\textbf{{{v}}}" if v == bsc else v
            c = f"{fx(JROW[m]['rule_correct_pct'], 1)}"
            c = f"\\textbf{{{c}}}" if JROW[m]["rule_correct_pct"] == bco else c
            T.append(f"{label + star(m):<18} & {v} {{\\scriptsize [{fx(sc[1], 2)}, {fx(sc[2], 2)}]}} & {c} \\\\")
    T += [r"\bottomrule", r"\end{tabular}",
          r"""\caption{Overall LLM-judge score (Claude Sonnet 4.6; 1--5, mean over one sampled answer for each of the
200 AfriMGSM-sw questions, seed 42) with 95\% bootstrap confidence intervals over questions, and the share of those
answers with a correct final answer (rule-based grader). The overall score combines correctness with the judge's
""" + f"checklist on the reasoning and correlates strongly with correctness ($r = {fx(corr, 2)}$).\n"
          + r"$^*$One answer refused by the judge (199 judged). Bold: best overall.}", r"\label{tab:judge_overall}", r"\end{table}", ""]
    # 7 overall judge score CI
    T += [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{l c}", r"\toprule",
          r"Ours vs.\ baseline & Overall score difference \\", r"\midrule"]
    for gi, group in enumerate([[("ours", "untrained", "our method vs.\\ Untrained"), ("ours", "copsd", "our method vs.\\ COPSD (L3)"),
                                 ("ours", "sdrrl", "our method vs.\\ SDRRL")],
                                [("sdrrl_ours", "sdrrl", "SDRRL + our RL vs.\\ SDRRL")],
                                [("pam_ours", "pasmr", "PAM + our RL vs.\\ PAM + PASMR RL"), ("pam_ours", "pam", "PAM + our RL vs.\\ PAM")]]):
        if gi:
            T.append(r"\midrule")
        for model, base, label in group:
            T.append(f"{label:<38} & {ci_tex(*JC[(model, base, 'score')], True, 2)} \\\\")
    T += [r"\bottomrule", r"\end{tabular}",
          r"""\caption{Overall judge score of our model (left of ``vs.'') minus that of the baseline (right of ``vs.''),
on the same 200 questions, with 95\% paired bootstrap confidence intervals (10{,}000 resamples).
\textbf{Bold}: ours is better and the interval excludes 0.}""", r"\label{tab:judge_overall_ci}", r"\end{table}"]
    return "\n".join(T) + "\n"


def ci_plain(d, lo, hi, nd=1):
    return f"{num(d, nd, plus=True)} {{\\scriptsize [{num(lo, nd)}, {num(hi, nd)}]}}"


def label_latex(S, C, V):
    """Label-source tables: own English vote vs. gold labels vs. corrupted votes, and vote agreement vs. gold."""
    used = [v for v in V if v["used"] == "1"]
    acc = {"ours": 100 * np.mean([int(v["vote_equals_gold"]) for v in used]), "gold": 100.0}
    for key in CORRUPTION:
        acc[key] = 100 * np.mean([int(v[f"{key}_label_equals_gold"]) for v in used])
    T = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\columnwidth}{!}{%",
         r"\begin{tabular}{l c cc cc}", r"\toprule",
         r"\multirow{2}{*}{Training label} & Label & \multicolumn{2}{c}{AfriMGSM-sw} & \multicolumn{2}{c}{MSVAMP-sw} \\",
         r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
         r" & = gold (\%) & Sw acc $\uparrow$ & Any acc $\uparrow$ & Sw acc $\uparrow$ & Any acc $\uparrow$ \\", r"\midrule"]
    rows = [("ours", "Own English vote (our method)"), ("gold", "Gold answer + gold solution"),
            ("cor02", "Own vote, 20\\% corrupted$^\\ddagger$"), ("cor04", "Own vote, 40\\% corrupted$^\\ddagger$")]
    for m, label in rows:
        cells = []
        for d in DATASETS:
            for k in ("sw_acc", "any_acc"):
                if (m, d, k) not in S:
                    cells.append("--")
                    continue
                c = cell(S, m, d, k, False)
                cells.append(c + ("$^\\dagger$" if S[(m, d, k)][1] is None else ""))
        T.append(f"{label:<40} & {fx(acc[m], 1)} & " + " & ".join(cells) + " \\\\")
    T += [r"\bottomrule", r"\end{tabular}}",
          r"""\caption{Where the answer label of our reward comes from (Qwen3-4B, gsm8k-mt3k, 300 steps, same reward and
settings otherwise). \textit{Own English vote}: our method, the majority answer of the model's own 8 English answers
(used when $\geq$5 agree; 2,783 of 2,805 questions), with its own English solution for the number-overlap term.
\textit{Gold}: the gold answer and the gold English solution instead (2,805 questions).
\textit{Label = gold}: share of training questions whose label equals the gold answer.
$^\ddagger$A seeded share of the questions gets the vote of another question with a different answer.
Mean $\pm$ std over seeds 42/43/44; $^\dagger$seed 42 only. Final checkpoint, 4096-token budget;
Sw acc and Any acc as in Table~\ref{tab:main}.}""", r"\label{tab:label_source}", r"\end{table}", ""]
    # CI
    T += [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\columnwidth}{!}{%",
          r"\begin{tabular}{l cc cc}", r"\toprule",
          r"\multirow{2}{*}{Model vs.\ baseline} & \multicolumn{2}{c}{AfriMGSM-sw} & \multicolumn{2}{c}{MSVAMP-sw} \\",
          r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
          r" & Sw acc & Any acc & Sw acc & Any acc \\", r"\midrule"]
    names = {"ours": "our method", "gold": "gold labels", "cor02": "20\\% corrupted", "cor04": "40\\% corrupted"}
    for model, base in LABEL_COMPARISONS:
        cells = []
        for d in DATASETS:
            for k in ("sw_acc", "any_acc"):
                cells.append(ci_plain(*C[(model, base, d)][k]) if (model, base, d) in C else "--")
        T.append(f"{names[model]} vs.\\ {names[base]} & " + " & ".join(cells) + " \\\\")
    T += [r"\bottomrule", r"\end{tabular}}",
          r"""\caption{Differences in points (model $-$ baseline) with 95\% paired bootstrap intervals over test items
(10{,}000 resamples), on the seeds both runs have: our method vs.\ gold labels on AfriMGSM-sw over seeds 42/43/44
(per-item scores averaged over seeds), on MSVAMP-sw seed 42; the corrupted-vote runs vs.\ our method, seed 42.}""",
          r"\label{tab:label_source_ci}", r"\end{table}", ""]
    # agreement
    by = defaultdict(list)
    for v in V:
        by[int(v["top_votes"])].append(v)
    T += [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{c r c r}", r"\toprule",
          r"English answers agreeing & Questions & Used & Vote = gold (\%) \\", r"\midrule"]
    for a in sorted(by, reverse=True):
        g = by[a]
        T.append(f"{a}/8 & {len(g):,} & {'yes' if any(v['used'] == '1' for v in g) else 'no'} & "
                 f"{fx(100 * np.mean([int(v['vote_equals_gold']) for v in g]), 1)} \\\\".replace(",", "{,}"))
    T += [r"\midrule",
          f"used ($\\geq$5/8) & {len(used):,} & & {fx(acc['ours'], 1)} \\\\".replace(",", "{,}"),
          r"\bottomrule", r"\end{tabular}",
          r"""\caption{Quality of the gold-free label: for each of the 2,805 training questions the model answers the
original English question 8 times (thinking mode, temperature 0.6); the majority answer is the label when at least 5
agree. \textit{Vote = gold}: share of those questions whose majority answer equals the gold answer (gold is used only
for this check, never in training).}""", r"\label{tab:vote_agreement}", r"\end{table}"]
    return "\n".join(T) + "\n"


def main():
    rows = load_items("--recompute" in sys.argv)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["dataset"], str(r["seed"]))].append(r)

    # per seed
    per_seed = []
    for (m, d, s), rs in groups.items():
        a = np.array([[r["sw_correct"] / r["n"], r["correct"] / r["n"], r["truncated"] / r["n"]] for r in rs])
        label = CONTROL[1] if m == CONTROL[0] else METHODS[m][0]
        per_seed.append(dict(method=m, label=label, dataset=d, seed=s, items=len(rs), samples_per_item=rs[0]["n"],
                             **metrics(a),
                             pass_any=100 * np.mean([r["correct"] > 0 for r in rs]),
                             pass_sw=100 * np.mean([r["sw_correct"] > 0 for r in rs]),
                             file=rs[0]["file"]))
    order = list(METHODS) + [CONTROL[0]]
    per_seed.sort(key=lambda r: (list(DATASETS).index(r["dataset"]), order.index(r["method"]), r["seed"]))
    write_csv("per_seed.csv", per_seed)

    # mean +- std over seeds
    summary, S = [], {}
    for d in DATASETS:
        for m in order:
            v = [r for r in per_seed if r["method"] == m and r["dataset"] == d]
            if not v:
                continue
            row = dict(method=m, label=v[0]["label"], dataset=d, seeds=len(v))
            for k in METRICS + ["pass_any", "pass_sw"]:
                x = np.array([r[k] for r in v], float)
                row[k + "_mean"] = x.mean()
                row[k + "_std"] = x.std(ddof=1) if len(x) > 1 else ""
                S[(m, d, k)] = (x.mean(), x.std(ddof=1) if len(x) > 1 else None)
            summary.append(row)
    write_csv("summary.csv", summary)

    # paired bootstrap
    ci_rows, C = [], {}
    pairs = COMPARISONS + LABEL_COMPARISONS + [("sdrrl_ours@s42", CONTROL[0])]
    seeds_of = lambda m, d: {str(r["seed"]) for r in rows if r["method"] == m and r["dataset"] == d}
    for model, base in pairs:
        for d in DATASETS:
            if base == CONTROL[0]:
                if d != "afrimgsm":
                    continue
                A = by_item([r for r in rows if r["method"] == "sdrrl_ours" and r["dataset"] == d and str(r["seed"]) == "42"])
                Bm = by_item(groups[(CONTROL[0], d, "42")])
                mlabel, blabel = "SDRRL + our RL (seed 42, 4096 tokens)", CONTROL[1] + " (seed 42)"
                seeds_used = "42"
            else:
                sa, sb = seeds_of(model, d), seeds_of(base, d)
                common = sa | sb if "-" in sa or "-" in sb else sa & sb   # the untrained model has one evaluation
                if not common or not sa or not sb:
                    continue
                A = by_item([r for r in rows if r["method"] == model and r["dataset"] == d and str(r["seed"]) in common | {"-"}])
                Bm = by_item([r for r in rows if r["method"] == base and r["dataset"] == d and str(r["seed"]) in common | {"-"}])
                mlabel, blabel = METHODS[model][0], METHODS[base][0]
                seeds_used = "/".join(sorted(common - {"-"}))
            res, n = bootstrap(A, Bm)
            C[(model, base, d)] = res
            for k in METRICS:
                diff, lo, hi = res[k]
                ci_rows.append(dict(model=mlabel, baseline=blabel, dataset=d, metric=k, diff=diff,
                                    ci_low=lo, ci_high=hi, items=n, seeds=seeds_used,
                                    significant=(lo > 0 or hi < 0)))
    write_csv("ci.csv", ci_rows)

    # judge
    JD = load_judge()
    judge_rows, JR = [], {}
    for m in JUDGED:
        ok = list(JD[m]["ok"].values())
        cor = [r for r in ok if r["rule_correct"]]
        wrong = [r for r in ok if not r["rule_correct"]]
        sc, flu = mean_ci([r["score"] for r in ok]), mean_ci([r["swahili_fluency"] for r in ok])
        errs = Counter(r["error_category"] for r in wrong)
        JR[m] = (sc, flu, ok)
        judge_rows.append(dict(
            method=m, label=METHODS[m][0], seed=42 if m != "untrained" else "-", judged=len(ok),
            not_judged=N_JUDGE_ITEMS - len(ok),
            **{f"err_{k}_pct": round(100 * sum(errs[c] for c in cats) / len(wrong), 6) for k, cats in ERROR_COLUMNS.items()},
            unearned_of_correct=f"{sum(r['score'] <= 2 for r in cor)}/{len(cor)}",
            score_mean=round(sc[0], 3), score_ci_low=round(sc[1], 3), score_ci_high=round(sc[2], 3),
            fluency_mean=round(flu[0], 3), fluency_ci_low=round(flu[1], 3), fluency_ci_high=round(flu[2], 3),
            rule_correct_pct=round(100 * len(cor) / len(ok), 6),
            score_if_correct=round(np.mean([r["score"] for r in cor]), 4) if cor else "",
            score_if_wrong=round(np.mean([r["score"] for r in wrong]), 4) if wrong else "",
            unearned_correct=sum(r["score"] <= 2 for r in cor),
            fluency_if_correct=round(np.mean([r["swahili_fluency"] for r in cor]), 3) if cor else "",
            score_dist_1to5=" ".join(str(sum(r["score"] == v for r in ok)) for v in range(1, 6)),
            fluency_dist_1to5=" ".join(str(sum(r["swahili_fluency"] == v for r in ok)) for v in range(1, 6)),
            top_errors_when_wrong="; ".join(f"{e} {100 * c / len(wrong):.0f}%" for e, c in errs.most_common(3)),
            rubric=ok[0]["rubric"], judge_model=ok[0]["judge_model"],
            cost_usd=round(sum(r.get("cost_usd") or 0 for r in JD[m]["all"]), 2),
            file=str(judge_file(m).relative_to(REPO))))
    write_csv("judge.csv", judge_rows)
    judge_ci, JC = [], {}
    for model, base in COMPARISONS:
        for key in ("score", "swahili_fluency"):
            d, lo, hi, n = paired(JD[model]["ok"], JD[base]["ok"], key)
            JC[(model, base, key)] = (d, lo, hi)
            judge_ci.append(dict(model=METHODS[model][0], baseline=METHODS[base][0], metric=key, diff=round(d, 3),
                                 ci_low=round(lo, 3), ci_high=round(hi, 3), items=n, significant=(lo > 0 or hi < 0)))
    write_csv("judge_ci.csv", judge_ci)

    # judge-wide numbers for the captions
    allj = [r for m in JUDGED for r in JD[m]["ok"].values()]
    corr = float(np.corrcoef([r["score"] for r in allj], [float(r["rule_correct"]) for r in allj])[0, 1])
    rt = retest_stats()
    write_csv("judge_extra.csv", [dict(score_vs_correct_pearson_r=round(corr, 4), **{f"retest_{k}": round(v, 4) for k, v in rt.items()})])
    V = load_votes("--votes" in sys.argv)
    tex = latex(S, C, JR, JC, {r["method"]: r for r in judge_rows}, corr, rt) + "\n" + label_latex(S, C, V)
    (OUT / "tables.tex").write_text(tex)

    # console summary
    for d, title in DATASETS.items():
        print(f"\n{title}\n| Method | seeds | Sw acc | Any acc | Sw share | Trunc |\n|---|---|---|---|---|---|")
        for r in summary:
            if r["dataset"] == d:
                f = lambda k: fx(r[k + "_mean"], 1) + (f" ± {fx(r[k + '_std'], 1)}" if r[k + "_std"] != "" else "")
                print(f"| {r['label']} | {r['seeds']} | " + " | ".join(f(k) for k in METRICS) + " |")
    print("\n| Model vs. baseline | dataset | ΔSw acc | ΔAny acc | ΔSw share | ΔTrunc |\n|---|---|---|---|---|---|")
    for (model, base, d), res in C.items():
        ml = "SDRRL + our RL s42" if model == "sdrrl_ours@s42" else METHODS[model][0]
        bl = CONTROL[1] if base == CONTROL[0] else METHODS[base][0]
        print(f"| {ml} vs. {bl} | {d} | " + " | ".join(f"{num(res[k][0], 1, True)} [{fx(res[k][1], 1)}, {fx(res[k][2], 1)}]".replace("$-$", "-") for k in METRICS) + " |")
    print("\n| Method | judged | score | fluency | correct % | unearned |\n|---|---|---|---|---|---|")
    for r in judge_rows:
        print(f"| {r['label']} | {r['judged']} | {r['score_mean']:.2f} [{r['score_ci_low']:.2f}, {r['score_ci_high']:.2f}] | "
              f"{r['fluency_mean']:.2f} [{r['fluency_ci_low']:.2f}, {r['fluency_ci_high']:.2f}] | {r['rule_correct_pct']} | {r['unearned_correct']} |")


if __name__ == "__main__":
    main()
