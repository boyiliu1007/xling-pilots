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
}
# Budget control (PREREGISTRATION 2026-11-29): SDRRL seed 42 decoded with 8192 new tokens instead of 4096.
CONTROL = ("sdrrl_8192", "SDRRL, 8192-token budget", R / "decode/sdrrl__gsm8k-mt3k__exact__s42__L0-len8192/eval/step1108_test.jsonl")
DATASETS = {"afrimgsm": "AfriMGSM-sw", "msvamp": "MSVAMP-sw"}
# (model, baseline): the CI rows, read "model vs. baseline", difference = model - baseline
COMPARISONS = [("ours", "untrained"), ("ours", "copsd"), ("ours", "sdrrl"),
               ("sdrrl_ours", "sdrrl"), ("pam_ours", "pam"), ("pam_ours", "pasmr")]
# row groups of the main table; the best value of each column is bold within a group
GROUPS = [["untrained", "copsd", "sdrrl", "ours"], ["sdrrl", "sdrrl_ours"], ["pam", "pasmr", "pam_ours"]]
METRICS = ["sw_acc", "any_acc", "sw_share", "trunc"]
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
            for s in (["-"] if m == "untrained" else SEEDS):
                yield m, d, s, eval_file(m, d, s)


def item_rows(path):
    from votedistill.exp2.grpo import lid_fraction
    for line in open(path):
        r = json.loads(line)
        sw = [bool(c) and lid_fraction(o) >= LID_MIN for c, o in zip(r["correct"], r["outputs"])]
        yield dict(item=r["item"], n=len(r["correct"]), sw_correct=sum(sw), correct=sum(map(bool, r["correct"])),
                   truncated=sum(map(bool, r["truncated"])))


def load_items(recompute):
    path = OUT / "items.csv"
    if path.exists() and not recompute:
        rows = list(csv.DictReader(open(path)))
    else:
        rows = []
        todo = list(runs()) + [(CONTROL[0], "afrimgsm", 42, CONTROL[2])]
        for i, (m, d, s, f) in enumerate(todo):
            print(f"[{i + 1}/{len(todo)}] language check {f.relative_to(REPO)}", file=sys.stderr)
            rows += [dict(method=m, dataset=d, seed=s, file=str(f.relative_to(REPO)), **x) for x in item_rows(f)]
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        for k in ("item", "n", "sw_correct", "correct", "truncated"):
            r[k] = int(r[k])
    return rows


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
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- judge
def judge_file(method):
    _, run, step = METHODS[method]
    return J / ("L0/base_test.jsonl" if method == "untrained" else f"{run.format(s=42)}/step{step}_test.jsonl")


def load_judge():
    out = {}
    for m in METHODS:
        recs = [json.loads(l) for l in open(judge_file(m))]
        out[m] = {"ok": {r["item"]: r for r in recs if r["status"] == "ok"}, "all": recs}
    return out


def mean_ci(x, rng):
    x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), size=(N_BOOT, len(x)))].mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def paired(model, base, key):
    items = sorted(set(model) & set(base))
    d = np.array([model[i][key] - base[i][key] for i in items], float)
    b = d[np.random.default_rng(BOOT_SEED).integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
    return d.mean(), *np.percentile(b, [2.5, 97.5]), len(items)


# ---------------------------------------------------------------- LaTeX
def pm(m, s):
    return f"{m:.1f}" if s is None else f"{m:.1f}{{\\scriptsize$\\pm${s:.1f}}}"


def ci_cell(d, lo, hi, higher_better, nd=1):
    win = (lo > 0) if higher_better else (hi < 0)
    v = f"{d:+.{nd}f}"
    return (f"\\textbf{{{v}}}" if win else v) + f" {{\\scriptsize [{lo:.{nd}f}, {hi:.{nd}f}]}}"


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
                             **{k: round(v, 4) for k, v in metrics(a).items()},
                             pass_any=round(100 * np.mean([r["correct"] > 0 for r in rs]), 4),
                             pass_sw=round(100 * np.mean([r["sw_correct"] > 0 for r in rs]), 4),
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
                row[k + "_mean"] = round(x.mean(), 4)
                row[k + "_std"] = round(x.std(ddof=1), 4) if len(x) > 1 else ""
                S[(m, d, k)] = (x.mean(), x.std(ddof=1) if len(x) > 1 else None)
            summary.append(row)
    write_csv("summary.csv", summary)

    # paired bootstrap
    ci_rows, C = [], {}
    pairs = COMPARISONS + [("sdrrl_ours@s42", CONTROL[0])]
    for model, base in pairs:
        for d in DATASETS:
            if base == CONTROL[0]:
                if d != "afrimgsm":
                    continue
                A = by_item([r for r in rows if r["method"] == "sdrrl_ours" and r["dataset"] == d and str(r["seed"]) == "42"])
                Bm = by_item(groups[(CONTROL[0], d, "42")])
                mlabel, blabel = "SDRRL + our RL (seed 42, 4096 tokens)", CONTROL[1] + " (seed 42)"
            else:
                A = by_item([r for r in rows if r["method"] == model and r["dataset"] == d])
                Bm = by_item([r for r in rows if r["method"] == base and r["dataset"] == d])
                mlabel, blabel = METHODS[model][0], METHODS[base][0]
            res, n = bootstrap(A, Bm)
            C[(model, base, d)] = res
            for k in METRICS:
                diff, lo, hi = res[k]
                ci_rows.append(dict(model=mlabel, baseline=blabel, dataset=d, metric=k, diff=round(diff, 2),
                                    ci_low=round(lo, 2), ci_high=round(hi, 2), items=n,
                                    significant=(lo > 0 or hi < 0)))
    write_csv("ci.csv", ci_rows)

    # judge
    JD = load_judge()
    rng = np.random.default_rng(BOOT_SEED)
    judge_rows, JR = [], {}
    for m in METHODS:
        ok = list(JD[m]["ok"].values())
        cor = [r for r in ok if r["rule_correct"]]
        wrong = [r for r in ok if not r["rule_correct"]]
        sc, flu = mean_ci([r["score"] for r in ok], rng), mean_ci([r["swahili_fluency"] for r in ok], rng)
        errs = Counter(r["error_category"] for r in wrong)
        JR[m] = (sc, flu, ok)
        judge_rows.append(dict(
            method=m, label=METHODS[m][0], seed=42 if m != "untrained" else "-", judged=len(ok),
            not_judged=len(JD[m]["all"]) - len(ok),
            score_mean=round(sc[0], 3), score_ci_low=round(sc[1], 3), score_ci_high=round(sc[2], 3),
            fluency_mean=round(flu[0], 3), fluency_ci_low=round(flu[1], 3), fluency_ci_high=round(flu[2], 3),
            rule_correct_pct=round(100 * len(cor) / len(ok), 1),
            score_if_correct=round(np.mean([r["score"] for r in cor]), 3) if cor else "",
            score_if_wrong=round(np.mean([r["score"] for r in wrong]), 3) if wrong else "",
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

    # LaTeX
    tex = ["% Generated by results/final/make_tables.py -- do not edit by hand.",
           "% needs \\usepackage{booktabs,graphicx}; define \\newcommand{\\ours}{our RL} (or similar)", ""]
    best = {}
    for g in GROUPS:
        for d in DATASETS:
            for k in METRICS:
                vals = {m: S[(m, d, k)][0] for m in g}
                pick = max if HIGHER_BETTER[k] else min
                b = pick(vals.values())
                for m in g:
                    if abs(vals[m] - b) < 1e-9:
                        best.setdefault((tuple(g), m, d, k), True)
    tex += ["\\begin{table*}[t]", "\\centering", "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lcccccccc}", "\\toprule",
            " & \\multicolumn{4}{c}{AfriMGSM-sw} & \\multicolumn{4}{c}{MSVAMP-sw} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
            "Method & Sw acc $\\uparrow$ & Any acc $\\uparrow$ & Sw share $\\uparrow$ & Trunc $\\downarrow$ "
            "& Sw acc $\\uparrow$ & Any acc $\\uparrow$ & Sw share $\\uparrow$ & Trunc $\\downarrow$ \\\\", "\\midrule"]
    for gi, g in enumerate(GROUPS):
        if gi:
            tex.append("\\midrule")
        for m in g:
            cells = []
            for d in DATASETS:
                for k in METRICS:
                    c = pm(*S[(m, d, k)])
                    cells.append(f"\\textbf{{{c}}}" if best.get((tuple(g), m, d, k)) else c)
            tex.append(f"{METHODS[m][0]} & " + " & ".join(cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}}",
            "\\caption{Qwen3-4B, final checkpoints, mean$\\pm$std over seeds 42/43/44 (the untrained model is one "
            "evaluation). AfriMGSM-sw TEST: 200 questions $\\times$ 12 sampled answers; MSVAMP-sw: 1000 $\\times$ 4; "
            "temperature 1.0, top-p 0.95, thinking mode, 4096 new tokens. Sw acc: correct and $\\geq$70\\% of the prose "
            "Swahili (lingua); Any acc: correct in any language; Sw share = Sw acc / Any acc; Trunc: answers cut at "
            "the token budget. Bold: best within each block (the SDRRL row is repeated as the baseline of the second block).}",
            "\\label{tab:main}", "\\end{table*}", ""]
    tex += ["\\begin{table*}[t]", "\\centering", "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lcccccccc}", "\\toprule",
            " & \\multicolumn{4}{c}{AfriMGSM-sw} & \\multicolumn{4}{c}{MSVAMP-sw} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
            "Model vs.\\ baseline & $\\Delta$Sw acc & $\\Delta$Any acc & $\\Delta$Sw share & $\\Delta$Trunc "
            "& $\\Delta$Sw acc & $\\Delta$Any acc & $\\Delta$Sw share & $\\Delta$Trunc \\\\", "\\midrule"]
    for model, base in COMPARISONS:
        cells = [ci_cell(*C[(model, base, d)][k], HIGHER_BETTER[k]) for d in DATASETS for k in METRICS]
        tex.append(f"{METHODS[model][0]} vs.\\ {METHODS[base][0]} & " + " & ".join(cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}}",
            "\\caption{Difference model $-$ baseline in points, with a 95\\% paired bootstrap interval over questions "
            "(each question's rate averaged over the three seeds first; 10{,}000 resamples; Sw share resampled as a "
            "ratio of means). Bold: the interval excludes 0 in the model's favour (for Trunc, lower is better).}",
            "\\label{tab:ci}", "\\end{table*}", ""]
    tex += ["\\begin{table}[t]", "\\centering", "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{lcccc}", "\\toprule",
            "Method & Judge score (1--5) $\\uparrow$ & Sw fluency (1--5) $\\uparrow$ & Correct (\\%) & Unearned \\\\",
            "\\midrule"]
    for gi, g in enumerate([["untrained", "copsd", "sdrrl", "ours"], ["sdrrl_ours"], ["pam", "pasmr", "pam_ours"]]):
        if gi:
            tex.append("\\midrule")
        for m in g:
            sc, flu, ok = JR[m]
            row = next(r for r in judge_rows if r["method"] == m)
            star = "$^*$" if row["not_judged"] else ""
            tex.append(f"{METHODS[m][0]}{star} & {sc[0]:.2f} {{\\scriptsize [{sc[1]:.2f}, {sc[2]:.2f}]}} & "
                       f"{flu[0]:.2f} {{\\scriptsize [{flu[1]:.2f}, {flu[2]:.2f}]}} & {row['rule_correct_pct']:.1f} & "
                       f"{row['unearned_correct']} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}}",
            "\\caption{LLM judge (Claude Sonnet 4.6, rubric " + judge_rows[0]["rubric"] + "): seed 42, AfriMGSM-sw TEST, "
            "200 questions, first sampled answer each. Judge score: 1--5 from a checklist of the reasoning; Sw fluency: "
            "1--5. Brackets: 95\\% bootstrap interval over questions. Correct: rule-based answer check. Unearned: correct "
            "answers the judge scored $\\leq$2. $^*$One answer refused by the judge (199 judged).}",
            "\\label{tab:judge}", "\\end{table}", ""]
    tex += ["\\begin{table}[t]", "\\centering", "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{lcc}", "\\toprule",
            "Model vs.\\ baseline & $\\Delta$Judge score & $\\Delta$Sw fluency \\\\", "\\midrule"]
    for model, base in COMPARISONS:
        tex.append(f"{METHODS[model][0]} vs.\\ {METHODS[base][0]} & "
                   f"{ci_cell(*JC[(model, base, 'score')], True, 2)} & {ci_cell(*JC[(model, base, 'swahili_fluency')], True, 2)} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}}",
            "\\caption{LLM judge, model $-$ baseline on the same questions, 95\\% paired bootstrap interval. Bold: the "
            "interval excludes 0 in the model's favour.}", "\\label{tab:judge-ci}", "\\end{table}"]
    (OUT / "tables.tex").write_text("\n".join(tex) + "\n")

    # console summary
    for d, title in DATASETS.items():
        print(f"\n{title}\n| Method | seeds | Sw acc | Any acc | Sw share | Trunc |\n|---|---|---|---|---|---|")
        for r in summary:
            if r["dataset"] == d:
                f = lambda k: f"{r[k + '_mean']:.1f}" + (f" ± {r[k + '_std']:.1f}" if r[k + "_std"] != "" else "")
                print(f"| {r['label']} | {r['seeds']} | " + " | ".join(f(k) for k in METRICS) + " |")
    print("\n| Model vs. baseline | dataset | ΔSw acc | ΔAny acc | ΔSw share | ΔTrunc |\n|---|---|---|---|---|---|")
    for (model, base, d), res in C.items():
        ml = "SDRRL + our RL s42" if model == "sdrrl_ours@s42" else METHODS[model][0]
        bl = CONTROL[1] if base == CONTROL[0] else METHODS[base][0]
        print(f"| {ml} vs. {bl} | {d} | " + " | ".join(f"{res[k][0]:+.1f} [{res[k][1]:.1f}, {res[k][2]:.1f}]" for k in METRICS) + " |")
    print("\n| Method | judged | score | fluency | correct % | unearned |\n|---|---|---|---|---|---|")
    for r in judge_rows:
        print(f"| {r['label']} | {r['judged']} | {r['score_mean']:.2f} [{r['score_ci_low']:.2f}, {r['score_ci_high']:.2f}] | "
              f"{r['fluency_mean']:.2f} [{r['fluency_ci_low']:.2f}, {r['fluency_ci_high']:.2f}] | {r['rule_correct_pct']} | {r['unearned_correct']} |")


if __name__ == "__main__":
    main()
