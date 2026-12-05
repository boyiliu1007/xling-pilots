"""Qualitative analysis of the final models (AfriMGSM-sw TEST), from the files already on this branch: no GPU, no API.

    BASE_MODEL=Qwen/Qwen3-4B python results/final/qualitative/make_qualitative.py            # reuses outputs.csv
    ... --recompute    redo the per-answer text checks (lingua over thinking and final answer: slow)

Writes into results/final/qualitative/:
    outputs.csv        one row per sampled answer (method, seed, item, sample): correct, truncated, words, loop,
                       top-word share, robust_sw, Swahili share of the thinking and of the final answer
    degeneration.csv   per method (mean over seeds 42/43/44): the same checks as rates
    reasoning.csv      LLM judge (seed 42, sample 0): reasoning correct/wrong x answer correct/wrong (the proposal's
                       qualitative analysis), main and strict definition
    transitions.csv    LLM judge (seed 42, sample 0), SFT model -> SFT + RL on the same question: what was fixed,
                       what was broken, by the judge's error category
    candidates.csv     every question that meets an example rule below
    examples.md        one worked example per rule: question (Swahili + English), both answers, judge comments
    tables.tex         degeneration table and transition table
"""
import csv
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
_spec = importlib.util.spec_from_file_location("make_tables", HERE.parent / "make_tables.py")
mt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mt)

METHODS = ["untrained", "copsd", "sdrrl", "ours", "sdrrl_ours", "pam", "pasmr", "pam_ours"]
LABEL = {"untrained": "Untrained", "copsd": "COPSD (L3)", "sdrrl": "SDRRL", "ours": "our method",
         "sdrrl_ours": "SDRRL + our RL", "pam": "PAM", "pasmr": "PAM + PASMR RL", "pam_ours": "PAM + our RL"}
# row names in the paper's tables (second-stage rows indented under their SFT model)
TEX_NAME = {"untrained": "Untrained", "copsd": "COPSD (L3)", "ours": "our method", "sdrrl": "SDRRL",
            "sdrrl_ours": r"\quad + our RL", "pam": "PAM", "pasmr": r"\quad + PASMR RL", "pam_ours": r"\quad + our RL"}
# (before, after): the same SFT model before and after an RL stage; the base model before and after ours
PAIRS = [("sdrrl", "sdrrl_ours"), ("pam", "pam_ours"), ("pam", "pasmr"), ("untrained", "ours")]
LOOP_N, LOOP_MIN = 10, 4          # a loop: some 10-word sequence occurs >= 4 times
CATS = {"misread_question": "Misread", "wrong_method": "Wrong method", "repetition_loop": "Loop / unfinished",
        "unfinished": "Loop / unfinished", "incoherent_text": "Incoherent"}


def split_think(text):
    """(thinking, final answer). Without </think> (cut off) everything is thinking."""
    if "</think>" in text:
        a, b = text.split("</think>", 1)
        return a.replace("<think>", ""), b
    return text.replace("<think>", ""), ""


def is_loop(text):
    w = text.split()
    if len(w) < LOOP_N * LOOP_MIN:
        return False
    c = Counter(tuple(w[i:i + LOOP_N]) for i in range(len(w) - LOOP_N + 1))
    return c.most_common(1)[0][1] >= LOOP_MIN


def top_word_share(text):
    w = re.findall(r"[^\W\d_]{2,}", text.lower())
    return Counter(w).most_common(1)[0][1] / len(w) if w else 0.0


def check(text):
    from votedistill.exp2.grpo import lid_fraction, robust_sw
    think, final = split_think(text)
    return dict(words=len(text.split()), loop=int(is_loop(text)), top_word_share=round(top_word_share(text), 4),
                robust_sw=int(bool(robust_sw(text))), lid_all=round(lid_fraction(text), 4),
                lid_think=round(lid_fraction(think), 4) if think.strip() else "",
                lid_final=round(lid_fraction(final), 4) if final.strip() else "")


def files():
    for m in METHODS:
        for s in (["-"] if m == "untrained" else mt.SEEDS):
            yield m, s, mt.eval_file(m, "afrimgsm", s)


def load_outputs(recompute):
    path = HERE / "outputs.csv"
    if path.exists() and not recompute:
        return list(csv.DictReader(open(path)))
    rows = []
    todo = list(files())
    for i, (m, s, f) in enumerate(todo):
        print(f"[{i + 1}/{len(todo)}] {f.relative_to(REPO)}", file=sys.stderr)
        for line in open(f):
            r = json.loads(line)
            for k, (o, c, t) in enumerate(zip(r["outputs"], r["correct"], r["truncated"])):
                rows.append(dict(method=m, seed=s, item=r["item"], sample=k, correct=int(bool(c)), truncated=int(bool(t)),
                                 **check(o)))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return list(csv.DictReader(open(path)))


def write(name, rows):
    with open(HERE / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def f(x, nd=1):
    return mt.fx(x, nd)


def degeneration(rows):
    """Per method, the mean over seeds of per-seed rates (the untrained model: one evaluation)."""
    per = defaultdict(list)
    for r in rows:
        per[(r["method"], r["seed"])].append(r)
    out = []
    for m in METHODS:
        seeds = [s for (mm, s) in per if mm == m]
        vals = defaultdict(list)
        for s in seeds:
            rs = per[(m, s)]
            fin = [r for r in rs if r["lid_final"] != ""]
            think = [r for r in rs if r["lid_think"] != ""]
            vals["repetitive"].append(100 * np.mean([int(r["loop"]) for r in rs]))
            vals["loop"].append(100 * np.mean([int(r["loop"]) and int(r["truncated"]) for r in rs]))   # stuck: repeats until cut off
            vals["truncated"].append(100 * np.mean([int(r["truncated"]) for r in rs]))
            vals["think_sw"].append(100 * np.mean([float(r["lid_think"]) >= mt.LID_MIN for r in think]))
            vals["think_en_mostly"].append(100 * np.mean([float(r["lid_think"]) < 0.3 for r in think]))
            vals["final_sw"].append(100 * np.mean([float(r["lid_final"]) >= mt.LID_MIN for r in fin]) if fin else np.nan)
            vals["lid_ok"].append(100 * np.mean([float(r["lid_all"]) >= mt.LID_MIN for r in rs]))
            ok = [r for r in rs if float(r["lid_all"]) >= mt.LID_MIN]
            vals["lid_ok_not_robust"].append(100 * np.mean([int(r["robust_sw"]) == 0 for r in ok]) if ok else np.nan)
            vals["top_word_share"].append(100 * np.mean([float(r["top_word_share"]) for r in rs]))
            vals["words"].append(np.median([int(r["words"]) for r in rs]))
        out.append(dict(method=m, label=LABEL[m], seeds=len(seeds), **{k: float(np.nanmean(v)) for k, v in vals.items()}))
    return out


# ---------------------------------------------------------------- judge transitions
def judged(m):
    return {r["item"]: r for r in map(json.loads, open(mt.judge_file(m))) if r["status"] == "ok"}


def outcome(r):
    return "Correct" if r["rule_correct"] else CATS.get(r["error_category"], "Other")


def transitions():
    out = []
    for a, b in PAIRS:
        A, B = judged(a), judged(b)
        items = sorted(set(A) & set(B))
        fixed = Counter(outcome(A[i]) for i in items if not A[i]["rule_correct"] and B[i]["rule_correct"])
        broken = Counter(outcome(B[i]) for i in items if A[i]["rule_correct"] and not B[i]["rule_correct"])
        both_wrong = sum(not A[i]["rule_correct"] and not B[i]["rule_correct"] for i in items)
        same_cat = sum(not A[i]["rule_correct"] and not B[i]["rule_correct"] and outcome(A[i]) == outcome(B[i]) for i in items)
        out.append(dict(before=LABEL[a], after=LABEL[b], items=len(items),
                        correct_before=sum(A[i]["rule_correct"] for i in items), correct_after=sum(B[i]["rule_correct"] for i in items),
                        fixed=sum(fixed.values()), **{f"fixed_from_{k}": fixed.get(k, 0) for k in ["Loop / unfinished", "Misread", "Wrong method", "Incoherent", "Other"]},
                        broken=sum(broken.values()), **{f"broken_to_{k}": broken.get(k, 0) for k in ["Loop / unfinished", "Misread", "Wrong method", "Incoherent", "Other"]},
                        both_wrong=both_wrong, both_wrong_same_category=same_cat))
    return out


# ---------------------------------------------------------------- reasoning x answer (proposal's qualitative analysis)
def reasoning_ok(r, strict=False):
    """Correct reasoning (judge checklist): understood the problem AND every needed step correct; the main definition
    also allows exactly one small slip (one arithmetic, unit or rounding error), the strict one does not."""
    return r["understood_problem"] == "yes" and r["steps"] in (("all_correct",) if strict else ("all_correct", "minor_slip"))


def reasoning_distribution():
    out = []
    for m in METHODS:
        J = list(judged(m).values())
        for strict in (False, True):
            c = Counter((reasoning_ok(r, strict), bool(r["rule_correct"])) for r in J)
            n = len(J)
            out.append(dict(method=m, label=LABEL[m], definition="strict" if strict else "main", judged=n,
                            correct_reasoning_correct_answer=c[(True, True)], wrong_reasoning_correct_answer=c[(False, True)],
                            correct_reasoning_wrong_answer=c[(True, False)], wrong_reasoning_wrong_answer=c[(False, False)],
                            **{f"{k}_pct": 100 * v / n for k, v in [("crca", c[(True, True)]), ("wrca", c[(False, True)]),
                                                                    ("crwa", c[(True, False)]), ("wrwa", c[(False, False)])]}))
    return out


def reasoning_latex(rd):
    T = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\columnwidth}{!}{%",
         r"\begin{tabular}{l cccc}", r"\toprule",
         r" & \multicolumn{2}{c}{Correct answer} & \multicolumn{2}{c}{Wrong answer} \\",
         r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
         r"Method & Correct reasoning $\uparrow$ & Wrong reasoning $\downarrow$ & Correct reasoning & Wrong reasoning $\downarrow$ \\",
         r"\midrule"]
    R = {r["method"]: r for r in rd if r["definition"] == "main"}
    star = lambda m: "$^*$" if R[m]["judged"] < 200 else ""
    for bi, block in enumerate([["untrained", "copsd", "ours"], ["sdrrl", "sdrrl_ours"], ["pam", "pasmr", "pam_ours"]]):
        if bi:
            T.append(r"\midrule")
        for m in block:
            r = R[m]
            T.append(f"{TEX_NAME[m]}{star(m)} & "
                     + " & ".join(f(r[k + "_pct"]) for k in ("crca", "wrca", "crwa", "wrwa")) + " \\\\")
    T += [r"\bottomrule", r"\end{tabular}}",
          r"""\caption{Reasoning versus answer (\% of answers; LLM judge, seed 42, first sampled answer of each of the
200 AfriMGSM-sw questions). \textit{Correct answer}: rule-based grader. \textit{Correct reasoning}: the judge says the
model understood the problem and every needed step is correct, allowing at most one small slip (one arithmetic, unit
or rounding error). Requiring no slip at all changes no cell by more than 1.5 points (\texttt{reasoning.csv}).
$^*$One answer refused by the judge (199 judged).}""", r"\label{tab:qual_reasoning}", r"\end{table}", ""]
    return T


# ---------------------------------------------------------------- examples
def questions():
    from votedistill.data import load_afrimgsm, load_split
    test = load_split()["test"]
    sw, en = load_afrimgsm("swa"), load_afrimgsm("en")
    return {i: dict(sw=sw[i]["question"], en=en[i]["question"], gold=sw[i]["answer_number"]) for i in test}   # item = AfriMGSM row


def sample0(m):
    return {json.loads(l)["item"]: json.loads(l)["outputs"][0] for l in open(mt.eval_file(m, "afrimgsm", 42 if m != "untrained" else "-"))}


RULES = [
    # (name, before, after, rule(before judge, after judge, before lid, after lid), what it shows)
    ("finishes instead of looping", "sdrrl", "sdrrl_ours",
     lambda A, B, la, lb: outcome(A) == "Loop / unfinished" and B["rule_correct"] and lb >= 0.7 and B["score"] >= 4,
     "SDRRL runs out of budget (loop / unfinished); after our RL the same question is solved, in Swahili."),
    ("stays in Swahili", "sdrrl", "sdrrl_ours",
     lambda A, B, la, lb: A["rule_correct"] and la < 0.7 and B["rule_correct"] and lb >= 0.7,
     "SDRRL is right but reasons largely outside Swahili; after our RL it is right in Swahili."),
    ("remaining failure", "sdrrl", "sdrrl_ours",
     lambda A, B, la, lb: not A["rule_correct"] and not B["rule_correct"] and B["error_category"] == "misread_question",
     "Both wrong; after our RL the answer is finished, fluent Swahili, but the question is misread."),
    ("regression", "sdrrl", "sdrrl_ours",
     lambda A, B, la, lb: A["rule_correct"] and not B["rule_correct"],
     "SDRRL is right and SDRRL + our RL is wrong (the opposite direction)."),
    ("pivot misread vs. Swahili", "pasmr", "pam_ours",
     lambda A, B, la, lb: A["error_category"] == "misread_question" and B["rule_correct"] and lb >= 0.7,
     "PASMR translates the question to English and misreads it; PAM + our RL solves it in Swahili."),
]


def excerpt(text, head=700, tail=300):
    think, final = split_think(text)
    t = think.strip()
    t = t if len(t) <= head + tail + 50 else t[:head] + f"\n[... {len(t) - head - tail} characters ...]\n" + t[-tail:]
    fin = final.strip()
    fin = fin if len(fin) <= 900 else fin[:900] + " [...]"
    return f"<think>\n{t}\n</think>\n{fin}" if final else f"<think>\n{t}\n[cut off at the token budget: no final answer]"


def examples():
    from votedistill.exp2.grpo import lid_fraction
    Q = questions()
    cand, md = [], ["# Qualitative examples (AfriMGSM-sw TEST, seed 42, first sampled answer)", "",
                    "Picked by the fixed rules in `make_qualitative.py` (all candidates in `candidates.csv`); per rule the "
                    "candidate with the shortest pair of answers is shown (for \"stays in Swahili\": the largest gain in Swahili share). Judge = Claude Sonnet 4.6 (rubric in "
                    "`votedistill/judge.py`). Swahili share = lingua over the prose (math removed).", ""]
    texts = {}
    for name, a, b, rule, what in RULES:
        A, B = judged(a), judged(b)
        TA, TB = texts.setdefault(a, sample0(a)), texts.setdefault(b, sample0(b))
        hits = []
        for i in sorted(set(A) & set(B)):
            la, lb = lid_fraction(TA[i]), lid_fraction(TB[i])
            if rule(A[i], B[i], la, lb):
                # shortest pair shown; for the language rule, the largest gain in Swahili share
                key = -(lb - la) if name == "stays in Swahili" else len(TA[i]) + len(TB[i])
                hits.append((key, i, la, lb))
                cand.append(dict(rule=name, before=LABEL[a], after=LABEL[b], item=i, gold=Q[i]["gold"],
                                 before_pred=A[i]["pred"], after_pred=B[i]["pred"],
                                 before_category=A[i]["error_category"], after_category=B[i]["error_category"],
                                 before_score=A[i]["score"], after_score=B[i]["score"],
                                 before_fluency=A[i]["swahili_fluency"], after_fluency=B[i]["swahili_fluency"],
                                 before_sw_share=round(la, 3), after_sw_share=round(lb, 3),
                                 chars=len(TA[i]) + len(TB[i])))
        md += [f"## {name} ({LABEL[a]} → {LABEL[b]}): {len(hits)} of 200 questions", "", what, ""]
        if not hits:
            md += ["(no question meets this rule)", ""]
            continue
        _, i, la, lb = min(hits)
        md += [f"**Question {i}** (gold answer {Q[i]['gold']})", "", f"> Swahili: {Q[i]['sw']}", ">",
               f"> English: {Q[i]['en']}", ""]
        for m, J, T, l in [(a, A, TA, la), (b, B, TB, lb)]:
            j = J[i]
            md += [f"### {LABEL[m]}: answer {j['pred']} ({'correct' if j['rule_correct'] else 'wrong'}), judge score "
                   f"{j['score']}/5, fluency {j['swahili_fluency']}/5, error `{j['error_category']}`, Swahili share "
                   f"{l:.2f}, {len(T[i].split())} words", "", "```", excerpt(T[i]), "```", "",
                   f"*Judge:* {j['analysis'].strip()}", ""]
    write("candidates.csv", cand)
    (HERE / "examples.md").write_text("\n".join(md) + "\n")


# ---------------------------------------------------------------- LaTeX
def latex(deg, tr, rd):
    T = ["% Generated by results/final/qualitative/make_qualitative.py -- do not edit by hand.", ""] + reasoning_latex(rd) + [
         r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{l ccc ccc c}", r"\toprule",
         r" & \multicolumn{3}{c}{Degeneration} & \multicolumn{3}{c}{Language} & \\",
         r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
         r"Method & Trunc.\ $\downarrow$ & Loop $\downarrow$ & Top word (\%) $\downarrow$ & Thinking Sw $\uparrow$ & "
         r"Thinking En $\downarrow$ & Sw, not robust $\downarrow$ & Words \\", r"\midrule"]
    blocks = [["untrained", "copsd", "sdrrl", "ours"], ["sdrrl", "sdrrl_ours"], ["pam", "pasmr", "pam_ours"]]
    D = {d["method"]: d for d in deg}
    for bi, block in enumerate(blocks):
        if bi:
            T.append(r"\midrule")
        for m in block:
            d = D[m]
            T.append(f"{LABEL[m]} & {f(d['truncated'])} & {f(d['loop'])} & {f(d['top_word_share'])} & {f(d['think_sw'])} & "
                     f"{f(d['think_en_mostly'])} & {'--' if np.isnan(d['lid_ok_not_robust']) else f(d['lid_ok_not_robust'])} & {f(d['words'], 0)} \\\\")
    T += [r"\bottomrule", r"\end{tabular}",
          r"""\caption{What the answers look like (AfriMGSM-sw TEST, all 12 sampled answers per question, mean over seeds
42/43/44; the untrained model is one evaluation). \textit{Trunc.}: cut off at the 4096-token budget.
\textit{Loop}: stuck in a loop, i.e.\ some 10-word sequence occurs $\geq$4 times and the answer is cut off at the budget. \textit{Top word}: share of the most frequent word among all
words (single-word spam would raise it). \textit{Thinking Sw / En}: answers whose thinking is $\geq$70\% / $<$30\%
Swahili (lingua). \textit{Sw, not robust}: of the answers that pass the $\geq$70\% Swahili check, the share that fails a
check on distinct Swahili function words (a sign of gaming the language check). \textit{Words}: median length.}""",
          r"\label{tab:qual_degeneration}", r"\end{table*}", ""]
    T += [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
          r"\begin{tabular}{l cc c cccc c c}", r"\toprule",
          r" & \multicolumn{2}{c}{Correct} & & \multicolumn{4}{c}{Fixed, by error before} & & Both \\",
          r"\cmidrule(lr){2-3} \cmidrule(lr){5-8}",
          r"Before $\rightarrow$ after & before & after & Fixed & Loop / unf. & Misread & Wrong method & Other & Broken & wrong \\",
          r"\midrule"]
    for t in tr:
        other = t["fixed_from_Incoherent"] + t["fixed_from_Other"]
        T.append(f"{t['before']} $\\rightarrow$ {t['after']} & {t['correct_before']} & {t['correct_after']} & {t['fixed']} & "
                 f"{t['fixed_from_Loop / unfinished']} & {t['fixed_from_Misread']} & {t['fixed_from_Wrong method']} & {other} & "
                 f"{t['broken']} & {t['both_wrong']} \\\\")
    T += [r"\bottomrule", r"\end{tabular}",
          r"""\caption{Question-level changes (LLM judge, seed 42, first sampled answer of each of the 200 AfriMGSM-sw
questions; correctness by the rule-based grader). \textit{Fixed}: wrong before, correct after, split by the judge's
error category before; \textit{Broken}: correct before, wrong after. Questions without a judgment for both models are left out.}""",
          r"\label{tab:qual_transitions}", r"\end{table*}"]
    (HERE / "tables.tex").write_text("\n".join(T) + "\n")


def main():
    rows = load_outputs("--recompute" in sys.argv)
    deg = degeneration(rows)
    write("degeneration.csv", deg)
    tr = transitions()
    write("transitions.csv", tr)
    rd = reasoning_distribution()
    write("reasoning.csv", rd)
    examples()
    latex(deg, tr, rd)
    for d in deg:
        print(f"{d['label']:16s} trunc {d['truncated']:5.1f} loop {d['loop']:5.1f} top {d['top_word_share']:4.1f} "
              f"thinkSw {d['think_sw']:5.1f} thinkEn {d['think_en_mostly']:5.1f} finalSw {d['final_sw']:5.1f} "
              f"notrobust {d['lid_ok_not_robust']:4.1f} words {d['words']:.0f}")
    for t in tr:
        print(t)


if __name__ == "__main__":
    main()
