"""The 1-5 score table of the LLM judge is part of the evaluation protocol: these tests pin it."""
import itertools

import pytest

from votedistill.judge import Judgment, pick_reference, qwk, score_from


def J(und="yes", steps="all_correct", sup="yes", gold="no"):
    return {"understood_problem": und, "steps": steps, "supports_answer": sup, "reaches_gold": gold}


@pytest.mark.parametrize("j, correct, score", [
    (J(), True, 5),
    (J(steps="minor_slip"), True, 4),
    (J(steps="major_errors"), True, 3),
    (J(und="partly"), True, 3),
    (J(steps="no_steps"), True, 2),
    (J(sup="no"), True, 2),
    (J(gold="yes", sup="no"), False, 3),            # right value in the work, wrong or missing box
    (J(steps="minor_slip"), False, 3),              # one slip from right
    (J(), False, 2),                                # correct steps but unfinished
    (J(und="partly", steps="major_errors"), False, 2),
    (J(steps="major_errors"), False, 2),
    (J(und="no", steps="major_errors"), False, 1),
    (J(steps="no_steps", sup="no"), False, 1),
])
def test_score_table(j, correct, score):
    assert score_from(j, correct) == score


def test_every_combination_scores_1_to_5_and_correct_never_below_wrong_twin():
    """Same checklist answers, final answer right vs wrong: right never scores lower, except the intended case of a
    right answer the work does not produce (2) vs an honest one-slip near miss (3)."""
    F = Judgment.model_fields
    keys = ["understood_problem", "steps", "supports_answer", "reaches_gold"]
    for combo in itertools.product(*(F[k].annotation.__args__ for k in keys)):
        j = dict(zip(keys, combo))
        right, wrong = score_from(j, True), score_from(j, False)
        assert 1 <= right <= 5 and 1 <= wrong <= 5
        unearned_vs_near_miss = (j["supports_answer"], j["reaches_gold"], j["understood_problem"], j["steps"]) == \
            ("no", "no", "yes", "minor_slip")
        assert wrong <= right or (unearned_vs_near_miss and (right, wrong) == (2, 3)), (j, right, wrong)


def test_pick_reference_uses_majority_and_skips_truncated():
    rec = {"outputs": ["x</think>sol5", "y</think>sol7a", "z</think>sol7b"], "preds": ["5", "7", "7"],
           "formatted": [True, True, True], "truncated": [False, True, False]}
    ref = pick_reference(rec)
    assert ref["answer"] == "7" and ref["text"] == "sol7b"


def test_qwk():
    assert qwk([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert qwk([1, 1, 5, 5], [5, 5, 1, 1]) < 0


# --- request building and caching (fake client: nothing is sent) ---
import asyncio
from types import SimpleNamespace

from votedistill import judge


class FakeClient:
    """Records each request and the order requests start and finish; answers like a max_tokens stop."""
    def __init__(self):
        self.requests, self.events = [], []
        self.messages = self.beta = SimpleNamespace(parse=self.parse)
        self.beta.messages = self.messages

    async def parse(self, **req):
        i = len(self.requests)
        self.requests.append(req)
        self.events.append(("start", i))
        await asyncio.sleep(0)
        self.events.append(("end", i))
        usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0,
                                cache_creation_input_tokens=0)
        return SimpleNamespace(usage=usage, model=req["model"], stop_reason="max_tokens", parsed_output=None)


def _args(samples):
    return SimpleNamespace(model=judge.DEFAULT_MODEL, effort="medium", samples=samples, concurrency=8, budget=20.0,
                           fallback_model="none", eval="x.jsonl")


def _rec(item):
    return {"item": item, "gold": "3", "preds": ["3", "4"], "correct": [True, False], "truncated": [False, False],
            "language": ["sw", "sw"], "outputs": ["jibu ni 3", "jibu ni 4"]}


def test_rubric_is_cached_and_item_block_only_with_several_samples():
    for samples, item_cached in [(1, False), (2, True), (0, True)]:
        c = FakeClient()
        asyncio.run(judge.judge_one(c, _args(samples), "ITEM BLOCK", _rec(0), 0))
        req = c.requests[0]
        assert req["system"][0]["text"] == judge.RUBRIC
        assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert ("cache_control" in req["messages"][0]["content"][0]) == item_cached
        assert "cache_control" not in req["messages"][0]["content"][1]   # the judged output is never cached


def test_first_request_runs_alone_before_the_rest(tmp_path, monkeypatch):
    c = FakeClient()
    monkeypatch.setattr(judge, "make_client", lambda args: c)
    plan = [(_rec(i), [0]) for i in range(5)]
    blocks = {i: f"ITEM {i}" for i in range(5)}
    asyncio.run(judge.run_async(_args(1), plan, blocks, tmp_path / "out.jsonl", set()))
    assert c.events[:2] == [("start", 0), ("end", 0)]   # finished before any other request started
    assert len(c.requests) == 5
