"""Phase 0 weight-space repair harness: scoring, frozen prompt sets and edit rules."""
import hashlib
import json
from pathlib import Path
import sys

import pytest
import torch
from transformers import Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
WSP = ROOT / "research/wsp"
sys.path.insert(0, str(WSP))

from chotu.config import tiny_config  # noqa: E402
from edits import MAX_CHANGED, EditRefused, apply_edit, check_edit, save_edit  # noqa: E402
import prompts  # noqa: E402
from scoring import (arithmetic_score, chat_score, counting_score, has_loop, integers,  # noqa: E402
                     parallel_score)


# ---- counting ---------------------------------------------------------------------------

@pytest.mark.parametrize("reply", [
    "5, 6, 7, 8, 9, 10",
    "Sure! Counting from 5 to 10: 5, 6, 7, 8, 9, 10.",
    "5\n6\n7\n8\n9\n10",
    "1. 5\n2. 6\n3. 7\n4. 8\n5. 9\n6. 10",
])
def test_counting_passes(reply):
    assert counting_score(reply, [5, 6, 7, 8, 9, 10], ended=True)["strict"]


@pytest.mark.parametrize("reply,lenient", [
    ("5 to 10", False),                                   # chotu-v1's actual reply
    ("1. 1\n2. 2\n3. 3\n4. 4\n5. 5\n6. 6\n7. 8", False),  # counts the wrong range
    ("5, 6, 7, 8, 9, 10, 11, 12", True),                  # overshoots
    ("5, 6, 7, 9, 10", False),                            # skips a number
    ("The answer is 5, 6, 7, 8, 9, 10. Also 3.", True),  # trailing number after the list
])
def test_counting_fails(reply, lenient):
    score = counting_score(reply, [5, 6, 7, 8, 9, 10], ended=True)
    assert not score["strict"]
    assert score["lenient"] == lenient


def test_counting_needs_end_of_turn_and_handles_backwards():
    assert not counting_score("5, 6, 7, 8, 9, 10", [5, 6, 7, 8, 9, 10], ended=False)["strict"]
    assert counting_score("10, 9, 8, 7", [10, 9, 8, 7], ended=True)["strict"]
    assert not counting_score("7, 8, 9, 10", [10, 9, 8, 7], ended=True)["strict"]


def test_integers_skip_decimals():
    assert integers("It is 3.5 not 4, and 12.") == [4, 12]


# ---- guards -----------------------------------------------------------------------------

def test_arithmetic_guard():
    assert arithmetic_score("7 plus 5 is 12.", 12, True) == {"correct": True, "no_runaway": True, "ended": True}
    assert not arithmetic_score("12, 13, 14, 15", 12, True)["no_runaway"]


def test_loop_detection():
    assert has_loop(list(range(8)) * 3)
    assert not has_loop(list(range(100)))
    assert chat_score(list(range(8)) * 3, True) == {"ended": True, "no_loop": False}


FUNCTIONS = [{"name": "weather", "description": "", "parameters": {
    "type": "dict", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
GOLD = [{"weather": {"city": ["Paris"]}}, {"weather": {"city": ["Rome"]}}]


def call(city):
    return '<tool_call>{"name": "weather", "arguments": {"city": "%s"}}</tool_call>' % city


@pytest.mark.parametrize("text,shape,matched", [
    (call("Paris") + call("Rome"), "correct", 1.0),
    (call("Rome") + call("Paris"), "correct", 1.0),       # order doesn't matter
    (call("Paris"), "too_few", 0.5),
    (call("Paris") + call("Rome") + call("Oslo"), "too_many", 1.0),
    (call("Paris") + call("Oslo"), "wrong_args", 0.5),
    ("I would call the weather tool.", "bad_format", 0.0),
])
def test_parallel_shapes(text, shape, matched):
    score = parallel_score(text, GOLD, FUNCTIONS)
    assert score["shape"] == shape
    assert score["calls_matched"] == matched
    assert score["accuracy"] == (shape == "correct")


# ---- frozen prompt sets -------------------------------------------------------------------

def read(name):
    return [json.loads(line) for line in (WSP / "sets" / name).read_text().splitlines()]


def test_sets_match_manifest():
    """The holdout is frozen: any change to a set file must show up here."""
    manifest = json.loads((WSP / "sets/manifest.json").read_text())
    for name, info in manifest["files"].items():
        assert hashlib.sha256((WSP / "sets" / name).read_bytes()).hexdigest() == info["sha256"], name


def test_builder_reproduces_sets():
    ids = lambda family: [r["id"] for r in read("dev.jsonl") + read("holdout.jsonl") if r["family"] == family]
    bfcl = {"parallel": ids("parallel") + [f"parallel_unused_{i}" for i in range(0)],
            "simple": ids("simple")}
    # The builder ranks by hash, so feeding it the stored ids must give back the same parallel split.
    dev, holdout = prompts.build({"parallel": bfcl["parallel"], "simple": bfcl["simple"] + [f"x{i}" for i in range(400)]})
    stored_dev = read("dev.jsonl")
    assert [r for r in dev if r["family"] != "simple"] == [r for r in stored_dev if r["family"] != "simple"]
    assert [r for r in holdout if r["family"] not in ("simple",)] == [r for r in read("holdout.jsonl") if r["family"] != "simple"]


def test_dev_and_holdout_do_not_overlap():
    dev, holdout = read("dev.jsonl"), read("holdout.jsonl")
    assert not {r["id"] for r in dev} & {r["id"] for r in holdout}
    text = lambda rows: {r["messages"][0]["content"] for r in rows if "messages" in r}
    assert not text(dev) & text(holdout)
    numbers = lambda rows: {(min(r["expected"]), max(r["expected"])) for r in rows if r["family"] == "counting"}
    assert not numbers(dev) & numbers(holdout) - {(5, 10)}
    # Holdout counting uses wordings the dev set never shows.
    dev_templates = prompts.DEV_COUNT_UP + prompts.DEV_COUNT_DOWN
    for row in holdout:
        if row["family"] == "counting" and row["id"] != "count-holdout-showcase":
            assert not any(row["messages"][0]["content"] == t.format(a=min(row["expected"]), b=max(row["expected"]))
                           for t in dev_templates)
    assert any(r["messages"][0]["content"] == "Count from 5 to 10." for r in holdout if r["family"] == "counting")


def test_counting_expectations_are_consecutive():
    for row in read("dev.jsonl") + read("holdout.jsonl"):
        if row["family"] == "counting":
            steps = {b - a for a, b in zip(row["expected"], row["expected"][1:])}
            assert steps in ({1}, {-1}) and 3 <= len(row["expected"]) <= 12


# ---- edit rules -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return Qwen3ForCausalLM(tiny_config())


def test_edit_refusals(tiny):
    params = dict(tiny.named_parameters())
    name = "model.layers.0.mlp.down_proj.weight"
    with pytest.raises(EditRefused, match="may not be edited"):
        check_edit({"model.embed_tokens.weight": torch.zeros_like(params["model.embed_tokens.weight"])}, params)
    with pytest.raises(EditRefused, match="may not be edited"):
        check_edit({"model.norm.weight": torch.ones_like(params["model.norm.weight"])}, params)
    with pytest.raises(EditRefused, match="scaling"):
        check_edit({name: 0.1 * params[name].detach()}, params)
    with pytest.raises(EditRefused, match="shape"):
        check_edit({name: torch.zeros(3, 3)}, params)
    with pytest.raises(EditRefused, match="non-finite"):
        bad = torch.zeros_like(params[name]); bad[0, 0] = float("nan")
        check_edit({name: bad}, params)
    with pytest.raises(EditRefused, match="changes nothing"):
        check_edit({name: torch.zeros_like(params[name])}, params)
    with pytest.raises(EditRefused, match="cap"):
        check_edit({name: torch.ones_like(params[name])}, params, max_changed=10)
    assert MAX_CHANGED == round(0.005 * 180_925_056)


def test_save_and_apply_edit(tiny, tmp_path):
    name = "model.layers.1.mlp.down_proj.weight"
    weight = dict(tiny.named_parameters())[name]
    delta = torch.zeros_like(weight)
    delta[:, 3] = 0.25  # one rank-1 write into one neuron's output column
    before = weight.detach().clone()
    assert save_edit({name: delta}, tiny, tmp_path / "e", "test edit") == weight.shape[0]
    assert apply_edit(tiny, tmp_path / "e") == weight.shape[0]
    assert torch.equal(weight.detach(), before + delta)
    assert json.loads((tmp_path / "e/edit.json").read_text())["note"] == "test edit"


# ---- review fixes (PR #7) ---------------------------------------------------------------

def test_negative_numbers_keep_their_sign():
    assert integers("-1, -2, -3") == [-1, -2, -3]
    assert integers("from 5-10") == [5, 10]
    assert not counting_score("-1, -2, -3", [1, 2, 3], ended=True)["strict"]
    assert not arithmetic_score("-32", 32, True)["correct"]


def test_counting_rejects_a_longer_list_but_keeps_a_preface():
    assert not counting_score("1, 2, 3, 4, 5, 6, 7, 8", [5, 6, 7, 8], ended=True)["strict"]
    assert not counting_score("3, 4, 5, 6, 7, 8", [5, 6, 7, 8], ended=True)["strict"]
    assert not counting_score("12, 11, 10, 9", [11, 10, 9], ended=True)["strict"]
    assert not counting_score("3, 5, 6, 7, 8", [5, 6, 7, 8], ended=True)["strict"]
    assert not counting_score("5, 5, 6, 7, 8", [5, 6, 7, 8], ended=True)["strict"]
    assert not counting_score("8, 5, 6, 7, 8", [5, 6, 7, 8], ended=True)["strict"]
    assert not counting_score("5 and 5 and 6 and 7 and 8", [5, 6, 7, 8], ended=True)["strict"]
    assert not counting_score("8 and 5, 6, 7, 8", [5, 6, 7, 8], ended=True)["strict"]
    assert counting_score("Counting down from 11 to 9: 11, 10, 9", [11, 10, 9], ended=True)["strict"]
    assert counting_score("Counting from 5 to 8: 5, 6, 7, 8.", [5, 6, 7, 8], ended=True)["strict"]


def test_scaling_with_zero_weights_is_refused(tiny):
    name = "model.layers.2.mlp.up_proj.weight"
    weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)  # contains a zero
    with pytest.raises(EditRefused, match="scaling"):
        check_edit({name: 0.1 * weight}, {name: weight})


def test_save_refuses_values_that_overflow_float32(tiny, tmp_path):
    name = "model.layers.0.mlp.down_proj.weight"
    delta = torch.zeros(dict(tiny.named_parameters())[name].shape, dtype=torch.float64)
    delta[0, 0] = 1e40
    with pytest.raises(EditRefused, match="non-finite"):
        save_edit({name: delta}, tiny, tmp_path / "e", "overflow")
    assert not (tmp_path / "e/edit.safetensors").exists()


def test_workbench_restores_exact_weights_and_logs_failures(tiny, tmp_path):
    from workbench import Workbench, BudgetSpent
    wb = Workbench.__new__(Workbench)
    wb.model, wb.weights = tiny, dict(tiny.named_parameters())
    wb.dev, wb.budget, wb.used, wb.log_dir = {"d": {}}, 1, 0, tmp_path
    name = "model.layers.0.mlp.down_proj.weight"
    before = wb.weights[name].detach().clone()
    delta = torch.zeros_like(before)
    delta[0, 0] = 33554432.0  # (w + d) - d != w in float32
    assert wb._with_edit({name: delta}, lambda: wb.weights[name][0, 0].item()) != before[0, 0].item()
    assert torch.equal(wb.weights[name].detach(), before)
    with pytest.raises(EditRefused):  # refused edit: logged, and costs no pass
        wb.probe(["d"], {name: torch.zeros_like(before)})
    assert wb.used == 0
    wb.used = 1
    with pytest.raises(BudgetSpent):
        wb.probe(["d"])
    log = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [entry["ok"] for entry in log] == [False, False]
