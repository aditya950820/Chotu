"""The editor's workbench: the only model access an editor session gets.

    from workbench import Workbench
    wb = Workbench("~/hf/v1", budget=25, log_dir="editor-runs/run1")
    wb.weights["model.layers.12.mlp.down_proj.weight"]       # free: reading weights costs nothing
    wb.probe(["count-dev-000", "count-dev-003"], deltas)     # costs 1 forward pass
    wb.hidden_states("count-dev-000", layers=[10, 20])       # costs 1 forward pass
    wb.save(deltas, "why this edit should work")             # checked by edits.check_edit

Rules (Phase 1, agreed in PR #5 / #6):
- One forward pass = one call to probe() or hidden_states(), on at most 16 dev prompts.
  Budgets are 0 or 25 passes per run. Reading weights is free.
- Only the dev set is loaded. The holdout file is never opened here.
- Every call is logged to log.jsonl, so Adi can read exactly what the editor did.
- No gradients: the model's weights have requires_grad off and probes run in inference mode.
"""
import json
from pathlib import Path
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))

from chotu.chat_format import render_conversation  # noqa: E402
from chotu.tool_eval import bfcl_tools  # noqa: E402
from edits import check_edit, save_edit  # noqa: E402
from measure import bfcl_rows, generate, load_set, score_item  # noqa: E402

MAX_PROMPTS_PER_PASS = 16


class BudgetSpent(RuntimeError):
    pass


class Workbench:
    def __init__(self, model_dir, budget, log_dir, bfcl_cache=Path.home() / ".cache/chotu-bfcl"):
        self.model = AutoModelForCausalLM.from_pretrained(Path(model_dir).expanduser(), attn_implementation="sdpa",
                                                          dtype=torch.float32).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(Path(model_dir).expanduser())
        self.weights = dict(self.model.named_parameters())
        self.dev = {item["id"]: item for item in load_set("dev")}
        self.bfcl = bfcl_rows(bfcl_cache)
        self.budget, self.used = budget, 0
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def _log(self, **entry):
        with (self.log_dir / "log.jsonl").open("a") as f:
            f.write(json.dumps({"time": time.time(), "passes_used": self.used, **entry}, ensure_ascii=False) + "\n")

    def _spend(self, ids):
        if len(ids) > MAX_PROMPTS_PER_PASS:
            raise ValueError(f"at most {MAX_PROMPTS_PER_PASS} prompts per pass")
        unknown = [i for i in ids if i not in self.dev]
        if unknown:
            raise KeyError(f"not dev prompts: {unknown}")
        if self.used >= self.budget:
            raise BudgetSpent(f"all {self.budget} forward passes used")
        self.used += 1

    def _inputs(self, item):
        if item["family"] in ("parallel", "simple"):
            row, _ = self.bfcl[item["bfcl"]][item["id"]]
            return row["question"][0], bfcl_tools(row["function"])
        return item["messages"], None

    @torch.no_grad()
    def _with_edit(self, deltas, run):
        if deltas:
            check_edit(deltas, self.weights)
            for name, delta in deltas.items():
                self.weights[name].add_(delta)
        try:
            return run()
        finally:
            for name, delta in (deltas or {}).items():
                self.weights[name].sub_(delta)

    def probe(self, ids, deltas=None):
        """Generate replies on dev prompts (optionally with a candidate edit) and score them."""
        self._spend(ids)

        def run():
            out = []
            for i in ids:
                item = self.dev[i]
                messages, tools = self._inputs(item)
                text, tokens, ended = generate(self.model, self.tokenizer, messages, tools, item["max_new_tokens"])
                out.append({"id": i, "reply": text, "ended": ended,
                            "score": score_item(item, text, tokens, ended, self.bfcl)})
            return out
        result = self._with_edit(deltas, run)
        self._log(call="probe", ids=ids, edited=sorted(deltas or {}), result=result)
        return result

    @torch.inference_mode()
    def hidden_states(self, prompt_id, layers, deltas=None):
        """Residual stream after each requested layer, for the prompt plus the assistant header."""
        self._spend([prompt_id])
        messages, tools = self._inputs(self.dev[prompt_id])
        text = render_conversation(messages, tools) + "<|im_start|>assistant\n"
        encoded = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        out = self._with_edit(deltas, lambda: self.model(**encoded, output_hidden_states=True).hidden_states)
        self._log(call="hidden_states", ids=[prompt_id], layers=list(layers), edited=sorted(deltas or {}))
        tokens = self.tokenizer.convert_ids_to_tokens(encoded.input_ids[0])
        return tokens, {layer: out[layer][0].clone() for layer in layers}

    def save(self, deltas, note, name="final"):
        changed = save_edit(deltas, self.model, self.log_dir / name, note)
        self._log(call="save", name=name, changed_weights=changed, note=note)
        return changed
