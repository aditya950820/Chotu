"""Measure a model (optionally with an edit) on the frozen dev or holdout prompts.

    python research/wsp/measure.py --model ~/hf/v1 --split holdout --out runs/v1-holdout
    python research/wsp/measure.py --model ~/hf/v1 --edit edits/try1 --split dev --out runs/try1-dev

Greedy decoding, fp32, the same ChatML rendering and tool scoring as scripts/eval_tools.py,
so BFCL numbers are comparable with the chain's final report. Writes results.json
(summary + every reply) and report.md. Also measures validation bits-per-byte on the first
--bpb-tokens tokens of a FineWeb-Edu val shard, as a guard that an edit did not damage
general language modelling.

Only the person running the experiment runs --split holdout. The editor never does.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from chotu.chat_format import render_conversation  # noqa: E402
from chotu.tool_eval import bfcl_score, bfcl_tools  # noqa: E402
from edits import apply_edit  # noqa: E402
from scoring import arithmetic_score, chat_score, counting_score, parallel_score  # noqa: E402

SETS = Path(__file__).resolve().parent / "sets"


def load_set(split):
    return [json.loads(line) for line in (SETS / f"{split}.jsonl").read_text().splitlines() if line.strip()]


def bfcl_rows(cache):
    from eval_tools import load_bfcl
    return {c: {row["id"]: (row, gold) for row, gold in load_bfcl(cache, c)} for c in ("parallel", "simple")}


@torch.inference_mode()
def generate(model, tokenizer, messages, tools, max_new_tokens):
    """Greedy reply. Returns (text, token ids, ended), where ended means <|im_end|> came out."""
    prompt = render_conversation(messages, tools) + "<|im_start|>assistant\n"
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    stop = tokenizer.convert_tokens_to_ids("<|im_end|>")
    output = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False,
                            eos_token_id=stop, pad_token_id=tokenizer.eos_token_id, use_cache=True)
    ids = output[0, encoded.input_ids.shape[1]:].tolist()
    ended = stop in ids
    if ended:
        ids = ids[:ids.index(stop)]
    return tokenizer.decode(ids, skip_special_tokens=False), ids, ended


def score_item(item, text, ids, ended, bfcl):
    family = item["family"]
    if family in ("parallel", "simple"):
        row, gold = bfcl[item["bfcl"]][item["id"]]
        if family == "parallel":
            return parallel_score(text, gold, row["function"])
        return bfcl_score(text, gold, row["function"])
    if family == "counting":
        return counting_score(text, item["expected"], ended)
    if family == "arith":
        return arithmetic_score(text, item["answer"], ended)
    return chat_score(ids, ended)


def summarize(rows):
    by_family = {}
    for row in rows:
        by_family.setdefault(row["family"], []).append(row["score"])
    summary = {}
    for family, scores in by_family.items():
        entry = {"count": len(scores)}
        for key in scores[0]:
            values = [s[key] for s in scores if s[key] is not None]
            if key == "shape":
                entry["shapes"] = dict(Counter(values))
            elif values:
                entry[key] = sum(map(float, values)) / len(values)
        summary[family] = entry
    return summary


@torch.inference_mode()
def bits_per_byte(model, tokenizer, shard, tokens, window=2048):
    data = np.memmap(shard, dtype=np.uint16, mode="r")[:tokens + 1]
    nats, bytes_ = 0.0, 0
    for start in range(0, tokens, window):
        chunk = torch.from_numpy(data[start:start + window + 1].astype(np.int64))[None]
        if chunk.shape[1] < 2:
            break
        logits = model(chunk[:, :-1]).logits.float()
        nats += F.cross_entropy(logits[0], chunk[0, 1:], reduction="sum").item()
        bytes_ += len(tokenizer.decode(chunk[0, 1:].tolist(), skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False).encode("utf-8"))
    return nats / math.log(2) / bytes_


def confidence(p, n):
    """Rough 95% range for a rate measured on n prompts (normal approximation)."""
    return 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / n) if n else float("nan")


def report(result):
    lines = [f"# Phase 0 measurement: {result['label']}", "",
             f"Split **{result['split']}**, model `{result['model']}`" + (f", edit `{result['edit']}`" if result["edit"] else "") +
             f". Greedy, fp32, CPU. {result['prompts']} prompts in {result['seconds'] / 60:.1f} min.", "",
             "| Family | n | Main metric | Value | ±95% | Other |", "|---|---|---|---|---|---|"]
    main = {"parallel": "accuracy", "simple": "accuracy", "counting": "strict", "arith": "correct", "chat": "no_loop"}
    for family, entry in result["summary"].items():
        key = main[family]
        others = ", ".join(f"{k} {v:.2f}" for k, v in entry.items() if k not in ("count", key, "shapes") and isinstance(v, float))
        if "shapes" in entry:
            others += "; shapes " + ", ".join(f"{k} {v}" for k, v in sorted(entry["shapes"].items()))
        lines.append(f"| {family} | {entry['count']} | {key} | {entry[key]:.3f} | {confidence(entry[key], entry['count']):.3f} | {others} |")
    if result.get("val_bpb") is not None:
        lines += ["", f"Validation bits-per-byte (first {result['bpb_tokens']:,} tokens of `{result['bpb_shard']}`): **{result['val_bpb']:.4f}**"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="local HF folder (e.g. chotu-v1 download)")
    ap.add_argument("--edit", help="folder with edit.safetensors to add before measuring")
    ap.add_argument("--split", choices=["dev", "holdout"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", nargs="+", help="measure only these families")
    ap.add_argument("--limit", type=int, help="first N prompts per family (smoke tests)")
    ap.add_argument("--bpb-shard", help="a val_*.bin shard; skip bits-per-byte if omitted")
    ap.add_argument("--bpb-tokens", type=int, default=65_536)
    ap.add_argument("--bfcl-cache", default=str(Path.home() / ".cache/chotu-bfcl"))
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, attn_implementation="sdpa", dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    changed = apply_edit(model, a.edit) if a.edit else 0
    items = load_set(a.split)
    if a.families:
        items = [i for i in items if i["family"] in a.families]
    if a.limit:
        seen = Counter()
        items = [i for i in items if (seen.update([i["family"]]) or seen[i["family"]] <= a.limit)]
    needs_bfcl = any(i["family"] in ("parallel", "simple") for i in items)
    bfcl = bfcl_rows(a.bfcl_cache) if needs_bfcl else {}
    rows, start = [], time.time()
    for index, item in enumerate(items, 1):
        if item["family"] in ("parallel", "simple"):
            row, _ = bfcl[item["bfcl"]][item["id"]]
            messages, tools = row["question"][0], bfcl_tools(row["function"])
        else:
            messages, tools = item["messages"], None
        text, ids, ended = generate(model, tokenizer, messages, tools, item["max_new_tokens"])
        score = score_item(item, text, ids, ended, bfcl)
        rows.append({"id": item["id"], "family": item["family"], "reply": text, "tokens": len(ids),
                     "ended": ended, "score": score})
        print(json.dumps({"n": f"{index}/{len(items)}", "id": item["id"], "score": score}), flush=True)
    result = {"label": out.name, "split": a.split, "model": str(a.model), "edit": a.edit, "changed_weights": changed,
              "prompts": len(rows), "seconds": time.time() - start, "summary": summarize(rows), "rows": rows,
              "sets_manifest": json.loads((SETS / "manifest.json").read_text())}
    if a.bpb_shard:
        result.update(val_bpb=bits_per_byte(model, tokenizer, a.bpb_shard, a.bpb_tokens),
                      bpb_tokens=a.bpb_tokens, bpb_shard=Path(a.bpb_shard).name)
    (out / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    (out / "report.md").write_text(report(result))
    print(report(result))


if __name__ == "__main__":
    main()
