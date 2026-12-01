"""Rules for a weight edit, and how to apply one.

An edit is a safetensors file of *deltas*: {parameter name: tensor to add}, same shape as the
parameter. It is checked before it is used, with the same refusals as the post's harness:
- no edits to the token embedding (tied to the output head) or the final norm,
- no edit that just scales a whole tensor,
- at most MAX_CHANGED weights changed in total (0.5% of the model),
- every value finite.
The editor saves edits with save_edit(); measure.py applies them with apply_edit().
"""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

FORBIDDEN = ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight")
MAX_CHANGED = 904_625  # 0.5% of 180,925,056


class EditRefused(ValueError):
    pass


def check_edit(deltas, params, max_changed=MAX_CHANGED):
    """Return the number of changed weights, or raise EditRefused with the reason."""
    if not deltas:
        raise EditRefused("empty edit")
    changed = 0
    for name, delta in deltas.items():
        if name in FORBIDDEN:
            raise EditRefused(f"{name} may not be edited")
        if name not in params:
            raise EditRefused(f"unknown parameter {name}")
        weight = params[name]
        if tuple(delta.shape) != tuple(weight.shape):
            raise EditRefused(f"{name}: delta shape {tuple(delta.shape)} != {tuple(weight.shape)}")
        if not torch.isfinite(delta).all():
            raise EditRefused(f"{name}: non-finite values")
        nonzero = delta != 0
        changed += int(nonzero.sum())
        # A delta proportional to the weight everywhere is just a rescale of the tensor.
        # Zero weights stay zero under scaling, so compare only where the weight is nonzero.
        live = weight.detach() != 0
        if live.any() and not delta[~live].any() and nonzero[live].all():
            ratio = delta[live].double() / weight.detach()[live].double()
            if torch.allclose(ratio, ratio[0].expand_as(ratio), rtol=1e-4, atol=1e-7):
                raise EditRefused(f"{name}: scaling a whole tensor is not allowed")
    if changed == 0:
        raise EditRefused("edit changes nothing")
    if changed > max_changed:
        raise EditRefused(f"edit changes {changed:,} weights; the cap is {max_changed:,}")
    return changed


def save_edit(deltas, model, folder, note):
    """Check, then write edit.safetensors and edit.json (the editor's own explanation)."""
    params = dict(model.named_parameters())
    # Check exactly what will be written: float32 can overflow to infinity.
    deltas = {k: v.detach().contiguous().float().cpu() for k, v in deltas.items()}
    changed = check_edit(deltas, params)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_file(deltas, folder / "edit.safetensors")
    (folder / "edit.json").write_text(json.dumps({"changed_weights": changed, "tensors": sorted(deltas),
                                                  "note": note}, indent=2) + "\n")
    return changed


@torch.no_grad()
def apply_edit(model, folder):
    deltas = load_file(str(Path(folder) / "edit.safetensors"))
    params = dict(model.named_parameters())
    changed = check_edit(deltas, params)
    for name, delta in deltas.items():
        params[name].add_(delta.to(params[name].dtype))
    return changed
