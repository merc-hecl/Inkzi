"""Shared optimizer and checkpoint helpers."""

from dataclasses import asdict

import torch


def optimizers_for(model, name, lr, *, weight_decay=1e-4, muon_lr=.04, muon_weight_decay=0.):
    if name == "adamw":
        return [torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=weight_decay)]
    muon = getattr(torch.optim, "Muon", None)
    if muon is None:
        raise ValueError("the installed PyTorch does not provide torch.optim.Muon; use --optimizer adamw")
    matrices = [p for p in model.blocks.parameters() if p.ndim == 2]
    matrix_ids = {id(p) for p in matrices}
    rest = [p for p in model.parameters() if id(p) not in matrix_ids]
    return [torch.optim.AdamW(rest, lr=lr, betas=(0.9, 0.99), weight_decay=weight_decay),
            muon(matrices, lr=muon_lr, weight_decay=muon_weight_decay, adjust_lr_fn="original")]


def save_state(path, state):
    temporary = path.with_suffix(".part")
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path, model, config, step, digest):
    save_state(path, {"model": model.state_dict(), "config": asdict(config), "step": step, "codec_sha256": digest})
