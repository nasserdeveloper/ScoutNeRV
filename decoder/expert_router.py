"""
decoder/expert_router.py
-------------------------
ExpertRouter loads a domain-expert HiNeRV checkpoint (accelerate format)
into a live HiNeRV model.

Key fix: HiNeRV expert checkpoints are saved AFTER pruning/quantization
parametrizations have been applied. The saved keys look like:
    encoding.grids.0.parametrizations.weight.original
But the live model (before parametrizations are applied) expects:
    encoding.grids.0.weight

This router automatically strips the parametrization wrapper so the
weights load correctly into the fresh model.
"""

import json
import logging
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file  # <-- فقط این ایمپورت اضافه شد

logger = logging.getLogger(__name__)


def _strip_parametrizations(state_dict: dict) -> dict:
    """
    Convert a post-parametrization state_dict into a plain weight state_dict.

    HiNeRV saves checkpoints after applying pruning + quantization
    parametrizations. The saved keys follow this pattern:
        <layer>.parametrizations.weight.original  -> the actual weight tensor
        <layer>.parametrizations.weight.0.mask    -> pruning mask (discard)
        <layer>.parametrizations.weight.0.bitwidth -> quant metadata (discard)
        <layer>.parametrizations.weight.0.noise_ratio -> quant metadata (discard)

    We only keep the `.parametrizations.weight.original` entries and rename
    them back to plain `.weight` so they match the fresh model's keys.
    """
    clean = {}
    parametrization_marker = ".parametrizations.weight.original"

    for key, value in state_dict.items():
        if parametrization_marker in key:
            # e.g. "encoding.grids.0.parametrizations.weight.original"
            #   -> "encoding.grids.0.weight"
            new_key = key.replace(parametrization_marker, ".weight")
            clean[new_key] = value
        elif ".parametrizations." not in key:
            # Plain key with no parametrization — keep as-is
            clean[key] = value
        # else: discard mask / bitwidth / noise_ratio entries
    return clean


class ExpertRouter:
    """
    Hard Routing: loads 100% of the weights from the single best expert.

    Automatically handles checkpoints saved with or without
    pruning/quantization parametrizations.

    Args:
        bank_config_path (str): path to bank_config.json
        device           (str): "cuda" or "cpu"
    """

    def __init__(self, bank_config_path: str, device: str = "cuda"):
        self.device = device
        cfg_path = Path(bank_config_path)
        if not cfg_path.exists():
            raise FileNotFoundError(f"bank_config.json not found: {cfg_path}")

        with open(cfg_path) as f:
            cfg = json.load(f)

        self.domains = {d["index"]: d for d in cfg["domains"]}
        logger.info(
            "ExpertRouter: %d domains registered: %s",
            len(self.domains),
            [d["name"] for d in cfg["domains"]]
        )

    def route(self, domain_idx: int, model: nn.Module) -> str:
        """
        Load the expert checkpoint for `domain_idx` into `model`.

        Args:
            domain_idx (int):       from ScoutNet.predict()
            model      (nn.Module): live HiNeRV model (already on device)

        Returns:
            domain_name (str)
        """
        if domain_idx not in self.domains:
            raise ValueError(
                f"domain_idx={domain_idx} not in bank. "
                f"Valid: {list(self.domains.keys())}"
            )

        entry    = self.domains[domain_idx]
        name     = entry["name"]
        ckpt_dir = Path(entry["checkpoint_dir"])
        
        # <-- تغییر اسم فایل از pytorch_model.bin به model.safetensors
        ckpt_file = ckpt_dir / "model.safetensors"

        if not ckpt_file.exists():
            raise FileNotFoundError(
                f"model.safetensors not found for domain '{name}': {ckpt_file}"
            )

        logger.info(
            "ScoutNet → domain='%s' (idx=%d). Loading: %s",
            name, domain_idx, ckpt_file
        )

        # ── Load checkpoint ───────────────────────────────────────────
        # <-- لود کردن مستقیم با safetensors روی همان device
        state_dict = load_file(ckpt_file, device=self.device)

        # ── Strip pruning/quantization parametrizations ───────────────
        # Expert checkpoints are saved after parametrizations are applied.
        # The live model at init time has plain .weight keys.
        # We convert parametrizations.weight.original -> .weight
        has_parametrizations = any(
            ".parametrizations." in k for k in state_dict.keys()
        )
        if has_parametrizations:
            logger.info(
                "Expert '%s': detected parametrized checkpoint. "
                "Stripping parametrization wrappers before loading.", name
            )
            state_dict = _strip_parametrizations(state_dict)

        # ── Load into model ───────────────────────────────────────────
        missing, unexpected = model.load_state_dict(state_dict, strict=True)

        if missing:
            logger.warning("Missing keys after loading expert '%s': %s", name, missing)
        if unexpected:
            logger.warning("Unexpected keys after loading expert '%s': %s", name, unexpected)

        logger.info(
            "Expert '%s' loaded successfully. Missing=%d  Unexpected=%d",
            name, len(missing), len(unexpected)
        )
        return name
