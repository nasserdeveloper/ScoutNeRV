"""
decoder/initialize.py
----------------------
Single entry point used by hinerv_main.py.

Call  initialize_from_expert_bank()  after the model is created and
moved to device, before the optimizer and training loop start.
"""

import logging
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms.functional as TF

from .scoutnet    import ScoutNet
from .expert_router import ExpertRouter

logger = logging.getLogger(__name__)


def initialize_from_expert_bank(
    model:            nn.Module,
    frame_source,                   # str path OR (3,H,W)/(1,3,H,W) tensor
    scoutnet_weights: str,          # path to scoutnet_weights.pth
    bank_config:      str,          # path to bank_config.json
    num_domains:      int  = 5,
    device:           str  = "cuda",
) -> dict:
    """
    Full pipeline: ScoutNet inference → ExpertRouter hard-load.

    Args:
        model            : HiNeRV model already on `device`
        frame_source     : PNG path OR float tensor (values in [0,1])
        scoutnet_weights : path to trained ScoutNet .pth
        bank_config      : path to bank_config.json
        num_domains      : must match ScoutNet training
        device           : "cuda" or "cpu"

    Returns:
        dict with keys: domain_idx, domain_name, confidence, all_probs
    """

    # ── 1. Load ScoutNet ──────────────────────────────────────────────
    scout = ScoutNet(num_domains=num_domains).to(device)
    raw   = torch.load(scoutnet_weights, map_location=device)
    scout.load_state_dict(raw.get("model", raw) if isinstance(raw, dict) else raw)
    scout.eval()
    logger.info("ScoutNet loaded from %s", scoutnet_weights)

    # ── 2. Prepare frame ──────────────────────────────────────────────
    if isinstance(frame_source, (str, Path)):
        frame = TF.to_tensor(Image.open(frame_source).convert("RGB")).unsqueeze(0)
    else:
        frame = frame_source
        if frame.dim() == 3:
            frame = frame.unsqueeze(0)
    frame = frame.to(device)

    # ── 3. ScoutNet inference ─────────────────────────────────────────
    with torch.no_grad():
        domain_idx, confidence, probs = scout.predict(frame)

    logger.info(
        "ScoutNet → domain_idx=%d  confidence=%.3f  all_probs=%s",
        domain_idx, confidence,
        [f"{p:.3f}" for p in probs.tolist()]
    )

    # ── 4. Load expert into HiNeRV ────────────────────────────────────
    router      = ExpertRouter(bank_config, device=device)
    domain_name = router.route(domain_idx, model)

    # ── 5. Free ScoutNet memory ───────────────────────────────────────
    del scout
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "domain_idx":  domain_idx,
        "domain_name": domain_name,
        "confidence":  confidence,
        "all_probs":   probs.tolist(),
    }
