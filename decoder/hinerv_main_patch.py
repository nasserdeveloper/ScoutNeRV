"""
hinerv_main_patch.py
=====================
Exactly 3 changes to make in your hinerv_main.py.
Search for each comment tag and insert the code shown.

Your args.yaml already has epochs: 30, model: HiNeRV, dataset: Bunny —
the patch reads ScoutNet args from the same args object.
"""

# ============================================================
# CHANGE 1 — Add import at the TOP of hinerv_main.py
# (after the existing import block)
# ============================================================

from decoder import initialize_from_expert_bank   # ← ADD THIS


# ============================================================
# CHANGE 2 — Add 4 args to the argparse block in hinerv_main.py
#
# Find the section with:
#     parser.add_argument('--model', ...)
#     parser.add_argument('--dataset', ...)
#     ...
#
# ADD these 4 lines anywhere inside that block:
# ============================================================

"""
parser.add_argument('--scoutnet-weights',
                    type=str, default=None,
                    help='Path to ScoutNet .pth weights. '
                         'If None, ScoutNet init is skipped.')
parser.add_argument('--expert-bank-config',
                    type=str, default='decoder/bank_config.json',
                    help='Path to bank_config.json')
parser.add_argument('--scoutnet-num-domains',
                    type=int, default=5,
                    help='Number of domain classes ScoutNet was trained with')
parser.add_argument('--scoutnet-frame',
                    type=str, default=None,
                    help='Path to representative frame PNG. '
                         'If None, first frame of dataset is used.')
"""


# ============================================================
# CHANGE 3 — Insert the initialization block in hinerv_main.py
#
# Find the section that looks like this:
#
#     model = accelerator.prepare(model)   ← or however model is built
#     optimizer = ...                      ← optimizer creation
#     for epoch in range(...):             ← training loop
#
# INSERT the block below AFTER the model is on device,
# BEFORE the optimizer and training loop.
# ============================================================

def _scoutnet_init(args, model, dataset, device):
    """
    Paste the body of this function directly into hinerv_main.py
    at the location described above.

    Compatible with your args.yaml config (Bunny, 720×1280, 30 epochs).
    """
    if not hasattr(args, 'scoutnet_weights') or args.scoutnet_weights is None:
        print("[ScoutNet] --scoutnet-weights not set → random init (normal HiNeRV)")
        return

    # Determine representative frame
    if args.scoutnet_frame:
        frame_source = args.scoutnet_frame          # explicit PNG path
    else:
        # HiNeRV dataset returns (frame_tensor, frame_index) tuples
        # frame_tensor shape: (3, H, W) float in [0, 1]
        sample = dataset[0]
        frame_source = sample[0] if isinstance(sample, (tuple, list)) else sample
        print("[ScoutNet] Using first dataset frame as representative frame.")

    print("[ScoutNet] Running domain classification + expert loading...")

    info = initialize_from_expert_bank(
        model            = model,
        frame_source     = frame_source,
        scoutnet_weights = args.scoutnet_weights,
        bank_config      = args.expert_bank_config,
        num_domains      = args.scoutnet_num_domains,
        device           = str(device),
    )

    print(
        f"[ScoutNet] ✓ Expert loaded.\n"
        f"           Domain     : {info['domain_name']} (idx={info['domain_idx']})\n"
        f"           Confidence : {info['confidence']:.3f}\n"
        f"           All probs  : {[f'{p:.3f}' for p in info['all_probs']]}"
    )


# ============================================================
# HOW YOUR LAUNCH COMMAND CHANGES
# (add only the 2 new flags — everything else stays the same)
# ============================================================

LAUNCH_COMMAND = """
# Before (your current command):
accelerate launch hinerv_main.py \\
    --cfg cfgs/train_cfg.yaml \\
    --model-cfg cfgs/HiNeRV-S_1920x1080.yaml \\
    --dataset Datasets --dataset-name Bunny \\
    --output Models/HiNeRV

# After (add just these 2 flags):
accelerate launch hinerv_main.py \\
    --cfg cfgs/train_cfg.yaml \\
    --model-cfg cfgs/HiNeRV-S_1920x1080.yaml \\
    --dataset Datasets --dataset-name Bunny \\
    --output Models/HiNeRV \\
    --scoutnet-weights decoder/scoutnet_weights.pth \\
    --expert-bank-config decoder/bank_config.json
"""


# ============================================================
# HOW TO SET UP YOUR EXPERT BANK FROM YOUR EXISTING CHECKPOINT
#
# You already have:
#   Models/HiNeRV/Bunny-HiNeRV-20260515-233823-b268762d/
#       checkpoints/checkpoint_best/
#           pytorch_model.bin   ← this is the expert weight file
#           meta.yml
#           optimizer.bin
#           ...
#
# Just create this folder structure and copy:
# ============================================================

BANK_SETUP = """
# Create the bank folder
mkdir -p expert_bank/bunny/checkpoints/checkpoint_best

# Copy your trained checkpoint into the bank
copy Models\\HiNeRV\\Bunny-HiNeRV-20260515-233823-b268762d\\checkpoints\\checkpoint_best\\pytorch_model.bin \\
     expert_bank\\bunny\\checkpoints\\checkpoint_best\\pytorch_model.bin

# Repeat for each domain you have trained:
# mkdir -p expert_bank/sports/checkpoints/checkpoint_best
# copy Models\HiNeRV\Sports-HiNeRV-...\checkpoints\checkpoint_best\pytorch_model.bin ...

# Edit decoder/bank_config.json to list all your domains.
"""
