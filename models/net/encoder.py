"""Encoder construction and weight loading.

`build_encoder` reproduces the module layout the released weights were saved
with, including the projection head wrap `fc -> Sequential(Linear, GELU, fc)`
that produces the `fc.0.*` / `fc.2.*` keys. `load_encoder` loads them strictly,
so any mismatch raises instead of silently leaving layers at random init.
"""

import json
import os

import torch
import torch.nn as nn

from models.agcn.model import PoseBackbone


# Where the released weights live. Override with an environment variable to
# point at a fork or a mirror.
HF_REPO_ID = os.environ.get("SIGNSEEK_HF_REPO", "elsobhano/SignSeek")
HF_FILENAME = os.environ.get("SIGNSEEK_HF_FILE", "signseek_agcn_rtm.safetensors")
HF_CONFIG = "config.json"

FEATURE_DIM = 128

# Constructor arguments of the released encoder. The same values are stored in
# config.json on the Hugging Face Hub and checked against these on download.
ENCODER_CONFIG = dict(
    num_face_joints=18,
    num_body_joints=9,
    num_hand_joints=21,
    input_dim=3,
    c_in=64,
    c_out=256,
    feature_dim=FEATURE_DIM,
    num_conformer_blocks=2,
)


def build_encoder():
    """Build the pose encoder with the released weights' module layout.

    Returns:
        An ``nn.Module`` mapping ``(keypoints, mask) -> (B, FEATURE_DIM)``.
    """
    encoder = PoseBackbone(**ENCODER_CONFIG)
    # Must happen before loading so fc.0.* / fc.2.* land in the right slots.
    dim_mlp = encoder.fc.weight.shape[1]
    encoder.fc = nn.Sequential(
        nn.Linear(dim_mlp, dim_mlp),
        nn.GELU(),
        encoder.fc,
    )
    return encoder


def resolve_checkpoint(ckpt_path=None):
    """Return a local path to the encoder weights.

    Order: an explicit path, then $SIGNSEEK_CKPT, then a download from the Hugging
    Face Hub (cached under ~/.cache/huggingface, so only the first run fetches).
    """
    ckpt_path = ckpt_path or os.environ.get("SIGNSEEK_CKPT")
    if ckpt_path:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        return ckpt_path

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise RuntimeError(
            "No checkpoint given and huggingface_hub is not installed.\n"
            "Either pass --pre_trained_ckpt / set SIGNSEEK_CKPT to a local file, "
            "or run: pip install huggingface_hub"
        ) from None

    print(f"No local checkpoint given; fetching {HF_FILENAME} from {HF_REPO_ID} ...")
    check_hub_config(hf_hub_download)
    try:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download {HF_FILENAME} from '{HF_REPO_ID}': {exc}\n"
            "Point SIGNSEEK_HF_REPO at a repository you can read, or set "
            "SIGNSEEK_CKPT to a local weights file."
        ) from None


def check_hub_config(hf_hub_download):
    """Fetch config.json from the Hub and check it matches ENCODER_CONFIG.

    A repository without a config.json (e.g. a mirror) is accepted with a note.
    """
    try:
        path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_CONFIG)
    except Exception:
        print(f"Note: no {HF_CONFIG} in '{HF_REPO_ID}'; skipping the config check.")
        return
    with open(path) as f:
        hub_cfg = json.load(f).get("encoder", {})
    diff = {k: (hub_cfg.get(k), v) for k, v in ENCODER_CONFIG.items() if hub_cfg.get(k) != v}
    if diff:
        raise RuntimeError(
            f"{HF_CONFIG} in '{HF_REPO_ID}' does not match this code "
            f"(hub, code): {diff}. Update the repository code."
        )


def read_state_dict(ckpt_path):
    """Read a state dict from a .safetensors file (or a plain-tensor .pth)."""
    if ckpt_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(ckpt_path, device="cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    return ckpt["model"] if "model" in ckpt else ckpt


def load_encoder(encoder, ckpt_path=None, verbose=True):
    """Load the weights into `encoder` in place and return it."""
    ckpt_path = resolve_checkpoint(ckpt_path)
    state_dict = read_state_dict(ckpt_path)
    encoder.load_state_dict(state_dict, strict=True)
    if verbose:
        print(f"Loaded {len(state_dict)} tensors from {ckpt_path}")
    return encoder
