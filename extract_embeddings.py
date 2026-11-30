"""Embed one split of a dataset and save the embeddings to a .npz file.

    {output_dir}/{dataset}_{split}.npz
      embeddings  (N, 128) float32, L2-normalised
      labels      (N,)     int
      glosses     (N,)     str (falls back to the integer label)
      video_ids   (N,)     str

Usage (same data flags as run_retrieval.py):
    python extract_embeddings.py --dataset WLASL --split test \
        --output_dir output/embeddings/
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import utils
from configs import parse_args
from run_retrieval import setup_encoder


def add_args(parser):
    parser.add_argument('--split', default='test', choices=['train', 'test'],
                        help='Which split to embed.')


def main(args):
    utils.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Creating dataloaders...")
    gallery_loader, query_loader = utils.setup_dataloaders(args)
    loader = gallery_loader if args.split == "train" else query_loader
    print(f"Embedding split: {args.split}")

    print("Loading encoder...")
    encoder = setup_encoder(args).to(device).eval()
    model_dtype = next(encoder.parameters()).dtype

    feats_all, labels_all = [], []
    for data, mask, labels in loader:
        data = {k: v.to(device=device, dtype=model_dtype, non_blocking=True) for k, v in data.items()}
        mask = mask.to(device=device, non_blocking=True)
        with torch.no_grad():
            feats = F.normalize(encoder(data, mask), dim=1)
        feats_all.append(feats.float().cpu().numpy())
        labels_all.append(labels.view(-1).cpu().numpy())

    feats = np.concatenate(feats_all, axis=0)
    labels = np.concatenate(labels_all, axis=0)

    df = loader.dataset.data
    gcol = next((c for c in df.columns if c.lower() == "gloss"), None)
    if gcol is not None:
        label2gloss = dict(zip(df["label"].astype(int), df[gcol].astype(str)))
    else:
        print("No gloss column in the split CSV; using integer labels as glosses.")
        label2gloss = {}
    glosses = np.array([label2gloss.get(int(l), str(int(l))) for l in labels])

    # The loader is in CSV order, so row i is df.iloc[i].
    assert (df["label"].astype(int).to_numpy() == labels).all()
    video_ids = np.array(df["video_id"].astype(str).tolist())  # str dtype, loads without pickle

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.dataset}_{args.split}.npz"
    np.savez(out_path, embeddings=feats, labels=labels, glosses=glosses, video_ids=video_ids)
    print(f"Saved {out_path}  embeddings={feats.shape}  ({len(set(glosses))} distinct glosses)")


if __name__ == '__main__':
    args = parse_args(add_args)
    print("Arguments:", args)
    main(args)
