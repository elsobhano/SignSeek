"""Dictionary retrieval evaluation on a dataset's test split.

The train split is the dictionary (gallery) and the test split the queries;
metrics follow the ASL-Citizen protocol (see utils/retrieval.py).
"""

import datetime
import json
from pathlib import Path

import torch

import utils
from configs import parse_args
from models.net.encoder import build_encoder, load_encoder


DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def setup_encoder(args):
    """Build the pose encoder and load the released weights."""
    return load_encoder(build_encoder(), args.pre_trained_ckpt)


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Retrieval evaluation expects a CUDA GPU.")
    utils.set_seed(args.seed)

    print("Creating dataloaders...")
    gallery_loader, query_loader = utils.setup_dataloaders(args)

    print("Loading encoder...")
    encoder = setup_encoder(args).to(DTYPES[args.dtype]).to("cuda")
    print(f"Encoder parameters: {utils.count_parameters_in_M(encoder):.1f}M")

    stats = utils.evaluate_retrieval(encoder, gallery_loader, query_loader,
                                     device=torch.device("cuda"))

    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        result = {
            **stats,
            'checkpoint': args.pre_trained_ckpt,
            'dataset': args.dataset,
            'timestamp': datetime.datetime.now().isoformat(),
        }
        out_path = output_dir / "retrieval_results.json"
        with out_path.open("w") as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {out_path}")


if __name__ == '__main__':
    args = parse_args()
    print("Arguments:", args)
    main(args)
