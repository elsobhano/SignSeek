"""Search a sign dictionary with query videos.

Given a folder of query clips and a folder of dictionary entries (one .h5 pose
file per clip), embed both with the SignSeek encoder, rank the dictionary for
every query, and save the top-k matches as a CSV plus one side-by-side video
(or skeleton image) per query.

Folder layout:

    queries/pose/query_001.h5         dictionary/pose/LOOK.h5
    queries/pose/query_002.h5         dictionary/pose/KICK.h5
    queries/videos/query_001.mp4      dictionary/videos/LOOK.mp4   (optional)
    queries/labels.csv                                             (optional)

Query files can have any name. Dictionary entries are named after their gloss
('LOOK.h5'), with '_<suffix>' for extra entries of the same gloss ('LOOK_2.h5').
Write multi-word glosses with '-' rather than '_' ('THANK-YOU.h5').

Ground truth (optional, only used for metrics and the green panel) comes from
--query_labels, a CSV with columns `query,gloss`, where `query` is the query
file name without extension:

    query,gloss
    query_001,LOOK
    query_002,KICK

Without it the dictionary is still searched, but no metrics are computed.
Queries whose gloss has no dictionary entry are left out of the metrics.

Video layout:

    [ QUERY ]  [ Rank-1 ]  [ Rank-2 ]  [ Rank-3 ]  [ Rank-4 ]  [ Rank-5 ]
    [ QUERY ]  [ ground-truth dictionary entry ]

Borders: blue = query, grey = retrieved entry, green = ground truth.
Without --query_rgb_dir / --dictionary_rgb_dir a static skeleton PNG is saved
per query instead.

Usage example:
    python search_dictionary.py \
        --query_dir          data/queries/pose \
        --dictionary_dir     data/dictionary/pose \
        --query_rgb_dir      data/queries/videos \
        --dictionary_rgb_dir data/dictionary/videos \
        --query_labels       data/queries/labels.csv \
        --output_dir         output/dictionary_search
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.net.encoder import build_encoder, load_encoder
from pose_data import MAX_FRAMES, PoseDataset, collate_fn


PANEL_W, PANEL_H = 256, 256
FPS = 10

_VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv", ".webm"]


# ---------------------------------------------------------------------------
# Panel helpers
# ---------------------------------------------------------------------------

def _find_video(rgb_dir: Path, stem: str) -> str | None:
    """Return path to the first video whose stem exactly matches *stem*, or None."""
    for ext in _VIDEO_EXTS:
        p = rgb_dir / (stem + ext)
        if p.exists():
            return str(p)
    for ext in _VIDEO_EXTS:
        matches = list(rgb_dir.rglob(stem + ext))
        if matches:
            return str(matches[0])
    return None


def load_frames(vid_path: str | None, n_frames_ref: int,
                panel_w=PANEL_W, panel_h=PANEL_H) -> list[np.ndarray]:
    """Load all frames from *vid_path*, resized to (panel_h, panel_w) BGR.

    Falls back to dark-grey frames of length *n_frames_ref* if the video
    cannot be opened.
    """
    frames = []
    if vid_path and os.path.exists(vid_path):
        cap = cv2.VideoCapture(vid_path)
        while True:
            ret, f = cap.read()
            if not ret:
                break
            frames.append(cv2.resize(f, (panel_w, panel_h)))
        cap.release()

    while len(frames) < n_frames_ref:
        frames.append(np.full((panel_h, panel_w, 3), 40, dtype=np.uint8))

    return frames[:n_frames_ref]


def _n_frames_from_h5(h5_path: str) -> int:
    """Read num_frames from an .h5 pose file."""
    with h5py.File(h5_path, "r") as hf:
        return int(hf.attrs["num_frames"])


def make_panel(frames: list[np.ndarray],
               label_lines: list[str],
               border_color: tuple,
               panel_w=PANEL_W, panel_h=PANEL_H) -> list[np.ndarray]:
    """Return list of (label_bar_h + panel_h, panel_w, 3) BGR frames."""
    bar_h = 14 * len(label_lines) + 6
    out = []
    for frm in frames:
        frm = cv2.resize(frm, (panel_w, panel_h))
        bordered = cv2.copyMakeBorder(frm, 3, 3, 3, 3,
                                      cv2.BORDER_CONSTANT, value=border_color)
        bordered = cv2.resize(bordered, (panel_w, panel_h))
        bar = np.zeros((bar_h, panel_w, 3), dtype=np.uint8)
        for li, line in enumerate(label_lines):
            cv2.putText(bar, line, (3, 12 + li * 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (230, 230, 230), 1, cv2.LINE_AA)
        out.append(np.vstack([bar, bordered]))
    return out


# ---------------------------------------------------------------------------
# Skeleton topology (fallback – static PNG, no cv2 writer needed)
# ---------------------------------------------------------------------------

def _kps_to_numpy(d):
    return {k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in d.items()}


_BODY_EDGES    = [(1,3),(2,4),(3,4),(3,5),(5,7),(4,6),(6,8)]
_FINGER_CHAINS = [[0,1,2,3,4],[0,5,6,7,8],[0,9,10,11,12],[0,13,14,15,16],[0,17,18,19,20]]
_HAND_EDGES    = [(a,b) for ch in _FINGER_CHAINS for a,b in zip(ch,ch[1:])]


def _draw_skeleton(ax, kps: dict, title: str = "", conf_thr: float = 0.1):
    ax.set_aspect('equal')
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
    ax.invert_yaxis(); ax.axis('off')
    ax.set_title(title, fontsize=7, pad=2)

    def mid(arr): return arr[len(arr)//2] if arr.shape[0] else arr

    body  = mid(kps['body']); left = mid(kps['left'])
    right = mid(kps['right']); face = mid(kps['face_all'])

    def edges(joints, pairs, color):
        for a, b in pairs:
            if joints[a,2] > conf_thr and joints[b,2] > conf_thr:
                ax.plot([joints[a,0],joints[b,0]], [joints[a,1],joints[b,1]], color=color, lw=1.2)

    def pts(joints, color, s=8):
        v = joints[joints[:,2] > conf_thr]
        if len(v): ax.scatter(v[:,0], v[:,1], c=color, s=s, zorder=5)

    edges(body, _BODY_EDGES, 'steelblue');   pts(body, 'steelblue')
    edges(left, _HAND_EDGES, 'forestgreen'); pts(left, 'forestgreen', 5)
    edges(right,_HAND_EDGES, 'tomato');      pts(right,'tomato', 5)
    pts(face, 'mediumpurple', 4)


# ---------------------------------------------------------------------------
# Encoder loader
# ---------------------------------------------------------------------------

def setup_encoder(args):
    """Build the pose encoder and load the released weights."""
    return load_encoder(build_encoder(), args.pre_trained_ckpt)


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

@torch.no_grad()
def embed_dataset(encoder, loader, device, dtype):
    encoder.eval()
    feats = []
    for data, mask, _ in loader:
        data = {k: v.to(device=device, dtype=dtype, non_blocking=True) for k,v in data.items()}
        mask = mask.to(device=device, non_blocking=True)
        feats.append(F.normalize(encoder(data, mask), dim=1).cpu())
    return torch.cat(feats, dim=0)


# ---------------------------------------------------------------------------
# Retrieval metrics (R@K, mAP)
# ---------------------------------------------------------------------------

def load_query_labels(csv_path: str | None) -> dict:
    """Map query file stem -> gloss from a CSV with columns `query,gloss`."""
    if not csv_path:
        return {}
    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))
    if rows and not {"query", "gloss"} <= set(rows[0]):
        raise ValueError(f"{csv_path} must have the columns 'query' and 'gloss'")
    return {Path(r["query"].strip()).stem: r["gloss"].strip() for r in rows}


def _is_entry_of(entry_stem: str, sign: str) -> bool:
    """True when a dictionary entry is named `sign` or `sign_<suffix>`."""
    return entry_stem == sign or entry_stem.startswith(sign + "_")


def _gt_indices(sign: str | None, dictionary_names: list[str]) -> set:
    """Dictionary entries that belong to the gloss `sign` (empty if unknown)."""
    if not sign:
        return set()
    return {i for i, name in enumerate(dictionary_names) if _is_entry_of(name, sign)}


def compute_retrieval_metrics(
    sim: torch.Tensor,
    query_glosses: list[str | None],
    dictionary_names: list[str],
    ks: tuple = (1, 5, 10),
) -> dict:
    """Compute R@K and mAP from the query gloss labels (see _gt_indices).

    Unlabelled queries and queries with no matching dictionary entry are skipped.
    """
    first_gt_ranks = []
    aps = []

    for qi, sign in enumerate(query_glosses):
        gt_indices = _gt_indices(sign, dictionary_names)
        if not gt_indices:
            continue

        sorted_idx = sim[qi].argsort(descending=True).tolist()

        # Average Precision
        hits = 0
        ap_sum = 0.0
        for rank, idx in enumerate(sorted_idx, 1):
            if idx in gt_indices:
                hits += 1
                ap_sum += hits / rank
        aps.append(ap_sum / len(gt_indices))

        # Rank of first GT hit
        for rank, idx in enumerate(sorted_idx, 1):
            if idx in gt_indices:
                first_gt_ranks.append(rank)
                break

    if not first_gt_ranks:
        return {}

    results = {"mAP": float(np.mean(aps)), "n_queries": len(first_gt_ranks)}
    for k in ks:
        results[f"R@{k}"] = float(np.mean([r <= k for r in first_gt_ranks]))
    return results


# ---------------------------------------------------------------------------
# Visualisation: RGB video
# ---------------------------------------------------------------------------

def render_retrieval_videos(
    query_names: list[str],
    query_glosses: list[str | None],
    dictionary_names: list[str],
    query_ds: PoseDataset,
    dictionary_ds: PoseDataset,
    query_rgb_dir: Path | None,
    dictionary_rgb_dir: Path | None,
    top_idx: torch.Tensor,
    top_sims: torch.Tensor,
    sim: torch.Tensor,          # full (N_q, N_g) similarity matrix
    output_dir: Path,
    top_k: int = 5,
    max_queries: int = 50,
    panel_w: int = PANEL_W,
    panel_h: int = PANEL_H,
    fps: int = FPS,
):
    """Render one side-by-side .mp4 per query.

    Layout per video:
        title bar
        ROW 1: [ QUERY | Rank-1 | Rank-2 | ... | Rank-k ]
        separator bar
        ROW 2: [ QUERY (repeat) | ground-truth dictionary video + similarity ]
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    n_queries = min(len(query_names), max_queries)
    n_panels  = 1 + top_k
    total_w   = panel_w * n_panels
    title_h   = 28
    sep_h     = 22

    for qi in range(n_queries):
        q_name = query_names[qi]
        q_h5   = str(query_ds.files[qi])
        q_n    = _n_frames_from_h5(q_h5)
        q_vid  = _find_video(query_rgb_dir, q_name) if query_rgb_dir else None

        q_frames = load_frames(q_vid, q_n, panel_w, panel_h)
        q_panels = make_panel(
            q_frames,
            label_lines=[q_name, "QUERY"],
            border_color=(200, 150, 50),   # steel-blue in BGR
            panel_w=panel_w, panel_h=panel_h,
        )

        # -- row 1: top-k retrieved candidates
        cand_panels_list = []
        for rank in range(top_k):
            gi      = top_idx[qi, rank].item()
            sim_val = top_sims[qi, rank].item()
            g_name  = dictionary_names[gi]
            g_h5    = str(dictionary_ds.files[gi])
            g_n     = _n_frames_from_h5(g_h5)
            g_vid   = _find_video(dictionary_rgb_dir, g_name) if dictionary_rgb_dir else None

            g_frames = load_frames(g_vid, g_n, panel_w, panel_h)
            g_panels = make_panel(
                g_frames,
                label_lines=[g_name, f"Rank {rank+1}  sim={sim_val:.3f}"],
                border_color=(160, 160, 160),
                panel_w=panel_w, panel_h=panel_h,
            )
            cand_panels_list.append(g_panels)

        # -- row 2: ground-truth dictionary video
        sign_name = query_glosses[qi] or "-"
        gt_set = _gt_indices(query_glosses[qi], dictionary_names)
        sorted_idx = sim[qi].argsort(descending=True).tolist()
        # best-ranked dictionary entry of the query's gloss (1 = best match)
        gt_gi = next((i for i in sorted_idx if i in gt_set), None)

        if gt_gi is not None:
            gt_sim_val  = sim[qi, gt_gi].item()
            gt_rank     = sorted_idx.index(gt_gi) + 1
            gt_h5       = str(dictionary_ds.files[gt_gi])
            gt_n        = _n_frames_from_h5(gt_h5)
            gt_vid_name = dictionary_names[gt_gi]
            gt_label    = f"{gt_vid_name}  sim={gt_sim_val:.3f}  rank={gt_rank}"
        else:
            # no gloss label, or the gloss has no entry in the dictionary
            gt_sim_val  = None
            gt_rank     = None
            gt_n        = q_n
            gt_vid_name = None
            gt_label    = ("not in dictionary" if query_glosses[qi]
                           else "no gloss label")
        gt_vid = (_find_video(dictionary_rgb_dir, gt_vid_name)
                  if dictionary_rgb_dir and gt_vid_name else None)

        gt_frames = load_frames(gt_vid, gt_n, panel_w, panel_h)
        gt_panels = make_panel(
            gt_frames,
            label_lines=[sign_name, gt_label],
            border_color=(0, 200, 0),   # green = ground truth
            panel_w=panel_w, panel_h=panel_h,
        )

        # -- assemble video
        panel_h_total = q_panels[0].shape[0]
        out_h = title_h + panel_h_total + sep_h + panel_h_total

        vid_path = str(output_dir / f"query_{qi:04d}_{q_name}.mp4")
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        writer   = cv2.VideoWriter(vid_path, fourcc, fps, (total_w, out_h))

        n_frames_total = max(
            len(q_panels),
            max(len(cp) for cp in cand_panels_list),
            len(gt_panels),
        )

        gt_rank_str = str(gt_rank) if gt_rank is not None else "N/A"
        title_bar = np.zeros((title_h, total_w, 3), dtype=np.uint8)
        cv2.putText(title_bar,
                    f"Query: {q_name}   top-{top_k} retrieval  |  sign: {sign_name}  GT rank: {gt_rank_str}",
                    (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (240, 240, 80), 1, cv2.LINE_AA)

        sep_bar = np.full((sep_h, total_w, 3), 25, dtype=np.uint8)
        cv2.putText(sep_bar,
                    f"ROW 1: top-{top_k} retrieved   |   ROW 2: ground-truth dictionary video",
                    (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (180, 180, 180), 1, cv2.LINE_AA)

        for t in range(n_frames_total):
            row1 = np.zeros((panel_h_total, total_w, 3), dtype=np.uint8)
            row1[:, :panel_w] = q_panels[min(t, len(q_panels) - 1)]
            for rank, cp in enumerate(cand_panels_list):
                x0 = (rank + 1) * panel_w
                row1[:, x0:x0 + panel_w] = cp[min(t, len(cp) - 1)]

            # row 2: repeat query on the left, GT video next to it, rest black
            row2 = np.zeros((panel_h_total, total_w, 3), dtype=np.uint8)
            row2[:, :panel_w] = q_panels[min(t, len(q_panels) - 1)]
            row2[:, panel_w:panel_w * 2] = gt_panels[min(t, len(gt_panels) - 1)]

            writer.write(np.vstack([title_bar, row1, sep_bar, row2]))

        writer.release()
        gt_sim_str = f"{gt_sim_val:.3f}" if gt_sim_val is not None else "N/A"
        print(f"  [{qi+1}/{n_queries}] saved {vid_path}  "
              f"(GT: {sign_name}, sim={gt_sim_str}, rank={gt_rank_str})")

    print(f"Saved {n_queries} retrieval video(s) to {output_dir}")


# ---------------------------------------------------------------------------
# Visualisation: skeleton fallback (static PNG per query)
# ---------------------------------------------------------------------------

def render_skeleton_pngs(
    query_names: list[str],
    dictionary_names: list[str],
    query_kps_list: list[dict],
    dictionary_kps_list: list[dict],
    top_idx: torch.Tensor,
    top_sims: torch.Tensor,
    output_dir: Path,
    top_k: int = 5,
    max_queries: int = 50,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    output_dir.mkdir(parents=True, exist_ok=True)
    n_queries = min(len(query_names), max_queries)

    for qi in range(n_queries):
        fig = plt.figure(figsize=(14, 2.8))
        gs  = gridspec.GridSpec(1, 1 + top_k, wspace=0.05)

        ax_q = fig.add_subplot(gs[0, 0])
        _draw_skeleton(ax_q, query_kps_list[qi], title=f"Query\n{query_names[qi]}")
        ax_q.set_facecolor('#f0f4ff')
        for sp in ax_q.spines.values():
            sp.set_visible(True); sp.set_edgecolor('royalblue'); sp.set_linewidth(1.5)

        for rank in range(top_k):
            gi  = top_idx[qi, rank].item()
            sim = top_sims[qi, rank].item()
            _draw_skeleton(fig.add_subplot(gs[0, rank + 1]),
                           dictionary_kps_list[gi],
                           title=f"#{rank+1}  sim={sim:.3f}\n{dictionary_names[gi]}")

        fig.suptitle(f"Top-{top_k} retrieval, query: {query_names[qi]}", fontsize=9)
        fig.savefig(output_dir / f"query_{qi:04d}_{query_names[qi]}.png",
                    bbox_inches='tight', dpi=120)
        plt.close(fig)

    print(f"Saved {n_queries} skeleton PNG(s) to {output_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser("Search a sign dictionary with query videos")
    p.add_argument('--query_dir',          required=True, help='Query .h5 pose directory')
    p.add_argument('--dictionary_dir',     required=True, help='Dictionary .h5 pose directory')
    p.add_argument('--query_rgb_dir',   default=None,
                   help='Query RGB video directory (stems must match .h5 stems). '
                        'When provided, RGB video output is used for visualisation.')
    p.add_argument('--dictionary_rgb_dir', default=None,
                   help='Dictionary RGB video directory (stems must match .h5 stems).')
    p.add_argument('--query_labels', default=None,
                   help='Optional CSV with columns query,gloss (query = file name '
                        'without extension). Enables metrics and the ground-truth panel.')
    p.add_argument('--pre_trained_ckpt', default=None,
                   help='Local weights file (.safetensors). Defaults to '
                        '$SIGNSEEK_CKPT, then the Hugging Face Hub.')
    p.add_argument('--max_frames',   default=MAX_FRAMES, type=int)
    p.add_argument('--batch_size',   default=16,  type=int)
    p.add_argument('--num_workers',  default=4,   type=int)
    p.add_argument('--dtype', default='fp32', choices=['fp32', 'fp16', 'bf16'])
    p.add_argument('--output_dir',   default='output/dictionary_search')
    p.add_argument('--top_k',        default=5,  type=int,
                   help='Number of nearest neighbours to retrieve')
    p.add_argument('--max_vis_queries', default=None, type=int,
                   help='Max number of output videos/PNGs to save (default: all queries)')
    p.add_argument('--panel_w',      default=PANEL_W, type=int,
                   help=f'Panel width in pixels (default: {PANEL_W})')
    p.add_argument('--panel_h',      default=PANEL_H, type=int,
                   help=f'Panel height in pixels (default: {PANEL_H})')
    p.add_argument('--fps',          default=FPS, type=int,
                   help=f'Output video FPS (default: {FPS})')
    p.add_argument('--seed', default=42, type=int)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = {'fp32': torch.float32, 'fp16': torch.float16,
              'bf16': torch.bfloat16}[args.dtype]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    use_rgb = (args.query_rgb_dir is not None) or (args.dictionary_rgb_dir is not None)
    query_rgb_dir   = Path(args.query_rgb_dir)   if args.query_rgb_dir   else None
    dictionary_rgb_dir = Path(args.dictionary_rgb_dir) if args.dictionary_rgb_dir else None

    # Datasets (also needed for names and visualisation frame counts)
    query_ds   = PoseDataset.from_dir(args.query_dir,   max_frames=args.max_frames)
    dictionary_ds = PoseDataset.from_dir(args.dictionary_dir, max_frames=args.max_frames)

    query_names   = [query_ds.name(i)   for i in range(len(query_ds))]
    dictionary_names = [dictionary_ds.name(i) for i in range(len(dictionary_ds))]

    labels = load_query_labels(args.query_labels)
    query_glosses = [labels.get(n) for n in query_names]
    if args.query_labels:
        print(f"Gloss labels for {sum(g is not None for g in query_glosses)}"
              f"/{len(query_names)} queries")

    # Embed
    query_loader = DataLoader(
        query_ds,   batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
    )
    dictionary_loader = DataLoader(
        dictionary_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
    )
    print("Loading encoder...")
    encoder = setup_encoder(args).to(device=device, dtype=dtype)
    n_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad) / 1e6
    print(f"Encoder parameters: {n_params:.1f}M")
    print(f"Embedding {len(query_ds)} queries...")
    query_feats = embed_dataset(encoder, query_loader, device, dtype)
    print(f"Embedding {len(dictionary_ds)} dictionary items...")
    dictionary_feats = embed_dataset(encoder, dictionary_loader, device, dtype)

    # Retrieve top-k
    sim = torch.mm(query_feats.float(), dictionary_feats.float().t())
    top_k = min(args.top_k, len(dictionary_ds))
    top_sims, top_idx = sim.topk(top_k, dim=1, largest=True, sorted=True)

    # Metrics
    metrics = compute_retrieval_metrics(sim, query_glosses, dictionary_names)
    if metrics:
        print("\n=== Retrieval Metrics ===")
        for key, val in metrics.items():
            if isinstance(val, float):
                print(f"  {key}: {val:.4f}")
            else:
                print(f"  {key}: {val}")
        print()

        metrics_path = output_dir / "metrics.json"
        metrics['output_dir'] = str(output_dir)
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved metrics to {metrics_path}")

    print(f"\nTop-{top_k} results (first 10 queries):")
    for qi in range(min(10, len(query_ds))):
        hits = ", ".join(
            f"{dictionary_names[top_idx[qi,r].item()]}({top_sims[qi,r]:.3f})"
            for r in range(top_k)
        )
        print(f"  {query_names[qi]:30s} -> {hits}")

    csv_path = output_dir / "retrieval_results.csv"
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['query'] +
                   [f'top{r+1}' for r in range(top_k)] +
                   [f'sim{r+1}' for r in range(top_k)])
        for qi in range(len(query_ds)):
            w.writerow(
                [query_names[qi]] +
                [dictionary_names[top_idx[qi,r].item()] for r in range(top_k)] +
                [f"{top_sims[qi,r].item():.6f}"      for r in range(top_k)]
            )
    print(f"Saved CSV to {csv_path}")

    # Visualisation
    max_vis = args.max_vis_queries if args.max_vis_queries is not None else len(query_names)
    vis_dir = output_dir / "visualisations"

    if use_rgb:
        print("Generating RGB retrieval videos...")
        render_retrieval_videos(
            query_names, query_glosses, dictionary_names,
            query_ds, dictionary_ds,
            query_rgb_dir, dictionary_rgb_dir,
            top_idx, top_sims,
            sim,
            vis_dir,
            top_k=top_k,
            max_queries=max_vis,
            panel_w=args.panel_w,
            panel_h=args.panel_h,
            fps=args.fps,
        )
    else:
        print("No RGB dirs provided, using skeleton visualisation...")
        query_kps   = [_kps_to_numpy(query_ds[i][0])   for i in range(len(query_ds))]
        dictionary_kps = [_kps_to_numpy(dictionary_ds[i][0]) for i in range(len(dictionary_ds))]
        render_skeleton_pngs(
            query_names, dictionary_names,
            query_kps, dictionary_kps,
            top_idx, top_sims,
            vis_dir,
            top_k=top_k,
            max_queries=max_vis,
        )

    print("Done.")


if __name__ == '__main__':
    main()
