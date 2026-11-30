"""Pose loading and batching for RTMPose COCO-WholeBody (133 keypoint) .h5 files.

Each .h5 file holds one clip:
    attrs['num_frames']    number of frames T
    'keypoints'            (T, 133, 2) x, y
    'keypoint_scores'      (T, 133)    confidence

A clip is split into four articulators, each normalised and returned as
(T, J, 3) tensors of [x, y, confidence]:
    body      9 joints, cropped and scaled to [-1, 1]
    left      21 joints, relative to the wrist, same scale as the body
    right     21 joints, relative to the wrist, same scale as the body
    face_all  18 joints, relative to the nose tip, same scale as the body
Joints with confidence <= 0.3 are zeroed.
"""

import copy
import os
import random
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


PARTS = ['body', 'left', 'right', 'face_all']
PART_JOINTS = {'body': 9, 'left': 21, 'right': 21, 'face_all': 18}

BODY_INDICES = [0] + list(range(3, 11))
LEFT_HAND = slice(91, 112)
RIGHT_HAND = slice(112, 133)
# Every other facial contour point (9), the inner lip ring (8), and the nose tip
# last (1), which is the per-frame face origin.
FACE_INDICES = list(range(23, 40))[::2] + list(range(83, 91)) + [53]

CONF_THR = 0.3
MAX_FRAMES = 256


def read_pose_h5(path):
    """Return per-frame lists of (1, 133, 2) keypoints and (1, 133) scores."""
    if not os.path.exists(path):
        raise FileNotFoundError(f'Keypoint file {path} does not exist.')
    keypoints, scores = [], []
    with h5py.File(path, 'r') as hf:
        for i in range(hf.attrs['num_frames']):
            keypoints.append(hf['keypoints'][i:i + 1])
            scores.append(hf['keypoint_scores'][i:i + 1])
    return keypoints, scores


def sample_frame_indices(num_frames, max_frames=MAX_FRAMES):
    """All frames, or a sorted random subset of `max_frames` for longer clips."""
    if num_frames > max_frames:
        return sorted(random.sample(range(num_frames), k=max_frames))
    return list(range(num_frames))


def crop_scale(motion, thr=CONF_THR):
    """Crop to the confident keypoints' bounding square and scale to [-1, 1].

    motion: (T, J, 3) [x, y, conf]. Returns (result, scale); scale is 0 when
    there are too few confident keypoints.
    """
    result = copy.deepcopy(motion)
    valid_coords = motion[motion[..., 2] > thr][:, :2]
    if len(valid_coords) < 4:
        return np.zeros(motion.shape), 0
    xmin, xmax = min(valid_coords[:, 0]), max(valid_coords[:, 0])
    ymin, ymax = min(valid_coords[:, 1]), max(valid_coords[:, 1])
    # The `* 1` is intentional: with NumPy 1.x it promotes the float32 scale to
    # float64, and the reported numbers were computed with that arithmetic.
    scale = max(xmax - xmin, ymax - ymin) * 1
    if scale == 0:
        return np.zeros(motion.shape), 0
    xs = (xmin + xmax - scale) / 2
    ys = (ymin + ymax - scale) / 2
    result[..., :2] = (motion[..., :2] - [xs, ys]) / scale
    result[..., :2] = (result[..., :2] - 0.5) * 2
    result = np.clip(result, -1, 1)
    result[result[..., 2] <= thr] = 0
    return result, scale


def split_articulators(keypoints, scores):
    """Turn per-frame keypoints/scores into {part: (T, J, 3) float tensor}."""
    if len(keypoints) == 0:
        return {p: torch.zeros((0, n, 3), dtype=torch.float32) for p, n in PART_JOINTS.items()}

    out = {}
    scale = None
    for part in PARTS:  # body first: it sets the scale for the other parts
        kps, confs = [], []
        for skeleton, conf in zip(keypoints, scores):
            skeleton, conf = skeleton[0], conf[0]
            if part == 'body':
                kp, c = skeleton[BODY_INDICES, :], conf[BODY_INDICES]
            elif part == 'left':
                kp, c = skeleton[LEFT_HAND, :], conf[LEFT_HAND]
                kp = kp - kp[0, :]
            elif part == 'right':
                kp, c = skeleton[RIGHT_HAND, :], conf[RIGHT_HAND]
                kp = kp - kp[0, :]
            else:  # face_all
                kp, c = skeleton[FACE_INDICES, :], conf[FACE_INDICES]
                kp = kp - kp[-1, :]
            kps.append(kp)
            confs.append(c)

        motion = np.concatenate([np.stack(kps), np.stack(confs)[..., None]], axis=-1)
        if part == 'body':
            result, scale = crop_scale(motion)
        elif scale == 0:
            result = np.zeros(motion.shape)
        else:
            result = motion
            result[..., :2] = result[..., :2] / scale
            result = np.clip(result, -1, 1)
            result[result[..., 2] <= CONF_THR] = 0
        out[part] = torch.tensor(result, dtype=torch.float32)
    return out


def load_pose(path, max_frames=MAX_FRAMES):
    """Read one .h5 clip and return its normalised articulators."""
    keypoints, scores = read_pose_h5(path)
    idx = sample_frame_indices(len(scores), max_frames)
    return split_articulators([keypoints[i] for i in idx], [scores[i] for i in idx])


def collate_fn(batch):
    """Pad clips to the longest in the batch by repeating their last frame.

    Returns (keypoints, mask, labels): keypoints is {part: (B, T, J, 3)}, mask is
    (B, T) bool with True for real frames.
    """
    views, labels = zip(*batch)
    max_len = max(v[PARTS[0]].shape[0] for v in views)
    keypoints = {
        part: torch.stack([
            torch.cat((v[part], v[part][-1:].expand(max_len - v[part].shape[0], -1, -1)))
            for v in views
        ])
        for part in PARTS
    }
    mask = torch.stack([
        torch.cat((torch.ones(v[PARTS[0]].shape[0], dtype=torch.bool),
                   torch.zeros(max_len - v[PARTS[0]].shape[0], dtype=torch.bool)))
        for v in views
    ])
    return keypoints, mask, torch.stack(labels)


class PoseDataset(Dataset):
    """A list of .h5 pose files with integer labels (-1 when no labels are given)."""

    def __init__(self, files, labels=None, max_frames=MAX_FRAMES):
        super().__init__()
        self.files = [Path(f) for f in files]
        self.labels = list(labels) if labels is not None else [-1] * len(self.files)
        self.max_frames = max_frames
        self.data = None  # the split's DataFrame, when built from a CSV

    @classmethod
    def from_csv(cls, csv_path, pose_dir, max_frames=MAX_FRAMES):
        """A dataset split: CSV with 'video_id' and 'label' columns."""
        data = pd.read_csv(csv_path, sep=",", dtype={'video_id': str})
        files = [os.path.join(pose_dir, vid + '.h5') for vid in data['video_id']]
        ds = cls(files, data['label'].astype(int), max_frames=max_frames)
        ds.data = data
        print(f"PoseDataset: {len(ds)} clips, {data['label'].nunique()} classes "
              f"from {csv_path}, pose_dir={pose_dir}")
        return ds

    @classmethod
    def from_dir(cls, pose_dir, max_frames=MAX_FRAMES):
        """Every .h5 file under `pose_dir` (recursive), sorted, with no labels."""
        files = sorted(Path(pose_dir).rglob("*.h5"))
        if not files:
            raise FileNotFoundError(f"No .h5 files found under {pose_dir}")
        print(f"PoseDataset: {len(files)} files in {pose_dir}")
        return cls(files, max_frames=max_frames)

    def __len__(self):
        return len(self.files)

    def name(self, i):
        return self.files[i].stem

    def __getitem__(self, i):
        kps = load_pose(str(self.files[i]), self.max_frames)
        return kps, torch.tensor(int(self.labels[i]), dtype=torch.long)
