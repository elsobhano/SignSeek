"""Evaluation datasets: label splits (shipped in ./data) and pose directories.

Pose .h5 files live outside the repo under $SIGNSEEK_DATA_ROOT, one file per
clip named <video_id>.h5. Retrieval uses the train split as the dictionary
(gallery) and the test split as the queries.
"""

import os
from dataclasses import dataclass
from pathlib import Path


DATA_ROOT = Path(os.environ.get("SIGNSEEK_DATA_ROOT", "datasets")).expanduser()
LABEL_ROOT = Path(__file__).resolve().parents[1] / "data"


@dataclass
class DatasetConfig:
    name: str
    train_labels: Path
    test_labels: Path
    pose_dir: Path


DATASETS = {
    "WLASL": DatasetConfig(
        name="WLASL",
        train_labels=LABEL_ROOT / "WLASL/wlasl_train.csv",
        test_labels=LABEL_ROOT / "WLASL/wlasl_test.csv",
        pose_dir=DATA_ROOT / "WLASL/version2/Pose",
    ),
    "ASL_Citizen": DatasetConfig(
        name="ASL_Citizen",
        train_labels=LABEL_ROOT / "ASL_CITIZEN/train_processed.csv",
        test_labels=LABEL_ROOT / "ASL_CITIZEN/test_processed.csv",
        pose_dir=DATA_ROOT / "ASL_Citizen/rtm_pose_192",
    ),
    "NMF_CSL": DatasetConfig(
        name="NMF_CSL",
        train_labels=LABEL_ROOT / "NMF_CSL/train.csv",
        test_labels=LABEL_ROOT / "NMF_CSL/test.csv",
        pose_dir=DATA_ROOT / "nmfcsl/rtm_pose_192",
    ),
}


def get_dataset_config(name: str) -> DatasetConfig:
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(DATASETS)}")
    cfg = DATASETS[name]
    if not cfg.pose_dir.is_dir():
        print(f"[configs] pose directory not found: {cfg.pose_dir} "
              f"(set SIGNSEEK_DATA_ROOT)")
    return cfg
