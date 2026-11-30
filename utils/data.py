from torch.utils.data import DataLoader, SequentialSampler

from configs import get_dataset_config
from pose_data import PoseDataset, collate_fn


def create_dataloader(dataset, batch_size, num_workers=8, pin_memory=True):
    """In-order loader over the whole dataset (no shuffling, no dropped samples)."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=SequentialSampler(dataset),
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        drop_last=False,
    )


def setup_dataloaders(args):
    """Return (gallery_loader, query_loader): the train and test splits."""
    config = get_dataset_config(args.dataset)
    pose_dir = str(config.pose_dir)
    loaders = []
    for csv_path in (config.train_labels, config.test_labels):
        ds = PoseDataset.from_csv(str(csv_path), pose_dir)
        loaders.append(create_dataloader(ds, args.batch_size, args.num_workers, args.pin_mem))
    return tuple(loaders)
