"""Dictionary retrieval evaluation (the implementation behind the reported numbers)."""

import torch
import torch.nn.functional as F


def evaluate_retrieval(encoder, gallery_loader, query_loader, device=torch.device("cuda")):
    """
    Dictionary retrieval evaluation following the ASL-Citizen protocol
    (Desai et al., 2024; reference impl: microsoft/ASL-citizen-code).

    Per-class similarity = max cosine similarity over the class's gallery
    instances. Classes are ranked by this score and metrics are computed on
    the rank of the correct class:
        DCG = 1 / log2(rank + 2)     (0-based; Appendix B of the paper)
        MRR = 1 / (rank + 1)
        R@K = 1 if correct class is in top-K of the class ranking, else 0

    Args:
        encoder:        nn.Module that maps input data to (B, D) features.
        gallery_loader: DataLoader for gallery/dictionary set, usually train split.
        query_loader:   DataLoader for query set, usually test split.
        device:         Target device.

    Returns:
        dict with keys 'R@1', 'R@5', 'DCG', 'MRR'. R@K values are percentages.
    """
    encoder.eval()

    if hasattr(encoder, "module"):
        model_dtype = next(encoder.module.parameters()).dtype
    else:
        model_dtype = next(encoder.parameters()).dtype

    def _to_device(x):
        if isinstance(x, dict):
            return {
                k: v.to(device=device, dtype=model_dtype, non_blocking=True)
                for k, v in x.items()
            }
        return x.to(device=device, dtype=model_dtype, non_blocking=True)

    def embed_loader(loader, desc):
        all_feats, all_labels = [], []

        for batch in loader:
            data, mask, labels = batch

            data = _to_device(data)
            mask = mask.to(device=device, non_blocking=True)
            labels = labels.view(-1)

            with torch.no_grad():
                feats = encoder(data, mask)          # (B, D)
                feats = F.normalize(feats, dim=1)   # L2 normalize

            all_feats.append(feats.cpu())
            all_labels.append(labels.cpu())

        feats = torch.cat(all_feats, dim=0)
        labels = torch.cat(all_labels, dim=0)

        print(f"  {desc}: {feats.shape[0]} samples, dim={feats.shape[1]}")
        return feats, labels

    print("Embedding gallery...")
    gallery_feats, gallery_labels = embed_loader(gallery_loader, "gallery")

    print("Embedding queries...")
    query_feats, query_labels = embed_loader(query_loader, "query")

    # Cosine similarity (features already L2-normalized).
    sim = torch.mm(query_feats, gallery_feats.t())  # (N_query, N_gallery)

    # Max similarity per class — matches ASL-Citizen reference test_features.py
    # (gloss_dist[g] = min(dist, ...); min cosine distance == max similarity).
    unique_classes, gallery_class_idx = torch.unique(gallery_labels, return_inverse=True)
    num_classes = unique_classes.size(0)
    num_queries = sim.size(0)
    idx = gallery_class_idx.unsqueeze(0).expand(num_queries, -1)
    class_sim = torch.full((num_queries, num_classes), float("-inf"), dtype=sim.dtype)
    class_sim.scatter_reduce_(1, idx, sim, reduce="amax", include_self=False)

    # Full class ranking (DCG/MRR need the rank of the correct class).
    sorted_idx = class_sim.argsort(dim=1, descending=True)
    ranked_classes = unique_classes[sorted_idx]  # (N_query, num_classes)

    k_values = [1, 5]
    recalls = {k: 0 for k in k_values}
    dcg_total = 0.0
    mrr_total = 0.0

    for i in range(num_queries):
        q_label = query_labels[i].item()
        matches = (ranked_classes[i] == q_label).nonzero(as_tuple=True)[0]

        if len(matches) == 0:
            continue

        rank = matches[0].item()
        for k in k_values:
            if rank < k:
                recalls[k] += 1
        dcg_total += 1.0 / torch.log2(torch.tensor(rank + 2.0)).item()
        mrr_total += 1.0 / (rank + 1)

    r1 = 100.0 * recalls[1] / num_queries
    r5 = 100.0 * recalls[5] / num_queries
    dcg = dcg_total / num_queries
    mrr = mrr_total / num_queries

    stats = {
        "R@1": r1,
        "R@5": r5,
        "DCG": dcg,
        "MRR": mrr,
    }

    print(f"Dictionary Retrieval DCG={dcg:.4f}  MRR={mrr:.4f}  R@1={r1:.2f}  R@5={r5:.2f}")

    return stats
