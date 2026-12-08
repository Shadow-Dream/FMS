"""Text–motion retrieval, Fréchet distance, and spatial control metrics."""

import numpy as np
import torch


def frechet_distance(reference, generated):
    """Compute Gaussian Fréchet distance using the symmetric covariance product."""
    if min(len(reference), len(generated)) < 2:
        return None
    left = np.asarray(reference, dtype=np.float64)
    right = np.asarray(generated, dtype=np.float64)
    delta = left.mean(0) - right.mean(0)
    cov_left = np.atleast_2d(np.cov(left, rowvar=False))
    cov_right = np.atleast_2d(np.cov(right, rowvar=False))
    eig, basis = np.linalg.eigh(cov_left)
    root = (basis * np.sqrt(eig.clip(0))) @ basis.T
    middle = root @ cov_right @ root
    trace_root = np.sqrt(np.linalg.eigvalsh(middle).clip(0)).sum()
    return max(0.0, float(delta @ delta + np.trace(cov_left + cov_right) - 2 * trace_root))


def candidate_order(count, seed):
    return torch.randperm(count, generator=torch.Generator().manual_seed(seed)).numpy()


def bibo_r_precision(text, motion, *, seed, retrieval_batch_size=32, groups=None):
    """Raw Euclidean retrieval and matching with a complete final candidate group."""
    count = len(text)
    if count == 0 or text.shape != motion.shape or text.ndim != 2:
        raise ValueError("Expected a nonempty set of paired embeddings.")
    width = retrieval_batch_size
    if count < width:
        raise ValueError("Retrieval requires a full pool of distinct motion candidates.")
    if groups is None:
        order = candidate_order(count, seed)
        groups = np.split(order, range(width, count, width))
    else:
        order = np.concatenate(groups)
        if not np.array_equal(np.sort(order), np.arange(count)):
            raise ValueError("Candidate groups must contain each query once.")

    matches = np.zeros(3, dtype=np.int64)
    for queries in groups:
        if len(queries) > width:
            raise ValueError("A retrieval group exceeds the candidate pool.")
        # Complete the tail candidate pool while scoring only its original queries.
        extras = order[~np.isin(order, queries)][:width - len(queries)]
        candidates = np.concatenate((queries, extras))
        distances = torch.cdist(torch.as_tensor(text[queries]), torch.as_tensor(motion[candidates]))
        ranked = distances.argsort(dim=1).numpy()
        for k in (1, 2, 3):
            matches[k - 1] += (ranked[:, :k] == np.arange(len(queries))[:, None]).any(1).sum()

    return {
        "matching_distance": float(np.linalg.norm(text - motion, axis=1).mean()),
        "r_precision_top1": float(matches[0] * 100 / count),
        "r_precision_top2": float(matches[1] * 100 / count),
        "r_precision_top3": float(matches[2] * 100 / count),
    }


def diversity(reference, generated, *, seed):
    """Sample BiBo distances over the fixed candidate permutation."""
    count = len(reference)
    if count < 2:
        return {"diversity": None, "reference_diversity": None}
    order = candidate_order(count, seed)
    rng = np.random.RandomState(seed)
    times = min(count, 300)

    def mean_distance(embeddings):
        left = order[rng.choice(count, times, replace=False)]
        right = order[rng.choice(count, times, replace=False)]
        return float(np.linalg.norm(embeddings[left] - embeddings[right], axis=1).mean())

    return {
        "diversity": mean_distance(generated),
        "reference_diversity": mean_distance(reference),
    }


def control_errors(joints, targets, mask):
    """Return Euclidean errors on the supplied coordinate axes and active joint-times."""
    mask = mask[:, :66].reshape(-1, 22, 3).astype(bool)
    positions = targets[:, :66].reshape(-1, 22, 3)
    active = mask.any(-1)
    values = np.linalg.norm(np.where(mask, joints - positions, 0), axis=-1)
    return values, active


def scene_control_metrics(errors):
    """Compute the mean and 95th percentile over all designated control errors."""
    return {
        "control_mean_mm": float(errors.mean() * 1000),
        "control_p95_mm": float(np.percentile(errors, 95) * 1000),
    }


def stream_control_metrics(errors, threshold=0.20):
    """Summarize the designated joint targets over an entire set of streams."""
    return {
        "control_targets": len(errors),
        "control_mean_cm": float(errors.mean() * 100),
        "control_p95_cm": float(np.percentile(errors, 95) * 100),
        "control_max_cm": float(errors.max() * 100),
        "pck20": float((errors <= threshold).mean() * 100),
    }


def query_weighted_control_metrics(errors, query_indices, query_count):
    """Score SAMP control with equal query means and a pooled frame percentile."""
    counts = np.bincount(query_indices, minlength=query_count)
    if not (counts > 0).all():
        raise ValueError("SAMP requires at least one pelvis target per caption query.")
    totals = np.bincount(query_indices, weights=errors, minlength=query_count)
    scores = scene_control_metrics(errors)
    scores["control_mean_mm"] = float((totals / counts).mean() * 1000)
    return {key: round(value, 2) for key, value in scores.items()}


def spatial_accuracy(errors, mode):
    if not errors:
        return {}
    pooled = np.concatenate([values[active] for values, active in errors])
    if mode == "stream":
        return stream_control_metrics(pooled)
    if mode == "scene":
        return scene_control_metrics(pooled)

    # Give each motion equal weight and require every active target to meet the threshold.
    # Full-body keyframes apply that criterion per keyframe, then average within each motion.
    success = {}
    for label, threshold in (("sr5", 0.05), ("sr10", 0.10)):
        scores = []
        for values, active in errors:
            frames = active.any(axis=1)
            if active[frames].all():
                scores.append((values[frames] < threshold).all(axis=1).mean())
            else:
                scores.append((values[active] < threshold).all())
        success[label] = float(np.mean(scores) * 100)
    return {"control_mpjpe_cm": float(np.mean([x[m].mean() for x, m in errors]) * 100), **success}


def framewise_contacts(pair):
    first, second = pair[:, 0], pair[:, 1]
    left = np.linalg.norm(first[:, [20, 21], None] - second[:, None], axis=-1)
    right = np.linalg.norm(second[:, [20, 21], None] - first[:, None], axis=-1)
    return (left <= 0.15).any(axis=(1, 2)) | (right <= 0.15).any(axis=(1, 2))
