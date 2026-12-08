"""Score joint tracks with frozen evaluators and reference features."""

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from fms.config import FPS

from .metrics import (
    bibo_r_precision,
    framewise_contacts,
    frechet_distance,
    query_weighted_control_metrics,
    scene_control_metrics,
    stream_control_metrics,
)
from .scoring import pair_features, windows, xyz_features
from .tmr import FrozenEvaluator

ANNOTATION_FPS = 60


def arrays(directory, name):
    with np.load(directory / f"{name}.npz", allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def tracks(directory, name, count):
    source = arrays(directory, name)
    positions, lengths = source["positions"], source["lengths"]
    if (lengths.shape != (count,) or lengths.dtype.kind not in "iu" or (lengths <= 0).any()
            or lengths.sum() != len(positions) or positions.shape[1:] not in ((22, 3), (2, 22, 3))
            or not np.isfinite(positions).all()):
        raise ValueError("Expected finite joint tracks with one positive length per sequence.")
    return positions, lengths


def split_tracks(positions, lengths):
    return np.split(positions, np.cumsum(lengths)[:-1])


def timed_features(positions, ticks, frame_ticks):
    # Sample the original joint tracks directly at the annotation times.
    lower = ticks // frame_ticks
    upper = (ticks + frame_ticks - 1) // frame_ticks
    if lower[0] < 0 or upper[-1] >= len(positions):
        raise ValueError("An annotated interval extends outside its motion stream.")
    fraction = (ticks % frame_ticks / frame_ticks)[:, None, None]
    joints = positions[lower] + fraction * (positions[upper] - positions[lower])
    return xyz_features(joints)


def encode_stream(evaluator, directory, clips, options, native_fps):
    if ANNOTATION_FPS % native_fps or FPS % options["fps"]:
        raise ValueError("The annotated and scoring clocks must align with the motion rates.")
    frame_ticks = ANNOTATION_FPS // native_fps
    canonical_ticks = ANNOTATION_FPS // FPS
    step = FPS // options["fps"]
    tick_step = canonical_ticks * step
    radius = options["transition_frames"] // (2 * step)

    actions, transitions = [], []
    intervals = arrays(directory, "instructions")["intervals"]
    if (intervals.ndim != 2 or intervals.shape[1] != 4
            or not len(intervals) or intervals.dtype.kind not in "iu"):
        raise ValueError("Expected integer stream indices, start and stop ticks, and action lengths.")
    streams, starts, stops, lengths = intervals.astype(np.int64, copy=False).T
    first = np.r_[True, streams[1:] != streams[:-1]]
    if (not np.array_equal(streams[first], np.arange(len(clips))) or np.any(starts[first] != 0)
            or not np.array_equal(starts[1:][~first[1:]], stops[:-1][~first[1:]])
            or np.any(lengths <= 0) or np.any(starts + tick_step * (lengths - 1) >= stops)):
        raise ValueError("Action intervals must cover every stream in order.")

    # Keep the same physical duration and window boundaries at each native rate.
    end_ticks = stops[np.r_[first[1:], True]]
    frame_counts = (end_ticks + canonical_ticks - 1) // canonical_ticks
    for clip, count in zip(clips, frame_counts, strict=True):
        if ((count - 1) * canonical_ticks > (len(clip) - 1) * frame_ticks
                or (native_fps == FPS and count != len(clip))):
            raise ValueError("Motion tracks must cover the annotated stream duration.")

    for stream, start, length, begins_stream in zip(streams, starts, lengths, first, strict=True):
        ticks = start + tick_step * np.arange(length)
        actions.append(timed_features(clips[stream], ticks, frame_ticks))
        if not begins_stream:
            ticks = start + tick_step * np.arange(-radius, radius)
            transitions.append(timed_features(clips[stream], ticks, frame_ticks))
    long_windows = [
        timed_features(clip, canonical_ticks * np.arange(interval.start, interval.stop, step), frame_ticks)
        for clip, count in zip(clips, frame_counts, strict=True)
        for interval in windows(count, options["window_frames"], options["window_stride"])
    ]
    action_embedding = evaluator.motion(actions)
    return action_embedding, {
        "action_fid": action_embedding,
        "motion_fid": evaluator.motion(long_windows),
        "transition_fid": evaluator.motion(transitions),
    }


@contextmanager
def scoring_precision():
    # Use full-precision arithmetic for the frozen Transformer encoders.
    matmul = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.mha.set_fastpath_enabled(False)
        yield
    finally:
        torch.set_float32_matmul_precision(matmul)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.backends.mha.set_fastpath_enabled(fastpath)


def encode_tracks(directory, clips, spec, options, device, step):
    evaluator = FrozenEvaluator(spec.get("tmr", options["tmr"]), device, motion_only=True)
    if "window_frames" in options:
        return encode_stream(evaluator, directory, clips, options, spec["fps"])
    if options.get("paired", False):
        features = [pair_features(clip[::step], clip[0]) for clip in clips]
    else:
        features = [xyz_features(clip[::step]) for clip in clips]
    retrieval, projection = evaluator.motion_embeddings(features)
    return retrieval, {"fid": projection}


def retrieval_scores(source, options, generated):
    text, rows = source["text"], source["motion_indices"]
    views = []
    for i, (captions, indices, order, sizes) in enumerate(zip(
            text, rows, source["candidate_order"], source["group_sizes"], strict=True)):
        if (indices.shape != order.shape or order.shape != (len(captions),)
                or (indices < 0).any() or (indices >= len(generated)).any()
                or (sizes <= 0).any() or sizes.sum() != len(order)):
            raise ValueError("Each retrieval view requires aligned embeddings and candidate groups.")
        features = generated[indices]
        groups = np.split(order, np.cumsum(sizes)[:-1])
        scores = bibo_r_precision(captions, features, seed=options["candidate_seed"],
                                  retrieval_batch_size=options["retrieval_pool"], groups=groups)
        if "diversity_indices" in source:
            left, right = source["diversity_indices"][i]
            scores["diversity"] = float(np.linalg.norm(features[left] - features[right], axis=1).mean())
        views.append(scores)
    return {key: float(np.mean([view[key] for view in views])) for key in views[0]}


def control_scores(positions, lengths, source, protocol, *, query_weighted=False):
    row, frame, joint = source["indices"].T
    targets, axes = source["targets"], source["axes"]
    if (not len(row) or (row < 0).any() or (row >= len(lengths)).any()
            or (frame < 0).any() or (frame >= lengths[row]).any() or (joint < 0).any() or (joint >= 22).any()
            or targets.shape != axes.shape or targets.shape != (len(row), 3) or not axes.any(axis=1).all()):
        raise ValueError("Each spatial target requires a valid time, joint, and axis mask.")
    offsets = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    delta = positions[offsets[row] + frame, joint].astype(np.float64) - targets
    errors = np.linalg.norm(np.where(axes, delta, 0), axis=1)
    reduction = protocol["reduction"]
    if reduction == "pck":
        return stream_control_metrics(errors, protocol["threshold"])
    if reduction == "scene":
        if query_weighted:
            return query_weighted_control_metrics(errors, row, len(lengths))
        return scene_control_metrics(errors)

    counts = np.bincount(row, minlength=len(lengths))
    if not (counts > 0).all():
        raise ValueError("The sequence mean requires at least one control per sequence.")
    mean = (np.bincount(row, weights=errors, minlength=len(lengths)) / counts).mean()

    threshold = protocol["threshold"]
    if reduction == "sequence":
        largest = np.zeros(len(lengths))
        np.maximum.at(largest, row, errors)
        success = (largest < threshold).mean()
    elif reduction == "keyframe":
        # Check all joints of each requested pose, then average keyframes per sequence.
        times, group = np.unique(offsets[row] + frame, return_inverse=True)
        largest = np.zeros(len(times))
        np.maximum.at(largest, group, errors)
        owners = np.searchsorted(offsets, times, side="right") - 1
        success = (np.bincount(owners, weights=largest < threshold) / np.bincount(owners)).mean()
    else:
        raise ValueError("Unknown control reduction.")
    return {"mpjpe_cm": float(mean * 100), f"sr{round(threshold * 100)}": float(success * 100)}


def contact_score(directory, clips, step):
    truth = arrays(directory, "contact")["reference"]
    proposed = np.concatenate([framewise_contacts(clip[::step]) for clip in clips])
    if truth.shape != proposed.shape or truth.dtype != np.bool_:
        raise ValueError("The contact labels must cover all valid frames in both directions.")
    denominator = np.count_nonzero(proposed) + np.count_nonzero(truth)
    return float(200 * np.count_nonzero(proposed & truth) / max(1, denominator))


def evaluate_tracks(config, directory, device, *, query_weighted=False):
    """Encode the supplied trajectories and score them against fixed reference features."""
    directory = Path(directory)
    with (directory / "attribute.json").open(encoding="utf-8") as source:
        spec = json.load(source)
    if config["dataset"] != spec["dataset"]:
        raise ValueError("Select the configuration for the supplied joint tracks.")
    if query_weighted and spec["dataset"] != "samp":
        raise ValueError("Query-weighted control scoring uses the SAMP trajectory layout.")
    options = config["evaluation"]
    step, remainder = divmod(spec["fps"], options["fps"])
    if step < 1 or remainder:
        raise ValueError("The evaluator frame rate must divide the motion frame rate.")
    count = spec["sequences"]
    positions, lengths = tracks(directory, "motion", count)
    clips = split_tracks(positions, lengths)
    with scoring_precision():
        generated, projections = encode_tracks(directory, clips, spec, options, device, step)

    retrieval = arrays(directory, "retrieval")
    scores = {"sequences": count, "retrieval_queries": int(np.prod(retrieval["text"].shape[:2]))}
    scores.update(retrieval_scores(retrieval, options, generated))
    for metric in spec["fid"]:
        values = arrays(directory, metric)
        scores[metric] = frechet_distance(values["reference"], projections[metric])
    for control in spec.get("controls", []):
        name = control["name"]
        case = arrays(directory, f"control_{name}" if name else "control")
        source = tracks(directory, control["motion"], count) if name else (positions, lengths)
        result = control_scores(*source, case, control, query_weighted=query_weighted)
        if name:
            scores.setdefault("control", {})[name] = result
        else:
            scores.update(result)
    if spec.get("contact", False):
        scores["contact_f1"] = contact_score(directory, clips, step)
    return scores
