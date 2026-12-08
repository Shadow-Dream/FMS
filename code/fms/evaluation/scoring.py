"""The common evaluation entry point."""

import json
from pathlib import Path

import numpy as np

from fms.config import FPS
from fms.tmr.features import pair_features, xyz, xyz_features

from .metrics import (
    bibo_r_precision,
    control_errors,
    diversity,
    framewise_contacts,
    frechet_distance,
    spatial_accuracy,
)
from .tmr import FrozenEvaluator


def scoring_joints(raw, articulated, prefix):
    positions = xyz(raw)
    if articulated is None:
        return positions
    articulated = xyz(articulated)
    if positions.shape != articulated.shape or not np.isfinite(articulated).all():
        raise ValueError("Articulated joint tracks must cover the same valid frames.")
    # Keep the observed joint tracks when substituting the articulated continuation.
    return np.concatenate((positions[:prefix], articulated[prefix:]), axis=0)


def windows(length, width, stride):
    """Keep short clips whole and include an end-aligned window for longer clips."""
    if length <= width:
        return [slice(0, length)]
    starts = list(range(0, length - width + 1, stride))
    if starts[-1] != length - width:
        starts.append(length - width)
    return [slice(start, start + width) for start in starts]


def reference_motions(path):
    with np.load(path, allow_pickle=False) as source:
        values, lengths = source["motion"], source["lengths"]
        if len(values) != len(lengths) or not (0 < lengths).all() or not (lengths <= values.shape[1]).all():
            raise ValueError("Reference lengths must match valid motion frames.")
        return [xyz(values[i, :int(length)]) for i, length in enumerate(lengths)]


def retrieval(text, generated, reference, options, groups=None):
    candidates = dict(
        seed=options["candidate_seed"], retrieval_batch_size=options["retrieval_pool"], groups=groups,
    )
    scores = bibo_r_precision(text, generated, **candidates)
    scores.update({f"reference_{key}": value for key, value in bibo_r_precision(text, reference, **candidates).items()})
    return scores


def solo_quality(evaluator, items, options, *, reference_length=()):
    generated, reference, captions = zip(*items)
    gen = evaluator.motion(generated)
    truth = evaluator.motion(reference)
    scores = {
        "fid": frechet_distance(truth, gen),
        **diversity(truth, gen, seed=options["candidate_seed"]),
    }
    if options["captions"] == "references":
        # TRUMANS uses one motion per event and six equally weighted retrieval views.
        if any(len(text) != 6 for text in captions):
            raise ValueError("TRUMANS evaluation requires all six reference captions per event.")
        queries = [retrieval(evaluator.text(list(view)), gen, truth, options) for view in zip(*captions)]
        scores.update({key: float(np.mean([view[key] for view in queries])) for key in queries[0]})
    else:
        text = evaluator.text([caption[0] for caption in captions])
        scores.update(retrieval(text, gen, truth, options))
        if reference_length:
            scores["reference_length"] = bibo_r_precision(
                text, evaluator.motion(reference_length), seed=options["candidate_seed"],
                retrieval_batch_size=options["retrieval_pool"],
            )
    return scores


def read_pair_embeddings(path, items, view):
    expected = {name: len(reference) for part in items for _, reference, _, name in part}
    with np.load(path, allow_pickle=False) as source:
        names = source["motions"].tolist()
        lengths = source["lengths"].tolist()
        fields = ["text", "generated", "reference"]
        fid_fields = ["generated_fid", "reference_fid"]
        if any(field in source for field in fid_fields):
            if not all(field in source for field in fid_fields):
                raise ValueError("Supply both paired FID embedding matrices.")
            fields.extend(fid_fields)
        arrays = tuple(np.asarray(source[field], dtype=np.float32) for field in fields)
        lengths_by_motion = dict(zip(names, lengths, strict=True))
        if str(source["view"]) != view or len(lengths_by_motion) != len(names) or lengths_by_motion != expected:
            raise ValueError("Paired TMR embeddings must match every motion, length, and scoring view.")
    for value in arrays:
        if value.ndim != 2 or len(value) != len(names) or not value.shape[1] or not np.isfinite(value).all():
            raise ValueError("Expected finite embedding matrices with one row per directed motion.")
    if len({value.shape for value in arrays[:3]}) != 1:
        raise ValueError("Paired text, generated, and reference embeddings must have matching shapes.")
    if len(arrays) == 3:
        arrays += arrays[1:3]
    elif arrays[3].shape != arrays[4].shape:
        raise ValueError("Generated and reference FID embeddings must have matching shapes.")
    return dict(zip(names, zip(*arrays), strict=True))


def pair_quality(evaluator, items, options, embeddings=None):
    """Average retrieval across participant directions and pool their motion features for FID."""
    generated, references, scores = [], [], []
    encode_motion = getattr(evaluator, "motion_embeddings", None)

    def encode(sequences):
        if encode_motion is not None:
            return encode_motion(sequences)
        embeddings = evaluator.motion(sequences)
        return embeddings, embeddings

    for part in items:
        gen, truth, captions, names = zip(*part)
        if embeddings is None:
            text_embed = evaluator.text([caption[0] for caption in captions])
            gen_embed, gen_fid = encode(gen)
            truth_embed, truth_fid = encode(truth)
        else:
            rows = [embeddings[name] for name in names]
            text_embed, gen_embed, truth_embed, gen_fid, truth_fid = (np.stack(column) for column in zip(*rows))
        generated.append(gen_fid)
        references.append(truth_fid)
        scores.append({
            **retrieval(text_embed, gen_embed, truth_embed, options),
            **diversity(truth_embed, gen_embed, seed=options["candidate_seed"]),
        })
    average = {
        key: float(np.mean([score[key] for score in scores])) if all(score[key] is not None for score in scores) else None
        for key in scores[0]
    }
    return {"fid": frechet_distance(np.concatenate(references), np.concatenate(generated)), **average}


def stream_quality(evaluator, items, options, step, motion_references, transitions):
    """Score instruction alignment, continuous motion windows, and transition windows."""
    from .tracks import timed_features

    generated_actions, reference_actions, captions, candidate_groups = [], [], [], []
    motion_windows, predicted_transitions = [], []
    width = options["window_frames"]
    stride = options["window_stride"]
    radius = options["transition_frames"] // 2
    for generated, reference, timeline, clock, action_reference in items:
        starts, ends, texts = timeline
        count = len(captions)
        candidate_groups.append(np.arange(count, count + len(texts)))
        captions.extend(texts.tolist())
        if clock is None:
            generated_actions.extend(xyz_features(generated[a:b:step]) for a, b in zip(starts, ends))
        else:
            generated_actions.extend(timed_features(generated, np.arange(a, b, 2 * step), 2) for a, b in clock)
        if action_reference is None:
            reference_actions.extend(xyz_features(reference[a:b:step]) for a, b in zip(starts, ends))
        else:
            reference_actions.extend(xyz_features(action) for action in action_reference)
        motion_windows.extend(xyz_features(generated[clip][::step]) for clip in windows(len(generated), width, stride))
        for index, boundary in enumerate(starts[1:], start=1):
            if boundary < radius or boundary + radius > len(generated):
                raise ValueError("An instruction switch lacks the required context for its transition window.")
            if clock is None:
                predicted_transitions.append(xyz_features(generated[boundary - radius:boundary + radius:step]))
            else:
                ticks = clock[index, 0] + 2 * np.arange(-radius, radius, step)
                predicted_transitions.append(timed_features(generated, ticks, 2))
    scores = retrieval(
        evaluator.text(captions), evaluator.motion(generated_actions), evaluator.motion(reference_actions), options, candidate_groups,
    )
    scores.update(actions=len(captions), motion_fid=None, transition_fid=None)
    if motion_references is not None:
        reference_windows = [
            xyz_features(motion[clip][::step])
            for motion in reference_motions(motion_references)
            for clip in windows(len(motion), width, stride)
        ]
        scores["motion_fid"] = frechet_distance(evaluator.motion(reference_windows), evaluator.motion(motion_windows))
    if transitions is not None and predicted_transitions:
        reference_windows = reference_motions(transitions)
        if any(len(motion) != options["transition_frames"] for motion in reference_windows):
            raise ValueError("Transition references must span exactly three seconds.")
        scores["transition_fid"] = frechet_distance(
            evaluator.motion([xyz_features(motion[::step]) for motion in reference_windows]),
            evaluator.motion(predicted_transitions),
        )
    return scores


def prediction_files(source):
    source = Path(source)
    if source.is_file():
        return [source]
    available = {item.name: item for item in source.glob("*.npz")}
    index = source / "index.json"
    if not index.is_file():
        return [available[name] for name in sorted(available)]
    with index.open(encoding="utf-8") as listing:
        names = json.load(listing)["motions"]
    if len(set(names)) != len(names) or set(names) != set(available):
        raise ValueError("The generated motions must match the complete evaluation index.")
    return [available[name] for name in names]


def evaluate(config, directory, device, *, transitions=None, motion_references=None, view=None,
             weights=None, embeddings=None, evaluator=None):
    """Evaluate trajectories against matched references.

    A supplied frozen evaluator exposes motion(sequences) and text(captions),
    returning matching two-dimensional arrays of embeddings. Its motion input
    is a list of variable-length 10 Hz feature arrays with 66 columns for a
    single participant or 264 columns for both participants' XYZ and forward displacements.
    """
    options = config["evaluation"]
    is_stream = "window_frames" in options
    is_pair = options.get("paired", False)
    if is_stream and (motion_references is None or transitions is None):
        raise ValueError("Supply the held-out motion and transition reference sets for stream evaluation.")
    if sum(value is not None for value in (weights, embeddings, evaluator)) > 1:
        raise ValueError("Supply one evaluator, embedding archive, or evaluator weight file.")
    if not is_pair and embeddings is not None:
        raise ValueError("Precomputed paired embeddings are only used for reaction evaluation.")
    step = FPS // options["fps"]
    view = view or options.get("view")
    if view not in {None, "full", "suffix"}:
        raise ValueError("Evaluation view must be full or suffix.")

    solo, pairs, streams, errors = [], ([], []), [], []
    reference_length = []
    fixed_continuation = options.get("continuation_frames")
    contact = np.zeros(3, dtype=np.int64)
    observed_prefix = fixed_view = None
    for file in prediction_files(directory):
        with np.load(file, allow_pickle=False) as data:
            generated, reference = data["generated"], data["reference"]
            prefix, role = int(data["prefix"]), int(data["role"])
            frames = len(reference)
            fixed = bool(data.get("fixed_continuation", len(generated) != frames))
            if generated.shape[1:] != reference.shape[1:] and not (
                    is_stream and generated.shape[1:] == (268,) and reference.shape[1:] == (22, 3)):
                raise ValueError("Generated and reference trajectories must have the same joint layout.")
            if fixed:
                if fixed_continuation is None or len(generated) != prefix + fixed_continuation:
                    raise ValueError("The trajectory must cover the configured fixed continuation.")
            elif len(generated) != frames:
                raise ValueError("The trajectory must end at the reference endpoint.")
            if frames < options["min_frames"]:
                continue
            if prefix not in (0, options["prefix_frames"]) or prefix >= frames:
                raise ValueError("Invalid observed prefix.")
            if not is_stream and frames > options["max_frames"]:
                raise ValueError("Evaluation exceeds the configured maximum duration.")
            if observed_prefix is not None and prefix != observed_prefix:
                raise ValueError("Evaluate cold start and continuation in separate runs.")
            if fixed_view is not None and fixed != fixed_view:
                raise ValueError("Evaluate fixed and reference-length trajectories in separate runs.")
            observed_prefix = prefix
            fixed_view = fixed
            if prefix and not np.array_equal(generated[:prefix], reference[:prefix]):
                raise ValueError("The observed prefix must match the reference exactly.")
            if not (np.isfinite(reference).all() and np.isfinite(generated).all()):
                raise ValueError("Motion contains a nonfinite value.")

            if is_stream:
                timeline = data["instruction_start"], data["instruction_end"], data["instruction_text"]
                starts, ends, texts = timeline
                if not (len(starts) == len(ends) == len(texts)) or len(starts) == 0:
                    raise ValueError("Each instruction requires a start, an end, and text.")
                durations = ends - starts
                if starts[0] != 0 or ends[-1] != frames or not np.array_equal(starts[1:], ends[:-1]):
                    raise ValueError("Instruction intervals must cover the stream consecutively.")
                if ((durations < options["min_frames"]) | (durations > options["max_frames"])).any():
                    raise ValueError("BABEL action retrieval requires intervals spanning two to ten seconds.")
                clock = data.get("instruction_clock60")
                if clock is not None and (clock.shape != (len(starts), 2)
                        or not np.array_equal((clock + 1) // 2, np.stack((starts, ends), axis=-1))):
                    raise ValueError("BABEL annotation times must match the executed 30 Hz instruction boundaries.")
                actions = None
                if "action_motion" in data:
                    lengths = data["action_lengths"]
                    tracks = data["action_motion"]
                    if (lengths.shape != (len(starts),) or tracks.shape[0] != len(starts)
                            or not ((0 < lengths) & (lengths <= tracks.shape[1])).all()):
                        raise ValueError("Supply one nonempty reference track per BABEL instruction.")
                    actions = [xyz(track[:int(length)]) for track, length in zip(tracks, lengths, strict=True)]
                streams.append((xyz(generated), xyz(reference), timeline, clock, actions))
            else:
                start = prefix if view == "suffix" or (view is None and fixed) else 0
                captions = [str(text) for text in data["captions"]]
                if not captions:
                    raise ValueError("Each motion requires a caption.")
                if is_pair:
                    if role not in (0, 1) or not np.array_equal(generated[:, 1 - role], reference[:, 1 - role]):
                        raise ValueError("A directed pair must preserve the observed participant.")
                    if options["captions"] == "role" and len(captions) > 1:
                        captions = [captions[role]]
                    gt, pred = xyz(reference[start::step]), xyz(generated[start::step])
                    initial = xyz(reference[:1])[0]
                    pairs[role].append((pair_features(pred, initial), pair_features(gt, initial), captions, file.name))
                    truth_contact, pred_contact = framewise_contacts(gt), framewise_contacts(pred)
                    contact += ((truth_contact & pred_contact).sum(),
                                (~truth_contact & pred_contact).sum(),
                                (truth_contact & ~pred_contact).sum())
                else:
                    if options["captions"] == "each" and len(captions) != 1:
                        raise ValueError("Each SAMP caption requires its own generated/reference entry.")
                    if options.get("geometry", "xyz") == "fk":
                        reference_joints = data.get("reference_joints")
                        generated_joints = data.get("generated_joints")
                        if reference_joints is None or generated_joints is None:
                            raise ValueError("Scene evaluation requires articulated prediction and reference joints.")
                        gt = scoring_joints(reference, reference_joints, prefix)
                        pred = scoring_joints(generated, generated_joints, prefix)
                    else:
                        gt, pred = xyz(reference), xyz(generated)
                    # Fixed-horizon quality compares new motion with the full
                    # valid reference. The second retrieval view also
                    # includes the observed prefix through the reference endpoint.
                    reference_start = 0 if fixed else start
                    solo.append((xyz_features(pred[start::step]), xyz_features(gt[reference_start::step]), captions))
                    if fixed:
                        reference_length.append(xyz_features(pred[:frames:step]))

            if not is_pair and "control_mask" in data:
                mask = data["control_mask"][prefix:]
                if options.get("control_targets") == "reference_pelvis":
                    if not mask[:, :3].any():
                        continue
                    # SAMP scores the native reference pelvis at every frame in
                    # the generated continuation. The input trajectory supplies
                    # the 10 Hz conditioning knots for generation.
                    pred = xyz(generated[prefix:])[:, 0].astype(np.float64)
                    goal = xyz(reference[prefix:])[:, 0]
                    values = np.linalg.norm(pred - goal, axis=-1)
                    active = np.ones(values.shape, dtype=bool)
                else:
                    positions = scoring_joints(generated, data.get("control_joints", data.get("generated_joints")), prefix)
                    values, active = control_errors(positions[prefix:], data["control_value"][prefix:], mask)
                if active.any():
                    errors.append((values, active))

    if is_pair:
        matched = pairs[0] and len(pairs[0]) == len(pairs[1])
        if not matched or any(not np.array_equal(left[1], right[1]) for left, right in zip(*pairs)):
            raise ValueError("Evaluation requires matching reference sequences in both directions.")
    if not (solo or pairs[0] or streams):
        raise ValueError("Found no eligible motion for evaluation.")

    if embeddings is not None:
        embeddings = read_pair_embeddings(embeddings, pairs, view or "full")
    elif evaluator is None:
        evaluator = FrozenEvaluator(options["tmr"], device, weights=weights)
    if is_stream:
        scores = stream_quality(evaluator, streams, options, step, motion_references, transitions)
        scores["streams"] = len(streams)
    elif is_pair:
        scores = pair_quality(evaluator, pairs, options, embeddings)
        tp, fp, fn = map(int, contact)
        scores.update(
            pairs=len(pairs[0]), queries=2 * len(pairs[0]),
            contact_f1=100 * (2 * tp) / max(2 * tp + fp + fn, 1),
        )
    else:
        scores = solo_quality(evaluator, solo, options, reference_length=reference_length)
        scores.update(motions=len(solo), queries=sum(
            len(item[2]) if options["captions"] == "references" else 1 for item in solo
        ))
    mode = "stream" if is_stream else "scene" if config["condition"] in {"scene", "joint_scene"} else "motion"
    return {**scores, **spatial_accuracy(errors, mode)}
