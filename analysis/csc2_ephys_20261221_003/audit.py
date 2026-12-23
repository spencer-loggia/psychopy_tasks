"""Join pilot behavior, stimulus flips, replay state, and eye samples."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import hashlib
import json
from math import hypot
from pathlib import Path
import random
import re
from statistics import linear_regression, median, quantiles


EXPERIMENT = Path(
    "/Volumes/lsr-conway/DATA/monkey_test_box_data/experiments/exp_Y_20261221_003"
)
POOL = "active_foraging_re_presentation_set"
MS = 1_000_000


def read_table(path, delimiter="\t"):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def read_json(path):
    return json.loads(path.read_text())


def triple(row, option):
    return [int(row[f"{feature}_{option - 1}"]) for feature in ("shape", "color", "lum")]


def stats(values):
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "min": round(min(values), 3),
        "median": round(median(values), 3),
        "p95": round(quantiles(values, n=100, method="inclusive")[94], 3)
        if len(values) > 1 else round(values[0], 3),
        "max": round(max(values), 3),
    }


def inspect_block(directory):
    behavior = {int(row["trial_num"]): row for row in read_table(directory / "behavior_log.tsv")}
    events = read_table(directory / "event_log.tsv")
    messages = read_table(directory / "message_log.tsv")
    config = read_json(directory / "config.json")
    counts = Counter(row["event"] for row in events)
    by_trial = defaultdict(dict)
    by_event = defaultdict(list)
    for row in events:
        row["time"] = int(row["task_time_ns"])
        by_event[row["event"]].append(row)
        if row["trial_num"]:
            by_trial[int(row["trial_num"])][row["event"]] = row
    pump_times = sorted(row["time"] for row in by_event["pump_on"])
    cue_times = sorted(row["time"] for row in by_event["option_1_dot"])
    eye = read_table(directory / "eye_tracking.csv", delimiter=",")
    eye_times = [int(row["task_time_ns"]) for row in eye]
    exposures = []
    for event in events:
        match = re.fullmatch(r"option_(\d+)_on", event["event"])
        if match is None:
            continue
        trial, option = int(event["trial_num"]), int(match[1])
        row = behavior[trial]
        onset = event["time"]
        off = by_trial[trial][f"option_{option}_off"]
        offset = off["time"]
        if offset < onset:
            raise ValueError(f"Offset precedes onset in {directory.name} trial {trial} option {option}")
        position = [float(row[f"option_{option - 1}_{axis}"]) for axis in "xy"]
        samples = eye[bisect_left(eye_times, onset):bisect_left(eye_times, offset)]
        valid = [sample for sample in samples if sample["eye_valid"] == sample["screen_ready"] == "1"]
        distances = [hypot(float(sample["x_screen_px"]) - position[0],
                           float(sample["y_screen_px"]) - position[1]) for sample in valid]
        pump_index = bisect_left(pump_times, onset - 100 * MS)
        exposures.append({
            "trial": trial,
            "option": option,
            "triple": triple(row, option),
            "position_px": position,
            "on_ns": onset,
            "off_ns": offset,
            "duration_ms": (offset - onset) / MS,
            "off_requested": bool(off["requested_task_time_ns"]),
            "reference": option == 1 and row.get("is_catch_trial") == "1",
            "outcome": row.get("outcome"),
            "replay_index": int(row["re_presentation_index"]) if row.get("re_presentation_index") else None,
            "eye_samples": len(samples),
            "eye_invalid": len(samples) - len(valid),
            "eye_median_distance_px": median(distances) if distances else None,
            "pump_on_near": pump_index < len(pump_times) and pump_times[pump_index] < onset + 250 * MS,
            "acquisition_first": bisect_right(cue_times, onset) >
            bisect_right(cue_times, exposures[-1]["on_ns"] if exposures else 0),
        })
    sync = {row["sync_transition_num"]: row["time"] for row in by_event["sync_bar_flip"]}
    signals = {row["sync_transition_num"]: row["time"] for name in ("sync_signal_on", "sync_signal_off")
               for row in by_event[name]}
    normal_sync = [row["time"] for row in by_event["sync_bar_flip"]
                   if by_event["sync_start_end"][0]["time"] < row["time"] < by_event["sync_end_begin"][0]["time"]]
    sync_gaps = [(end - start, start, end) for start, end in zip(normal_sync, normal_sync[1:])]
    return {
        "config": config,
        "behavior": behavior,
        "messages": messages,
        "by_trial": by_trial,
        "by_event": by_event,
        "exposures": exposures,
        "event_counts": counts,
        "eye_task_spacing_ms": stats([(b - a) / MS for a, b in zip(eye_times, eye_times[1:])]),
        "sync_unpaired": sorted(sync.keys() ^ signals.keys()),
        "sync_gpio_after_flip_ms": stats([(signals[idx] - sync[idx]) / MS for idx in sync.keys() & signals.keys()]),
        "sync_gaps_ms": stats([gap / MS for gap, _, _ in sync_gaps]),
        "sync_gaps_over_2000_ms": sum(gap > 2000 * MS for gap, _, _ in sync_gaps),
        "longest_sync_gap_task_ns": list(max(sync_gaps)[1:]) if sync_gaps else [],
        "scheduler_transitions": sum(int(row["main_display_transition_count"]) for row in behavior.values()),
        "scheduler_misses": sum(int(row["main_display_transition_misses"]) for row in behavior.values()),
    }


def subset_metrics(exposures):
    durations = [row["duration_ms"] for row in exposures]
    return {
        "duration_ms": stats(durations),
        "shorter_than_240_ms": sum(duration < 240 for duration in durations),
        "longer_than_280_ms": sum(duration > 280 for duration in durations),
        "with_invalid_eye_samples_during_image": sum(row["eye_invalid"] > 0 for row in exposures),
        "with_fewer_than_5_valid_eye_samples": sum(row["eye_samples"] - row["eye_invalid"] < 5 for row in exposures),
        "per_exposure_median_gaze_offset_px": stats([
            row["eye_median_distance_px"] for row in exposures if row["eye_median_distance_px"] is not None
        ]),
        "with_pump_on_from_minus_100_to_plus_250_ms": sum(row["pump_on_near"] for row in exposures),
        "luminance_counts": dict(sorted(Counter(row["triple"][2] for row in exposures).items())),
    }


def reference_metrics(block):
    ref_info = block["config"]["reference_info"]
    fields = ("set_id", "shape_index", "color_index")
    logged = [json.loads(row["message"].split(" ", 1)[1]) for row in block["messages"]
              if row["message"].startswith("reference_option ")]
    observed = [tuple(row[field] for field in fields) for row in logged]
    saved = [tuple(row[field] for field in fields) for row in ref_info["ref_set"]]
    start = ref_info["start_position"]
    planned = [tuple(row[field] for field in fields)
               for row in ref_info["permutation"][start:start + len(observed)]]
    references = [row for row in block["exposures"] if row["reference"]]
    for exposure, metadata in zip(references, logged, strict=True):
        assert exposure["trial"] == metadata["trial_num"]
        assert exposure["triple"] == [metadata["shape_index"], metadata["color_index"], metadata["lum_index"]]
        assert all(abs(a - b) < 1e-6 for a, b in zip(exposure["position_px"], metadata["screen_px"]))
    loaded_attempts = [int(match[1]) for row in block["messages"]
                       if (match := re.match(r"trial_loaded trial_num=(\d+)\b", row["message"]))]
    decision_rng = random.Random(f"reference-decisions:{ref_info['block_seed']}")
    probability = block["config"]["reference"]["ref_prob"]
    picked = [trial for trial in loaded_attempts if decision_rng.random() < probability]
    first_reveals = {row["trial"] for row in block["exposures"] if row["option"] == 1}
    assert [trial for trial in picked if trial in first_reveals] == [row["trial"] for row in references]
    return {
        "planned_entries": len(ref_info["permutation"]),
        "seeded_picks": picked,
        "shown": len(observed),
        "eligible_first_onsets": block["event_counts"]["option_1_on"],
        "match_saved_and_planned_order": observed == saved == planned,
        "frequency_correction": frequency_metrics(block),
        "reference_exposure": subset_metrics(references),
        "ordinary_exposure": subset_metrics([row for row in block["exposures"] if not row["reference"]]),
    }


def frequency_metrics(block):
    config = block["config"]
    info = config["reference_info"]
    correction = info["frequency_correction"]
    source = Path(__file__).resolve().parents[2] / config["freq_space_tsv"][config["subject"]]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == correction["inputs"]["frequency_sha256"]
    with source.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        next(reader)
        original = [float(row[0]) for row in reader]
    total = sum(original)
    original = [weight / total for weight in original]
    n_colors = config["n_colors"]
    assert config["num_afc"] == 2
    forced = Counter(row["shape_index"] * n_colors + row["color_index"] for row in info["permutation"])
    reference = [forced[index] / len(info["permutation"]) for index in range(len(original))]
    probability = config["reference"]["ref_prob"]

    def expected(weights):
        # Exact inclusion for two weighted draws without replacement.
        # The placed reference changes the set only when both draws differ from it.
        odds = [weight / (1 - weight) for weight in weights]
        odds_sum = sum(odds)
        overlap = sum(weight * ref for weight, ref in zip(weights, reference))
        result = []
        for weight, odd, ref in zip(weights, odds, reference):
            inclusion = weight * (1 + odds_sum - odd)
            collision = (overlap - weight * ref) / (1 - weight)
            change = ref * (1 - inclusion) - weight * (1 - ref - collision)
            result.append((inclusion + probability * change) / 2)
        return result

    corrected = expected(correction["corrected_probabilities"])
    distance = sum(abs(a - b) for a, b in zip(corrected, original)) / 2
    assert abs(distance - correction["total_variation_distance"]) < 1e-10
    return {
        "uncorrected_total_variation": sum(abs(a - b) for a, b in zip(expected(original), original)) / 2,
        "corrected_total_variation": distance,
        "pairs_below_forced_floor": sum(p < probability * r / 2 for p, r in zip(original, reference)),
    }


def delay_metrics(block):
    groups = defaultdict(list)
    delay_entered = Counter()
    for trial, events in block["by_trial"].items():
        start = events.get("choice_delay_start")
        if start:
            delay = float(block["behavior"][trial]["choice_delay_s"])
            delay_entered[delay] += 1
            assert delay == float(start["requested_duration"])
            assert start["time"] == events["option_2_off"]["time"]
            if "choice_start" in events:
                groups[delay].append((events["choice_start"]["time"] - start["time"]) / MS)
    return {
        "sampled": dict(sorted(Counter(float(row["choice_delay_s"]) for row in block["behavior"].values()).items())),
        "entered": dict(sorted(delay_entered.items())),
        "offset_to_choice_start_ms": {delay: stats(group) for delay, group in sorted(groups.items())},
    }


def rsvp_metrics(block):
    exposures = block["exposures"]
    pool = block["config"].get(POOL, [])
    replays = [row for row in exposures if row["replay_index"] is not None]
    complete = [row for row in exposures if row["outcome"] == "completed"]
    consumed = [row["replay_index"] for row in replays if row["outcome"] == "completed"]
    consumed_set = set(consumed)
    assert len(consumed) == len(consumed_set)
    assert all(pool[row["replay_index"]] == row["triple"] for row in replays)
    assert all((row["replay_index"] is not None) ==
               (block["behavior"][row["trial"]]["is_re_presentation"] == "1") for row in exposures)
    same_bout = [(a, b) for a, b in zip(exposures, exposures[1:])
                 if a["outcome"] == "completed" and not b["acquisition_first"]]
    return {
        "outcomes": Counter(row["outcome"] for row in exposures),
        "completed": subset_metrics(complete),
        "fresh": subset_metrics([row for row in exposures if row["replay_index"] is None]),
        "replays": subset_metrics(replays),
        "pool_size": len(pool),
        "replay_consumed": len(consumed),
        "replay_retried": len(replays) - len({row["replay_index"] for row in replays}),
        "within_bout_soa_ms": stats([(b["on_ns"] - a["on_ns"]) / MS for a, b in same_bout]),
        "within_bout_gap_ms": stats([(b["on_ns"] - a["off_ns"]) / MS for a, b in same_bout]),
    }, [value for idx, value in enumerate(pool) if idx not in consumed_set]


def audit(experiment):
    metrics = {}
    blocks = {}
    for block_row in read_table(experiment / "blocks.tsv"):
        name = block_row["block_name"]
        if name not in ("csc2_foraging_classic", "rsvp_fixation_classic"):
            continue
        block_num = int(block_row["block_num"])
        block = inspect_block(experiment / block_row["out_dir"])
        blocks[block_num] = block
        metrics[block_num] = {
            key: block[key] for key in (
                "event_counts", "eye_task_spacing_ms", "sync_unpaired", "sync_gpio_after_flip_ms",
                "sync_gaps_ms", "sync_gaps_over_2000_ms", "longest_sync_gap_task_ns",
                "scheduler_transitions", "scheduler_misses",
            )
        }
        metrics[block_num]["image_exposures"] = subset_metrics(block["exposures"])
        metrics[block_num]["long_exposures"] = [
            {"trial": row["trial"], "option": row["option"], "duration_ms": round(row["duration_ms"], 3)}
            for row in block["exposures"] if row["duration_ms"] > 280
        ]
        if name == "csc2_foraging_classic":
            metrics[block_num]["reference"] = reference_metrics(block)
            metrics[block_num]["choice_delay"] = delay_metrics(block)
        else:
            metrics[block_num]["rsvp"], remaining = rsvp_metrics(block)
    source = [row["triple"] for block in blocks.values() if block["config"].get("add_re_present_stimuli")
              for row in block["exposures"]]
    assert source == blocks[9]["config"][POOL]
    assert remaining == read_json(experiment / "state.json")[POOL]
    metrics["pool"] = {
        "source_exposures": len(source),
        "unique_source_triples": len({tuple(item) for item in source}),
        "remaining": len(remaining),
        "source_and_remaining_match": True,
    }
    return metrics, blocks


def write_figure(blocks, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), layout="constrained")
    labels = ["RSVP 1", "Foraging 8", "RSVP 9"]
    numbers = [1, 8, 9]
    colors = ["#176b9a", "#876323", "#036b58"]
    for axis, label in zip(axes, ("A   Image durations", "B   Choice timing", "C   Sync pulse spacing")):
        axis.set_title(label, loc="left", fontweight="bold")
        axis.spines[["right", "top"]].set_visible(False)
    for number, label, color in zip(numbers, labels, colors):
        block = blocks[number]
        durations = sorted(row["duration_ms"] for row in block["exposures"])
        axes[0].step(durations, [i / len(durations) for i in range(1, len(durations) + 1)],
                     where="post", label=label, color=color)
        events = block["by_event"]
        lo, hi = events["sync_start_end"][0]["time"], events["sync_end_begin"][0]["time"]
        times = [row["time"] for row in events["sync_bar_flip"] if lo < row["time"] < hi]
        intervals = [(b - a) / (1000 * MS) for a, b in zip(times, times[1:])]
        axes[2].scatter([(x - times[0]) / (60_000 * MS) for x in times[1:]], intervals,
                        s=7, alpha=0.75, color=color, label=label)
    axes[0].axvline(250, color="0.5", linestyle="--", linewidth=1)
    axes[0].set(xlabel="Onset to offset (ms)", ylabel="Cumulative fraction of all exposures", xlim=(0, 445))
    axes[0].legend(frameon=False, loc="upper left")
    block = blocks[8]
    for trial, events in block["by_trial"].items():
        if "choice_start" in events:
            delay = float(block["behavior"][trial]["choice_delay_s"]) * 1000
            elapsed = (events["choice_start"]["time"] - events["choice_delay_start"]["time"]) / MS
            axes[1].scatter(delay + trial % 13 - 6, elapsed, color=colors[1], s=13, alpha=0.62)
    axes[1].plot([130, 470], [130, 470], "--", color="0.5", linewidth=1)
    axes[1].set(xlabel="Nominal delay (ms)", ylabel="Second offset to go (ms)", xticks=[150, 300, 450])
    axes[2].axhspan(0.5, 1, color="0.5", alpha=0.16)
    axes[2].set(xlabel="Minutes from first regular sync edge", ylabel="Inter-edge interval (s)", yscale="log")
    figure.savefig(output, dpi=165, facecolor="white")
    plt.close(figure)


def verify_rendering(experiment, blocks):
    from reconstruction.rendering import SceneRenderer
    from reconstruction.timeline import load_block

    directories = {int(row["block_num"]): experiment / row["out_dir"]
                   for row in read_table(experiment / "blocks.tsv")}
    renderers = []
    for number in (8, 9):
        timeline = load_block(directories[number])
        renderers.append(SceneRenderer(timeline.config, scene_size=timeline.scene_size,
                                       block_dir=timeline.block_dir))
    identities = {tuple(item) for item in blocks[9]["config"][POOL]}
    for shape, color, lum in identities:
        item = {"shape_index": shape, "color_index": color, "lum_index": lum}
        rgb = []
        for renderer in renderers:
            sid, cid = renderer._identity(item)
            size = tuple(renderer.config["image_size"])
            rgb.append(renderer._stimulus(sid, cid, size, 0).tobytes())
        assert rgb[0] == rgb[1], item
    return len(identities)


def optical_sync(experiment, camera_blocks, blocks):
    task_paths = {int(row["block_num"]): experiment / row["out_dir"]
                  for row in read_table(experiment / "blocks.tsv")}
    results = {}
    for number in (1, 8, 9):
        task_path = task_paths[number]
        camera_path = camera_blocks / str(number)
        assert read_json(task_path / "block.json")["block_id"] == read_json(camera_path / "identity.json")["block_id"]
        with next(camera_path.glob("sync_transitions_*.jsonl")).open() as stream:
            transitions = [row for line in stream if (row := json.loads(line))["type"] == "sync_transition"]
        transitions = [row for row in transitions if row["camera_time_ns"] is not None]
        eye = read_table(task_path / "eye_tracking.csv", delimiter=",")
        sensor_time = [int(row["camera_time_ns"]) / 1e9 for row in eye]
        task_receipt = [int(row["task_time_ns"]) / 1e9 for row in eye]
        rough = linear_regression(sensor_time, task_receipt)
        used = []
        edge_midpoint = []
        host_flips = []
        for event in blocks[number]["by_event"]["sync_bar_flip"]:
            host = event["time"] / 1e9
            # The two camera ROIs produce the inverse of the task phase.
            # The UART-based fit includes transport delay, so center the coarse
            # search 80 ms after the host flip and allow a 60 ms matching margin.
            distance, index = min(
                (abs(rough.intercept + rough.slope * (row["camera_time_ns"] / 1e9) - host - 0.080), idx)
                for idx, row in enumerate(transitions)
                if (row["direction"] == "falling") == (event["sync_phase"] == "1")
            )
            assert distance < 0.060 and (not used or index > used[-1])
            used.append(index)
            row = transitions[index]
            edge_midpoint.append((row["camera_time_ns"] + row["previous_camera_time_ns"]) / 2e9)
            host_flips.append(host)
        fit = linear_regression(edge_midpoint, host_flips)
        residual_ms = [(fit.intercept + fit.slope * sensor - host) * 1000
                       for sensor, host in zip(edge_midpoint, host_flips)]
        gaps = [(b["camera_time_ns"] - a["camera_time_ns"]) / MS
                for a, b in zip(transitions, transitions[1:])]
        aligned = [fit.intercept + fit.slope * sensor for sensor in sensor_time]
        block = blocks[number]
        gaze_counts = defaultdict(Counter)
        for exposure in block["exposures"]:
            trial, option = exposure["trial"], exposure["option"]
            eligible = ("choice_start" in block["by_trial"][trial] if number == 8
                        else exposure["outcome"] == "completed")
            if not eligible:
                continue
            counts = gaze_counts[option]
            counts["eligible_exposures"] += 1
            left = bisect_left(aligned, exposure["on_ns"] / 1e9 + 0.040)
            right = bisect_left(aligned, exposure["off_ns"] / 1e9 - 0.040)
            x, y = exposure["position_px"]
            radius = float(block["behavior"][trial]["fixation_window_radius"])
            if any(hypot(float(row["x_screen_px"]) - x, float(row["y_screen_px"]) - y) > radius
                   for row in eye[left:right] if row["eye_valid"] == row["screen_ready"] == "1"):
                counts["at_least_one_sample_outside_fixation_window"] += 1
        results[number] = {
            "matched_edges": len(used),
            "unmatched_optical_edges": sorted(set(range(len(transitions))) - set(used)),
            "largest_optical_gap_ms": round(max(gaps), 3),
            "clock_fit_residual_ms": stats(residual_ms),
            "clock_fit_residual_p05_ms": round(quantiles(residual_ms, n=100, method="inclusive")[4], 3),
            "gaze_screening_excluding_40ms_at_both_edges": dict(gaze_counts),
            "receipt_relative_to_optical_aligned_camera_ms": stats([
                (receipt - fit.intercept - fit.slope * sensor) * 1000
                for sensor, receipt in zip(sensor_time, task_receipt)
            ]),
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, nargs="?", default=EXPERIMENT)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--verify-rendering", action="store_true")
    parser.add_argument("--optical-blocks", type=Path, help="Matching PiTracker experiment's blocks directory")
    args = parser.parse_args()
    metrics, blocks = audit(args.experiment)
    if args.figure:
        write_figure(blocks, args.figure)
    if args.verify_rendering:
        metrics["pool"]["pixel_identical_source_triples"] = verify_rendering(args.experiment, blocks)
    if args.optical_blocks:
        metrics["optical_sync"] = optical_sync(args.experiment, args.optical_blocks, blocks)
    print(json.dumps(metrics, indent=2))
