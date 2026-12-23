"""Reproduce the CSC2 design checks from the repository root, without a rig.

Run with python -m analysis.csc2_ephys_20261218.validate
The existing headless fixtures use 60 Hz and replace stimuli and hardware.
"""

import math
from itertools import product
from pathlib import Path
import random

import numpy as np

from bin.afc_geometry import prepare_afc_placement
from bin.afc_stimuli import load_afc_stimulus_space
from bin.config import choice_delay_values, isi_values, load_config, validate_config
from bin.dot_fixation import DotFixationGate, FIXATION_RADIUS_EPSILON_PX
from bin.eye_tracking import EyeTrackerState
from bin.eye_tracking_config import EyeTrackingSettings
from bin.foraging_references import STATE_KEY, plan_references
from bin.foraging_replay import replay_probability
from bin.frame_timing import plan_frame_duration
from task.active_foraging_timing import reward_interval_duration
from tests.test_active_foraging_fixation import ActiveForagingFixationTests
from tests.test_rsvp import RSVPTaskTests


def fields(config, *keys):
    return {key: config[key] for key in keys}


def active_trial(af, **gaze):
    """Use a sustained touch and control fixation relative to each dot."""
    return ActiveForagingFixationTests().present(
        **gaze,
        memory=af["is_memory"],
        num_options=af["num_afc"],
        gated=af["wait_for_saccade_on_dot"],
        timeout=af["saccade_wait_timeout_s"],
        hold_cue=af["self_initiation"],
        require_hold=af["hold_before_choice"],
        dot_interval=af["dot_interval"],
        **fields(
            af,
            "sequential",
            "isi",
            "duration",
            "choice_time",
            "choice_delay",
            "hold_cue_to_init_time_s",
            "require_saccade_to_all_options",
        ),
    )


def active_timeline(af, acceptance_s):
    result, events, *_ = active_trial(af, accepted_after=acceptance_s)
    if result[0]:
        raise RuntimeError("Simulated trial aborted")
    times = {e["event"]: e["timestamp_perf_ns"] for e in events}
    names = (
        "option_1_dot",
        "option_1_on",
        "option_1_off",
        "option_2_dot",
        "option_2_on",
        "option_2_off",
        "choice_start",
    )
    ms = [(times[name] - times[names[0]]) / 1e6 for name in names]
    print(f"AF with {af['dot_interval'] * 1000:g} ms dot interval, {af['isi'] * 1000:g} ms gap, "
          f"{af['choice_delay'] * 1000:g} ms delay, "
          f"acceptance {acceptance_s * 1000:g} ms after each dot")
    print("  " + ", ".join(f"{k} {v:.2f}" for k, v in zip(names, ms)))
    print(f"  SOA {ms[4]-ms[1]:.2f} ms, second onset to go {ms[6]-ms[4]:.2f} ms")
    return np.array(ms)


def rsvp_timeline(rsvp, blink=None):
    settings = fields(
        rsvp,
        "duration",
        "iti",
        "fixation_criteria_s",
        "fixation_window_radius",
        "fixation_blink_tolerance_s",
        "automatic_recalibration",
        "broken_fixation_timeout",
        "fixation_reward_interval",
        "fixation_reward_jitter",
        "pump_pulse_time_seconds",
        "pump_delay_time",
        "timeout_duration_seconds",
    )
    rows, events, starts, *_ = RSVPTaskTests().exercise(
        config_updates=dict(settings, n=5),
        gaze_delay_s=0.020,
        gaze_blinks=(blink,) if blink else (),
    )

    def ms(event):
        return np.array([int(e["task_time_ns"]) for e in events if e["event"] == event]) / 1e6

    on, off = ms("option_1_on"), ms("option_1_off")
    done = sum(int(row["completed"]) for row in rows)
    misses = sum(int(row["main_display_transition_misses"]) for row in rows)
    # All test blinks end before the next scheduled onset and are tolerated
    # for the bout. Only those overlapping the first exposure invalidate it.
    overlaps = bool(blink and blink[0] < settings["duration"])
    expected = ([("0", "blink")] if overlaps else []) + [("1", "completed")] * 5
    np.testing.assert_equal([(row["completed"], row["outcome"]) for row in rows], expected)
    np.testing.assert_equal((len(starts), len(on), misses), (1, len(rows), 0))
    np.testing.assert_allclose(off - on, settings["duration"] * 1000, atol=0.001)
    np.testing.assert_allclose(on[1:] - off[:-1], settings["iti"] * 1000, atol=0.001)
    label = f"blink {blink[0]*1000:g}–{blink[1]*1000:g} ms" if blink else "no blink"
    print(f"RSVP {label}, {done}/{len(rows)} attempts complete, {misses} misses")
    if not blink:
        print(f"  durations {(off-on).round(2)} ms, SOAs {np.diff(on).round(2)} ms")
        print(
            f"  uninterrupted stream including final gap {rsvp['n'] * (rsvp['duration'] + rsvp['iti']):.1f} s"
        )


def gaze_checks(af, size=(1600, 2560), draws=100_000):
    placement = prepare_afc_placement(
        **fields(
            af,
            "num_afc",
            "fixed_positions",
            "stim_range_radius",
            "placement_distribution",
            "display_margin",
        ),
        center_point=None,
        stim_size=af["image_size"],
        effective_win_size=size,
        initiation_cue_position_px=af["initiation_cue_center_position"],
        choice_hitbox_scale=1.25 if af["touchscreen"] else 1.0,
    )
    radius = af["fixation_window_radius"]
    minimum = placement.gaze_spacing_px(radius)
    rng = random.Random(20261218)
    pairs = np.array([placement.sample(rng=rng, min_center_distance_px=minimum) for _ in range(draws)])
    distances = np.linalg.norm(pairs[:, 0] - pairs[:, 1], axis=1)
    left, bottom, right, top = placement.center_bounds
    if (not np.all((pairs >= (left, bottom)) & (pairs <= (right, top)))
            or np.any(np.linalg.norm(pairs - placement.exclusion_center, axis=2) < placement.exclusion_radius)
            or np.any(distances <= minimum + 2 * FIXATION_RADIUS_EPSILON_PX)):
        raise AssertionError("An AF placement violated the margins, cue exclusion or spacing")
    print(f"AF placement, {draws} pairs at {size} participant pixels")
    print(f"  threshold {minimum:g} px, minimum {distances.min():.3f} px, median {np.median(distances):.2f} px")
    print(f"  first 1 px above threshold {np.sum(distances <= minimum + 1)} pairs")
    print(f"  overlapping gaze disks {np.mean(distances <= 2*radius):.3%}")
    print(f"  first center inside second disk {np.mean(distances <= radius):.3%}")

    # A silent gap after a single valid sample differs from an explicit loss.
    settings = EyeTrackingSettings(automatic_recalibration=af["automatic_recalibration"])
    gate = DotFixationGate(
        settings, fixation_window_radius=radius, fixation_criteria_s=af["fixation_criteria_s"],
        sustained=af["sequential"],
    )
    gate.start([(0, 0)], screen_size=size, onset_perf_s=0)
    gate.observe(
        EyeTrackerState(
            timestamp_perf_s=0.02,
            camera_time_ns=20_000_000,
            frame_sequence=1,
            valid=True,
            x_smooth_px=0,
            y_smooth_px=0,
        )
    )
    accepted = gate.status(now_s=0.021 + af["fixation_criteria_s"]) == 1
    np.testing.assert_equal(accepted, False)
    print(f"  single sample passes dwell after silence with default UART settings = {accepted}")


def sampling_checks(af, rsvp):
    keys = ("colors_tsv", "shapes_tsv", "n_colors", "n_shapes", "n_lum_levels")
    render = (*keys, "image_size", "stroke_width", "stroke_color", "stroke_linejoin", "stroke_linecap")
    if fields(af, *render) != fields(rsvp, *render):
        raise ValueError("Stimulus definitions or rendering parameters differ")
    space = load_afc_stimulus_space(**fields(af, *keys))
    if not all(path.is_file() for path in space.shapes.values()):
        raise FileNotFoundError("Missing shape file")
    print(f"Common stimulus library with {len(space.stimuli)} image IDs")
    # Ideal first managed AF → RSVP pair, with no interruptions or prior pool.
    # Repeated triples contribute one entry for each actual option onset.
    if not af["add_re_present_stimuli"]:
        raise ValueError("AF exposure collection is disabled")
    slots = af["n"] * af["num_afc"]
    n, p = rsvp["n"], replay_probability(rsvp)
    np.testing.assert_equal(p, 0.5)
    mass = [math.comb(n, k) * p**k * (1 - p)**(n-k) for k in range(n + 1)]
    expected_replays = sum(min(slots, k) * prob for k, prob in enumerate(mass))
    print(f"  assuming {slots} AF exposures, {n} uninterrupted RSVP trials and p={p:g}")
    print(f"  expected completed replays {expected_replays:.2f}, probability of all {slots} {sum(mass[slots:]):.2%}")

    # Average over a full reference permutation, without selection by behavior.
    state = {}
    info = plan_references(dict(af, subject="Yuri", seed=20261218), state, Path.cwd())
    correction = state[STATE_KEY]["frequency_correction"]
    w = np.array(correction["corrected_probabilities"])
    expected = np.array(correction["expected_probabilities"])
    print(f"  AF base-pair probability range {expected.min():.6f} to {expected.max():.6f}")
    print(f"  total variation from uniform {np.abs(expected-1/len(w)).sum()/2:.4f}")

    # Ordinary ordered draws without replacement. If reference i replaces
    # option one and option two was i, the displaced option moves to slot two.
    ordinary = np.outer(w / (1 - w), w)
    np.fill_diagonal(ordinary, 0)
    indices = [row["shape_index"] * af["n_colors"] + row["color_index"] for row in info["permutation"]]
    ref = np.bincount(indices, minlength=len(w)) / len(indices)
    forced = ref[:, None] * (ordinary.sum(axis=0) + ordinary.T)
    np.fill_diagonal(forced, 0)
    p = af["reference"]["ref_prob"]
    joint = (1 - p) * ordinary + p * forced
    np.testing.assert_allclose((joint.sum(axis=0) + joint.sum(axis=1)) / 2, expected, atol=1e-12)
    rewards = np.loadtxt(af["reward_space_tsv"]["Yuri"], skiprows=1, dtype=int)
    levels = np.eye(4)[rewards]
    counts = af["n"] * (levels.T @ joint @ levels)
    print(f"  expected counts per {af['n']} attempts with both images, rows S1 and columns S2, levels 0–3")
    print(counts.round(2))
    print(
        f"  equal-level trials {counts.trace():.2f}, pairs absent from S2 {(joint.sum(axis=0)==0).sum()}"
    )


def main():
    af = validate_config(load_config("config_files/csc2/af_ephys_20261218.json"), allow_isi_list=True)
    rsvp = validate_config(load_config("config_files/csc2/ephys_rsvp_fixation.json"))
    print("60 Hz simulations, relative times in milliseconds")
    delays = choice_delay_values(af["choice_delay"])
    gaps = tuple(dict.fromkeys(isi_values(af["isi"])))
    dot_interval = af.get("dot_interval", "isi")
    if dot_interval == "isi":
        interval_pairs = [(gap, gap) for gap in gaps]
    else:
        dot_slots = dict.fromkeys(isi_values(dot_interval, field="dot_interval"))
        interval_pairs = list(product(gaps, dot_slots))
    image_frames = plan_frame_duration(af["duration"], 60, minimum_frames=1).frame_count
    for isi, dot_wait in interval_pairs:
        isi_frames = plan_frame_duration(isi, 60).frame_count
        dot_minimum = plan_frame_duration(dot_wait, 60, minimum_frames=1).frame_count
        for delay in dict.fromkeys(delays):
            delay_frames = plan_frame_duration(delay, 60).frame_count
            trial = dict(af, isi=isi, dot_interval=dot_wait, choice_delay=delay)
            for acceptance in (af["fixation_criteria_s"], 0.320):
                dot_frames = max(dot_minimum, math.ceil(acceptance * 60 - 1e-9))
                second_dot = dot_frames + image_frames + isi_frames
                second_off = second_dot + dot_frames + image_frames
                frames = (0, dot_frames, dot_frames + image_frames, second_dot,
                          second_dot + dot_frames, second_off, second_off + delay_frames)
                timeline = active_timeline(trial, acceptance)
                np.testing.assert_allclose(timeline, np.array(frames) * 1000 / 60, atol=0.001)
    earliest_isi, earliest_dot = min(interval_pairs, key=lambda pair: pair[1])
    _, events, meta, *_ = active_trial(
        dict(af, isi=earliest_isi, dot_interval=earliest_dot, choice_delay=delays[0]),
        schedule=[(af["fixation_criteria_s"], 1), (max(earliest_dot, af["fixation_criteria_s"]) + 0.1, None)],
    )
    names = [e["event"] for e in events]
    if not meta.get("fixation_broken") or "option_1_on" not in names or "choice_start" in names:
        raise AssertionError("AF must interrupt the attempt on loss of gaze during S1")
    print("AF fixation loss during S1 cancels choice")
    interval = reward_interval_duration(
        **fields(
            af,
            "pump_delay_time",
            "pump_pulse_time_seconds",
            "inter_pump_interval",
            "reward_to_pulse_map",
        )
    )
    print(f"Non-timeout interval {interval:.3f} s, plus ITI {af['iti']:.3f} s")
    np.testing.assert_equal((af["duration"], rsvp["duration"], rsvp["iti"]), (0.25, 0.25, 0.25))
    for blink in (None, (0, 0.125), (0, 0.250), (0.230, 0.300), (0.300, 0.375)):
        rsvp_timeline(rsvp, blink)
    gaze_checks(af)
    sampling_checks(af, rsvp)


if __name__ == "__main__":
    main()
