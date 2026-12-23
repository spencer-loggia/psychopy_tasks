"""Fixation-contingent serial presentation of sampled and replayed stimuli."""

import argparse
from collections import deque
import json
import math
import random
import sys
import time
from pathlib import Path

_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from psychopy import event, visual

from bin import utils
from bin.afc_stimuli import (
    decode_sampled_trial, load_afc_stimulus_space, luminance_probabilities, validate_luminance_levels,
)
from bin.affinity import build_main_and_worker_affinity_plan, set_process_cpu_affinity
from bin.config import load_config, validate_config
from bin.daqc2_outputs import DAQC2DigitalOutputs, TriggeredDOUTPulseController
from bin.dot_fixation import DotFixationGate, FIXATION_ACCEPT_FRACTION, FIXATION_RADIUS_EPSILON_PX
from bin.eye_tracking_config import load_eye_tracking_settings
from bin.fixation_reward import SustainedFixationReward
from bin.foraging_replay import RSVPSampler, STATE_KEY as REPLAY_KEY
from bin.frame_timing import (
    DEFAULT_FLIP_SUBMISSION_LEAD_FRACTION, flip_with_timestamps, service_background_presenter,
    validate_requested_durations, wait_until,
)
from bin.logger import SessionLogBundle
from bin.live_settings import reward_settings
from bin.network_events import load_network_event_settings
from bin.screen import (
    ExperimenterPreview, describe_screen, load_screen_config, oriented_size, resolve_scene_size,
    rotate_centered_point, serialize_preview_image, set_window_mouse_visible,
    software_stimulus_rotation,
)
from bin.task_lifecycle import USER_EXIT_CODE
from bin.touch_input import AFC_INPUT_POLL_INTERVAL_S, MousePressTracker
from task.rsvp_timing import BEHAVIOR_FIELDS, RSVPSequence
from bin.automatic_recalibration import poll_manual_recalibration, set_recalibration_targets


_LOG_CHECKPOINT_INTERVAL_S = 5.0
_TRIAL_PREPARATION_TIMEOUT_S = 30.0


class _ExitRequested(Exception):
    pass


def run_task(cfg, *, screen_config, config_path=None):
    validate_config(cfg, required=[
        "config_name", "subject", "colors_tsv", "shapes_tsv", "n",
        "n_colors", "n_shapes", "n_lum_levels", "duration", "iti", "image_size",
    ])
    if cfg.get("fixed_positions", True) is not True:
        raise ValueError("RSVP currently requires fixed_positions=true")
    sampler = RSVPSampler(cfg)
    warned_exhausted = False
    eye_settings = load_eye_tracking_settings(cfg)
    n = cfg["n"]
    duration, iti = float(cfg["duration"]), float(cfg["iti"])
    pulse_s = float(cfg.get("pump_pulse_time_seconds", 0.08))
    delay_s = float(cfg.get("pump_delay_time", 0))
    touch_timeout = float(cfg.get("timeout_duration_seconds", 4))
    validate_requested_durations(
        dict(duration=duration, iti=iti, pump_pulse_time_seconds=pulse_s,
             pump_delay_time=delay_s, timeout_duration_seconds=touch_timeout),
        positive={"duration", "iti"}, context="RSVP",
    )
    center = tuple(map(float, cfg.get("center_point", (0, 0))))
    if len(center) != 2 or not all(math.isfinite(v) for v in center):
        raise ValueError("center_point must contain two finite pixel coordinates")
    image_size = tuple(cfg["image_size"])
    if len(image_size) != 2 or any(type(v) is not int or v <= 0 for v in image_size):
        raise ValueError("image_size must contain two positive integers")
    gate = DotFixationGate(
        eye_settings, fixation_criteria_s=cfg.get("fixation_criteria_s", 0.2),
        fixation_window_radius=cfg.get("fixation_window_radius", 100), sustained=True,
        blink_tolerance_s=cfg.get("fixation_blink_tolerance_s", 0.3),
        allow_blink_prefix=True,
    ) if eye_settings is not None else None
    policy = SustainedFixationReward(
        gate, fixation_reward_interval=cfg.get("fixation_reward_interval"),
        fixation_reward_jitter=cfg.get("fixation_reward_jitter"),
        broken_fixation_timeout=cfg.get("broken_fixation_timeout") if gate is not None else None,
        rng=random.Random(cfg.get("seed")),
    )
    if policy.interval is not None and delay_s + pulse_s >= policy.interval - policy.jitter:
        raise ValueError("Pump delay plus pulse must be shorter than the minimum fixation reward interval")
    space = load_afc_stimulus_space(
        colors_tsv=cfg["colors_tsv"], shapes_tsv=cfg["shapes_tsv"],
        n_colors=cfg["n_colors"], n_shapes=cfg["n_shapes"], n_lum_levels=cfg["n_lum_levels"],
    )
    if space.native_svg_mode:
        raise ValueError("RSVP requires n_colors > 0")
    levels = cfg.get("use_luminance_levels")
    if levels is not None:
        levels = validate_luminance_levels(levels, space.n_lum_levels, field="use_luminance_levels")
    luminance_level_dist = cfg.get("luminance_level_dist")
    luminance_probabilities(luminance_level_dist, space.n_lum_levels, levels=levels)
    base_pairs = [(shape, color) for shape in range(len(space.shapes)) for color in range(space.n_colors)]
    worker_cfg = dict(
        base_pairs=base_pairs, shape_ids=list(space.shapes), color_id_matrix=space.color_id_matrix.tolist(),
        flat_probs=[1 / len(base_pairs)] * len(base_pairs), total_nonzero=len(base_pairs),
        num_afc=1, n_lum_levels=space.n_lum_levels, n_trials=0, image_size=image_size,
        use_luminance_levels=levels, luminance_level_dist=luminance_level_dist,
        bg=space.bg, shapes={str(k): str(v) for k, v in space.shapes.items()},
        colors=space.colors, seed=cfg.get("seed"),
        **{key: cfg.get(key) for key in ("stroke_width", "stroke_color", "stroke_linejoin", "stroke_linecap")},
    )
    utils.set_debug(cfg.get("debug", False))
    logs = win = preview = buffer = pump = live_settings = None
    sequence = None
    current_item = None
    interrupted = None
    timeout_active = False
    timeout_onset = None
    touch_down = False
    preview_cue = False
    reward_busy_until_s = -math.inf
    status = "done"
    affinity = build_main_and_worker_affinity_plan(main_core=0)
    try:
        if affinity.get("worker_cpu_affinity"):
            set_process_cpu_affinity(affinity["worker_cpu_affinity"])
        live_settings = reward_settings(
            pulse_s, reward_interval=policy.interval,
            interval_name="fixation_reward_interval", interval_label="Fix interval",
            interval_margin_s=delay_s + policy.jitter,
            fixation_window_radius=gate.fixation_window_radius if gate is not None else None,
        )
        logs = SessionLogBundle(
            output_root=cfg.get("output_dir", "./logs"), task_name="rsvp", config_name=cfg["config_name"],
            behavior_fieldnames=BEHAVIOR_FIELDS, auto_flush=False, eye_tracking_config=eye_settings,
            on_eye_state=gate.observe if gate is not None else None,
            eye_recalibration=gate.recalibration if gate is not None else None,
            network_events_config=load_network_event_settings(cfg, config_path=config_path),
            live_settings=live_settings,
        )
        logger, messages = logs.event_logger, logs.message_logger
        messages.log("INFO", f"session_start task=rsvp config_name={cfg['config_name']} "
                     f"subject={str(cfg['subject']).strip()} session_dir={logs.session_dir}")
        if sampler.probability and not sampler.pool:
            messages.log("WARN", f"{REPLAY_KEY} missing or empty, using fresh RSVP draws")
        win, main, experimenter = utils.setup_task_window(
            screen_config, bg_rgb_255=space.bg, fullscreen=cfg.get("fullscreen", True),
            size=cfg.get("win_size"), allow_same_screen=True,
        )
        fps, frame_s = utils.resolve_frame_rate(
            win, cfg.get("refresh_rate", cfg.get("refrech_rate")), msg_logger=messages, context="rsvp",
        )
        rotation = software_stimulus_rotation(main.rotation)
        native_size = resolve_scene_size(
            main, fullscreen=cfg.get("fullscreen", True), requested_size=cfg.get("win_size"),
            realized_size=tuple(win.size),
        )
        scene_size = oriented_size(native_size, rotation)
        messages.log("INFO", f"resolved_screens main={describe_screen(main)} "
                     f"experimenter={describe_screen(experimenter)}")
        messages.log("INFO", f"resolved_main_scene_size native_size={native_size[0]}x{native_size[1]} "
                     f"subject_size={scene_size[0]}x{scene_size[1]} output_rotation={main.rotation} "
                     f"stimulus_rotation_deg={rotation}")
        if any(abs(center[i]) + image_size[i] / 2 > scene_size[i] / 2 for i in range(2)):
            raise ValueError("The RSVP stimulus at center_point must fit on the participant display")
        logs.set_eye_tracking_screen(native_size, rotation)
        if cfg.get("touchscreen", False):
            set_window_mouse_visible(win, False)
        if experimenter is not None:
            preview = ExperimenterPreview(
                experimenter, eye_tracking_shared=logs.eye_tracking_preview,
                task_label=cfg["config_name"], subject=cfg["subject"], total_trials=n,
                live_settings=live_settings,
                # RSVP can outpace the preview; keep only the newest scene.
                preserve_scene_transitions=False,
            )
            utils.verify_task_window_vblank(win)
        background = utils.make_bg_rect(win, space.bg)
        cross = utils.make_fixation_cross(win, size=cfg.get("fixation_size", 20), ori=rotation)
        if cross is not None:
            cross.pos = rotate_centered_point(center, rotation)
        dot = visual.Circle(
            win, radius=cfg.get("dot_size", 40) / 2, units="pix",
            pos=rotate_centered_point(center, rotation),
            fillColor=cfg.get("init_dot_color", cfg.get("dot_color", (50, 50, 50))),
            lineColor=cfg.get("init_dot_color", cfg.get("dot_color", (50, 50, 50))),
            colorSpace="rgb255", autoLog=False,
        ) if gate is not None else None
        mouse = MousePressTracker(event.Mouse(win=win, visible=not cfg.get("touchscreen", False)))
        mouse.reset()
        daq = cfg.get("daq", {})
        outputs = DAQC2DigitalOutputs(
            address=daq.get("address", cfg.get("daq_address", 0)),
            module_name=daq.get("module_name", cfg.get("daq_module_name", "piplates.DAQC2plate")),
            enabled=cfg.get("raspi", False),
        )
        pump = TriggeredDOUTPulseController(outputs, bit=cfg.get("pump_pin", 0))
        pump.start()
        buffer = utils.TrialBufferManager(
            trial_generator_func=sampler, config=worker_cfg,
            buffer_size=max(1, int(cfg.get("buffer_len_trials", 5))), start_idx=1,
        )
        def controls():
            nonlocal reward_busy_until_s
            for edge in pump.drain_edges():
                logger.log_signal(
                    trial_num=edge.trial_num, event="pump_on" if edge.active else "pump_off",
                    timestamp_perf_ns=edge.actual_perf_ns,
                    requested_timestamp_perf_ns=edge.requested_perf_ns,
                    requested_duration=edge.pulse_duration_s,
                )
            if pump.failure is not None:
                raise RuntimeError("RSVP reward output failed") from pump.failure
            # Let the shared editor consume Escape before the task exit key.
            if preview is not None and preview.poll():
                raise _ExitRequested
            poll_manual_recalibration(win, logs.eye_tracking, event=event,
                                      preview=preview, message_logger=messages)
            keys = event.getKeys(["escape", "r"])
            if "escape" in keys:
                raise _ExitRequested
            manual = "r" in keys
            if preview is not None:
                manual = preview.consume_manual_reward_request() or manual
            now = time.perf_counter()
            if manual and now >= reward_busy_until_s:
                trial_num = sequence.current_trial if sequence is not None else None
                pump.request(duration_s=pulse_s, delay_s=0, trial_num=trial_num)
                reward_busy_until_s = now + pulse_s
                messages.log("INFO", f"manual_reward trial_num={trial_num} pump_pulse_time={pulse_s}",
                             timestamp_perf_s=now)
            return False

        def draw(item=None, *, cue=False):
            win.callOnFlip(set_recalibration_targets, win, [center] if cue or item is not None else [])
            background.draw()
            if cross is not None:
                cross.draw()
            if cue:
                dot.draw()
            elif item is not None:
                item["stimulus"].draw()

        def show_preview(item=None, *, cue=False):
            nonlocal preview_cue
            preview_cue = cue
            if preview is None:
                return
            if sequence is not None:
                preview.set_trial_progress(
                    sequence.trial_num, n, completed_trials=sequence.completed_trials,
                )
            preview.show_static_scene(
                bg_rgb_255=space.bg, main_size=scene_size, main_rotation_deg=0,
                images=[] if item is None else [item["preview"]],
                dots=[dict(pos=center, radius=cfg.get("dot_size", 40) / 2,
                           color=cfg.get("init_dot_color", cfg.get("dot_color", (50, 50, 50))))] if cue else [],
                circles=[dict(pos=center, radius=gate.fixation_window_radius,
                              color=(210, 210, 210), line_width=2.0)] if gate is not None else [],
                fixation_size=cfg.get("fixation_size", 20) if item is None and not cue else 0,
                fixation_position=center,
            )

        def apply_reward_settings(values, timestamp_ns):
            now_s = timestamp_ns / 1e9
            if gate is not None and values["fixation_window_radius"] != gate.fixation_window_radius:
                if gate.try_set_window_radius(values["fixation_window_radius"], now_s=now_s) is None:
                    return False
            if "fixation_reward_interval" in values:
                policy.set_reward_interval(values["fixation_reward_interval"], now_s=now_s)
            return True

        def interrupt(reason, now_s, timestamp_ns=None):
            nonlocal interrupted
            interrupted = reason
            pump.cancel()
            policy.inhibit(now_s=now_s, duration_s=touch_timeout if reason == "touch" else policy.timeout)
            if current_item is not None:
                current_item["outcome"] = reason
                current_item["interruption_perf_ns"] = timestamp_ns if timestamp_ns is not None else round(now_s * 1e9)
            logger.log_interaction(
                trial_num=sequence.current_trial,
                event="screen_touch" if reason == "touch" else "fixation_broken",
                timestamp_perf_ns=timestamp_ns if timestamp_ns is not None else round(now_s * 1e9),
            )
            if timeout_active:
                messages.log("INFO", f"timeout_extended trial_num={sequence.current_trial} reason={reason} "
                    f"reacquire_after_task_time_ns={logger.task_time_ns(timestamp_perf_s=policy.blocked_until_s)}")

        def poll():
            nonlocal touch_down, interrupted, pulse_s, reward_busy_until_s
            try:
                controls()
            except _ExitRequested:
                interrupted = "experimenter_exit"
                policy.inhibit(now_s=time.perf_counter(), duration_s=0)
                pump.cancel()
                if current_item is not None:
                    current_item["outcome"] = interrupted
                return True
            sample = mouse.poll()
            touch_down = sample.down
            now = time.perf_counter()
            if sample.press_started or (sample.down and not timeout_active and interrupted is None):
                interrupt("touch", now, sample.timestamp_perf_ns)
            if interrupted is not None and not timeout_active:
                return True
            # Keep settings fixed from trial preparation through stimulus off.
            # Idle/cue/timeout polls also apply edits, so a too-small window
            # can be corrected without first acquiring fixation. Never wait
            # for the preview or acquisition worker, or alter a running pulse.
            if current_item is None and now >= reward_busy_until_s:
                old_radius = gate.fixation_window_radius if gate is not None else None
                values = live_settings.apply_pending(messages, on_apply=apply_reward_settings)
                pulse_s = values["pump_pulse_time"]
                if gate is not None and gate.fixation_window_radius != old_radius:
                    show_preview(cue=preview_cue)
                now = time.perf_counter()
            if timeout_active:
                return False
            was_blinking = policy.blinking
            state = policy.poll(now_s=now)
            if policy.blinking and not was_blinking:
                pump.cancel()
            if state == "broken":
                interrupt("fixation_broken", now, round(policy.broken_at_s * 1e9))
                return True
            if state == "acquired" and gate is not None:
                logger.log_interaction(trial_num=None,
                                       event="fixation_accepted", timestamp_perf_s=now)
            # A busy acquisition lock is not fresh evidence for a reward.
            if (state in ("active", "acquired") and now >= reward_busy_until_s
                    and policy.take_reward(now_s=now)):
                pump.request(duration_s=pulse_s, delay_s=delay_s,
                             trial_num=sequence.current_trial)
                reward_busy_until_s = now + delay_s + pulse_s
            return False

        def begin_timeout(blank):
            nonlocal timeout_onset
            if interrupted not in ("touch", "fixation_broken"):
                return
            timeout_onset = blank
            timeout_s = touch_timeout if interrupted == "touch" else policy.timeout
            logger.log_frame_flip(
                trial_num=sequence.current_trial, event="timeout_interval",
                timestamp_perf_ns=blank.actual_perf_ns,
                requested_timestamp_perf_ns=blank.requested_perf_ns, requested_duration=timeout_s,
            )
            policy.blocked_until_s = max(policy.blocked_until_s, blank.actual_perf_s + timeout_s)
            messages.log("INFO", f"timeout_started trial_num={sequence.current_trial} reason={interrupted} "
                f"reacquire_after_task_time_ns={logger.task_time_ns(timestamp_perf_s=policy.blocked_until_s)}",
                timestamp_perf_ns=blank.actual_perf_ns)

        sequence = RSVPSequence(
            win=win, fps=fps, duration=duration, iti=iti, n=n, draw=draw, poll=poll,
            logger=logger, behavior_logger=logs.behavior_logger, show_preview=show_preview,
            message_logger=messages,
            on_interrupted_clear=begin_timeout,
            onset_ready=lambda: policy.presentation_ready,
            fixation_gate=gate,
        )

        def prepare():
            payload = None
            preparation_deadline = time.perf_counter() + _TRIAL_PREPARATION_TIMEOUT_S
            while payload is None:
                controls()
                if timeout_active:
                    poll()
                    if sequence.sync_display is not None:
                        deadline = policy.blocked_until_s
                        service_background_presenter(
                            deadline_perf_s=deadline if time.perf_counter() < deadline else None,
                        )
                if time.perf_counter() >= preparation_deadline:
                    raise RuntimeError("RSVP stimulus preparation timed out")
                payload = buffer.get_next_trial(timeout=0.01)
            pairs, metadata, rendered = decode_sampled_trial(payload)
            pair = pairs[0]
            stimulus = utils.make_image_stim_from_array(
                win, rendered[pair], size=image_size, ori=rotation,
            )
            stimulus.pos = rotate_centered_point(center, rotation)
            return dict(
                pair=pair, metadata=metadata[0], stimulus=stimulus, position=center,
                re_presentation_index=payload.get("re_presentation_index"),
                re_presentation_fallback=payload.get("re_presentation_fallback", False),
                preview=dict(image_payload=serialize_preview_image(rendered[pair]),
                             pos=center, size=image_size, ori=0) if preview is not None else None,
            )

        # All textures for an uninterrupted block are prepared before its cue.
        # Only interrupted ordinary items need a new draw during timeout.
        prepared = deque(prepare() for _ in range(n))
        if affinity.get("main_cpu_affinity"):
            set_process_cpu_affinity(affinity["main_cpu_affinity"])
        if luminance_level_dist is None:
            sampling = ("uniform_and_active_foraging_replay" if sampler.pool else
                        "uniform_base_pairs_and_luminance_with_replacement")
        else:
            sampling = ("weighted_luminance_and_active_foraging_replay" if sampler.pool else
                        "uniform_base_pairs_and_weighted_luminance_with_replacement")
        messages.log("INFO", "rsvp_settings " + json.dumps({
            "stimuli": {
                "shapes_tsv": str(Path(cfg["shapes_tsv"]).resolve()),
                "colors_tsv": str(Path(cfg["colors_tsv"]).resolve()),
                "n_shapes": len(space.shapes), "n_colors": space.n_colors,
                "n_lum_levels": space.n_lum_levels, "seed": cfg.get("seed"),
                "use_luminance_levels": levels,
                "luminance_level_dist": luminance_level_dist,
                "sampling": sampling,
                "re_presentation_prob": sampler.probability,
                "re_presentation_pool_size": len(sampler.pool),
                "image_size": image_size, "background_rgb": space.bg,
                **{key: cfg.get(key) for key in ("stroke_width", "stroke_color", "stroke_linejoin", "stroke_linecap")},
            },
            "gate": {
                "eye_tracking_enabled": gate is not None,
                **({
                    "fixation_criteria_s": gate.fixation_criteria_s,
                    "initial_fixation_window_radius_px": gate.fixation_window_radius,
                    "max_sample_age_s": eye_settings.uart.max_sample_age_s,
                    "broken_fixation_timeout": policy.timeout,
                    "fixation_blink_tolerance_s": gate.blink_tolerance_s,
                    "automatic_recalibration": eye_settings.automatic_recalibration,
                } if gate is not None else {}),
            },
            "presentation": {
                "n_trials": n, "duration_s": duration, "iti_s": iti,
                "fixed_positions": True, "center_point": center,
                "fixation_size": cfg.get("fixation_size", 20),
                **({
                    "dot_size": cfg.get("dot_size", 40),
                    "init_dot_color": cfg.get("init_dot_color", cfg.get("dot_color", (50, 50, 50))),
                } if gate is not None else {}),
                "block_context_symbol": cfg.get("block_context_symbol"),
                "timeout_duration_seconds": touch_timeout,
            },
            "reward": {
                "pump_pulse_time_seconds": pulse_s, "pump_delay_time": delay_s,
                "fixation_reward_interval": policy.interval, "fixation_reward_jitter": policy.jitter,
            },
            "hardware": {"enabled": outputs.enabled, **(
                {"daq_address": outputs.address, "daq_module_name": outputs.module_name,
                 "pump_pin": cfg.get("pump_pin", 0)} if outputs.enabled else {}
            )},
            "implementation": {
                "input_poll_interval_s": AFC_INPUT_POLL_INTERVAL_S,
                **({
                    "fixation_accept_fraction": FIXATION_ACCEPT_FRACTION,
                    "fixation_radius_epsilon_px": FIXATION_RADIUS_EPSILON_PX,
                } if gate is not None else {}),
                "flip_submission_lead_fraction": DEFAULT_FLIP_SUBMISSION_LEAD_FRACTION,
            },
        }, sort_keys=True, separators=(",", ":")))
        messages.log("INFO", f"timing_quantization_global fps={fps:.6f} frame_dur_s={frame_s:.9f} "
                     f"duration={duration:.6f}s-> {sequence.duration.frame_count}fr({sequence.duration.scheduled_s:.6f}s) "
                     f"iti={iti:.6f}s-> {sequence.iti.frame_count}fr({sequence.iti.scheduled_s:.6f}s)")
        messages.log("INFO", f"task_ready n_trials={n} prepared_trials={len(prepared)}")
        logs.flush()
        event_driven = cfg.get("sync_override", False)
        sync_display = utils.configure_sync_bar(
            win, cfg.get("sync_bar"), sync_pin=cfg.get("sync_pin", 18), event_logger=logger,
            session_logs=logs, screen_config=screen_config, experimenter_preview=preview,
            rotation_degrees=rotation, frame_duration_s=frame_s, msg_logger=messages,
            block_context_symbol=cfg.get("block_context_symbol"), event_driven=event_driven,
        )
        sequence.sync_display = sync_display
        sync_active = sync_display is not None
        next_log_checkpoint_s = next_recording_check_s = time.perf_counter()

        def flush_logs():
            nonlocal next_log_checkpoint_s, next_recording_check_s
            logs.flush()
            next_log_checkpoint_s = next_recording_check_s = time.perf_counter() + _LOG_CHECKPOINT_INTERVAL_S

        def checkpoint_logs(*, next_flip_s=None):
            nonlocal next_recording_check_s
            now_s = time.perf_counter()
            if now_s < next_log_checkpoint_s:
                return
            if next_flip_s is None or now_s + 3 * frame_s < next_flip_s:
                flush_logs()
            elif logs.eye_tracking is not None and now_s >= next_recording_check_s:
                # Keep checking the recorder even when late gaze leaves no
                # room to write the buffered TSV rows during this grey gap.
                logs.eye_tracking.check_recording_error()
                next_recording_check_s = now_s + _LOG_CHECKPOINT_INTERVAL_S

        flush_logs()

        def poll_acquisition():
            if poll() or policy.active:
                return True
            checkpoint_logs()
            return False

        def poll_timeout():
            if poll():
                return True
            checkpoint_logs(next_flip_s=policy.blocked_until_s if not touch_down else None)
            return False

        while sequence.completed_trials < n:
            interrupted = None
            timeout_active = False
            timeout_onset = None
            sequence.current_trial = None
            offset = None
            if gate is not None:
                draw(cue=True)
                cue_on = flip_with_timestamps(win)
                gate.start(
                    [center], screen_size=scene_size, onset_perf_s=cue_on.actual_perf_s,
                )
                logger.log_frame_flip(
                    trial_num=None, event="option_1_dot",
                    timestamp_perf_ns=cue_on.actual_perf_ns, requested_timestamp_perf_ns=cue_on.requested_perf_ns,
                )
                show_preview(cue=True)
                sequence.set_sync_idle(True)
                while not policy.active and interrupted is None:
                    wait_until(time.perf_counter() + AFC_INPUT_POLL_INTERVAL_S,
                               poll_callback=poll_acquisition, protect_deadline=not sync_active)
            else:
                # Check touch/exit first, then start the normal reward schedule
                # immediately, without a cue flip or fixation dwell.
                poll()
            target = None
            while policy.active and interrupted is None and sequence.completed_trials < n:
                if poll():
                    break
                current_item = prepared[0]
                replay_index = current_item["re_presentation_index"]
                current_item["settings"] = {
                    **live_settings.values,
                    "is_re_presentation": int(replay_index is not None),
                    "re_presentation_index": "" if replay_index is None else replay_index,
                }
                completed, offset = sequence.present(current_item, target=target)
                if offset is not None:
                    prepared.popleft()
                    if current_item["re_presentation_fallback"] and not warned_exhausted:
                        messages.log("WARN", f"{REPLAY_KEY} exhausted for new draws, using fresh RSVP draws")
                        warned_exhausted = True
                    if not completed and (current_item.get("outcome") in {"blink", "unconfirmed_loss"}
                                          or replay_index is not None):
                        # Preserve this texture for a later valid attempt without
                        # drawing a replacement in the middle of a fixation bout.
                        prepared.append(current_item)
                current_item = None
                if interrupted is not None:
                    break
                if offset is None:
                    break
                target = offset.actual_perf_s + sequence.iti.scheduled_s
                if sequence.completed_trials == n:
                    sequence.finish_iti(offset.actual_perf_s)
                else:
                    checkpoint_logs(next_flip_s=target)
            if interrupted == "experimenter_exit":
                raise _ExitRequested
            if interrupted is not None:
                # Present blank before output/log flushing or replacement preparation.
                # The presenter logs an interrupted clear before its behavior
                # row. Only cue/ITI interruptions need another clearing flip.
                if timeout_onset is None:
                    draw()
                    begin_timeout(flip_with_timestamps(win))
                show_preview()
                timeout_active = True
                sequence.set_sync_idle(True)
                flush_logs()
                while len(prepared) < n - sequence.completed_trials:
                    prepared.append(prepare())
                poll()
                if interrupted == "experimenter_exit":
                    raise _ExitRequested
                while time.perf_counter() < policy.blocked_until_s or touch_down:
                    now = time.perf_counter()
                    timed_wait = sync_active and now < policy.blocked_until_s
                    deadline = policy.blocked_until_s if timed_wait else now + AFC_INPUT_POLL_INTERVAL_S
                    wait_until(deadline, poll_callback=poll_timeout,
                               protect_deadline=timed_wait or not sync_active)
                    if interrupted == "experimenter_exit":
                        raise _ExitRequested
        return status
    except _ExitRequested:
        status = "experimenter_exit"
        return status
    except SystemExit as exc:
        status = "experimenter_exit" if exc.code == USER_EXIT_CODE else "error"
        raise
    except BaseException as exc:
        status = "error"
        if logs is not None:
            logs.message_logger.log("ERROR", f"task_failed error={type(exc).__name__}: {exc}")
        raise
    finally:
        if gate is not None:
            gate.stop()
        try:
            if pump is not None:
                pump.stop()
                if logs is not None:
                    for edge in pump.drain_edges():
                        logs.event_logger.log_signal(
                            trial_num=edge.trial_num, event="pump_on" if edge.active else "pump_off",
                            timestamp_perf_ns=edge.actual_perf_ns,
                            requested_timestamp_perf_ns=edge.requested_perf_ns,
                            requested_duration=edge.pulse_duration_s,
                        )
        finally:
            try:
                if win is not None:
                    utils.finish_block_sync(win, suppress_errors=True)
                if buffer is not None:
                    buffer.close()
                if preview is not None:
                    preview.close()
            finally:
                try:
                    if win is not None:
                        utils.close_task_window(win)
                except Exception as exc:
                    status = "error"
                    if logs is not None:
                        logs.message_logger.log("ERROR", f"display_cleanup_failed error={type(exc).__name__}: {exc}")
                    raise
                finally:
                    try:
                        if logs is not None:
                            logs.message_logger.log("INFO", f"session_end status={status} "
                                f"total_trials={sequence.trial_num if sequence else 0} "
                                f"completed_trials={sequence.completed_trials if sequence else 0}")
                            logs.close()
                        elif live_settings is not None:
                            live_settings.close(None)
                    finally:
                        if affinity.get("current_affinity"):
                            set_process_cpu_affinity(affinity["current_affinity"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    for name in ("subject", "output_dir", "main_screen", "experimenter_screen"):
        parser.add_argument("--" + name)
    for name in ("n", "seed"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--refresh_rate", type=float)
    parser.add_argument("--use_luminance_levels", type=int, nargs="+", help="Allowed zero-based luminance indices for fresh draws")
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg.update({key: value for key, value in vars(args).items()
                if value is not None and key not in ("config", "main_screen", "experimenter_screen")})
    try:
        status = run_task(cfg, screen_config=load_screen_config(
            cfg, cli_main=args.main_screen, cli_experimenter=args.experimenter_screen,
        ), config_path=args.config)
        if status != "done":
            sys.exit(USER_EXIT_CODE)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
