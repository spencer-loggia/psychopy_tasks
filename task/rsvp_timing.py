"""Refresh-locked RSVP presentation, independent of task/hardware setup."""

import time

from bin.frame_timing import (
    FrameTransitionScheduler, flip_with_timestamps, plan_frame_duration,
    wait_until, wait_until_flip_submission,
)
from bin.touch_input import AFC_INPUT_POLL_INTERVAL_S
from bin.logger import option_position_columns, option_position_values


BEHAVIOR_FIELDS = [
    "trial_num", "pump_pulse_time", "fixation_window_radius", "fixation_reward_interval",
    "shape_0", "color_0", "lum_0", "shape_id_0", "color_id_0",
    "is_re_presentation", "re_presentation_index",
    *option_position_columns(0), "completed", "completed_trials", "outcome",
    "exposure_duration_s", "exposure_timing_error_s", "fixation_offset_status",
    "main_display_transition_count", "main_display_transition_misses",
    "main_display_max_transition_error_s",
]


class RSVPSequence:
    """Run preloaded presentations while one sustained fixation remains valid.

    Callbacks never load stimuli or perform disk/hardware I/O during a bout.
    Each actual onset gets a trial number. A normally cleared exposure counts
    as complete if no interruption or gaze loss disqualifies it.
    """

    def __init__(self, *, win, fps, duration, iti, n, draw, poll, logger,
                 behavior_logger, message_logger=None, show_preview=lambda *args: None,
                 on_interrupted_clear=None, onset_ready=None, fixation_gate=None):
        self.win = win
        self.duration = plan_frame_duration(duration, fps, minimum_frames=1)
        self.iti = plan_frame_duration(iti, fps, minimum_frames=1 if iti > 0 else 0)
        self.n = n
        self.draw = draw
        self.poll = poll
        self.logger = logger
        self.behavior = behavior_logger
        self.messages = message_logger
        self.on_interrupted_clear = on_interrupted_clear
        self.onset_ready = onset_ready
        self.fixation_gate = fixation_gate
        self.preview = show_preview
        self.sync_display = None
        self.scheduler = FrameTransitionScheduler(1 / fps)
        self.trial_num = 0
        self.completed_trials = 0
        self.current_trial = None

    def set_sync_idle(self, enabled):
        if self.sync_display is not None:
            self.sync_display.set_intertrial_idle(enabled)

    def flip(self, event, *, item=None, target=None, requested_duration=None,
             before_flip=None, trial_num=None):
        self.draw(item)
        if target is not None and not wait_until_flip_submission(
            target, self.scheduler.frame_duration_s, poll_callback=self.poll,
        ):
            return None
        sync_display = self.sync_display
        if item is not None:
            if self.onset_ready is not None and self.poll():
                return None
            interrupted = False

            def poll_onset():
                nonlocal interrupted
                interrupted = self.poll()
                return interrupted or (sync_display is not None and self.onset_ready())

            while self.onset_ready is not None and not self.onset_ready():
                # A blink beyond the scheduled grey interval is idle. The
                # next stimulus gets a fresh schedule when gaze returns.
                target = None
                self.set_sync_idle(True)
                wait_until(time.perf_counter() + AFC_INPUT_POLL_INTERVAL_S,
                           poll_callback=poll_onset, protect_deadline=sync_display is None)
                if interrupted:
                    return None
            self.set_sync_idle(False)
        if before_flip is not None:
            before_flip()
        timing = flip_with_timestamps(self.win, sync_event=event if sync_display is not None else None)
        if target is not None:
            self.scheduler.record(target, timing.actual_perf_s)
        if timing is not None:
            self.logger.log_frame_flip(
                trial_num=self.current_trial if trial_num is None else trial_num, event=event,
                timestamp_perf_ns=timing.actual_perf_ns,
                requested_timestamp_perf_ns=timing.requested_perf_ns,
                requested_duration=requested_duration,
            )
        return timing

    def _poll_offset(self, offset):
        """Catch delayed camera samples within the existing grey interval.

        Keep polling controls, gaze and rewards, reserving two frames for the
        next draw. The next deadline stays anchored to the actual offset.
        """
        gate = self.fixation_gate
        if gate is None or gate.last_sample_perf_s is None:
            return self.poll(), False
        deadline = offset + self.iti.scheduled_s - 2 * self.scheduler.frame_duration_s
        interrupted = False
        covered = False

        def confirmed():
            nonlocal interrupted, covered
            # Check policy after reading the watermark. A worker can publish
            # a break and a new sample between these two operations.
            sample = gate.last_sample_perf_s
            interrupted = self.poll()
            covered = sample is not None and sample >= offset
            return interrupted or covered

        wait_until(deadline, poll_callback=confirmed, poll_interval_s=AFC_INPUT_POLL_INTERVAL_S)
        return interrupted, covered

    def present(self, item, *, target=None):
        """Return (completed, grey flip); log interrupted attempts as well."""
        if self.poll():
            return False, None
        self.scheduler = FrameTransitionScheduler(self.scheduler.frame_duration_s)
        trial_num = self.trial_num + 1

        def log_pre_trial():
            # Same diagnostic vocabulary as active foraging. Buffer these rows
            # only after the onset wait succeeds, so an interrupted ITI cannot
            # create messages for a presentation that never started.
            if self.messages is not None:
                now_ns = time.perf_counter_ns()
                self.messages.log("INFO", f"trial_loaded trial_num={trial_num} "
                    f"trial_option_meta={[tuple(item['metadata'])]} trial_options={[tuple(item['pair'])]}",
                    timestamp_perf_ns=now_ns)
                self.messages.log("INFO", f"position_assigned trial_num={trial_num} "
                    f"option_num=1 screen_px={tuple(item['position'])}", timestamp_perf_ns=now_ns)

        onset = self.flip("option_1_on", item=item, target=target, trial_num=trial_num,
                          requested_duration=self.duration.requested_s, before_flip=log_pre_trial)
        if onset is None:
            return False, None
        self.trial_num = self.current_trial = trial_num
        item.pop("outcome", None)
        item.pop("interruption_perf_ns", None)
        self.preview(item)
        offset = self.flip(
            "option_1_off", target=onset.actual_perf_s + self.duration.scheduled_s,
        )
        completed = offset is not None
        covered = False
        if completed:
            interrupted, covered = self._poll_offset(offset.actual_perf_s)
            if interrupted:
                # Use the time of an interruption observed after the swap.
                completed = item.get("interruption_perf_ns", offset.actual_perf_ns) > offset.actual_perf_ns
        if offset is None:
            # Touch or gaze loss cancels the scheduled offset and blanks on
            # the very next achievable refresh, without waiting out duration.
            offset = self.flip("option_1_off")
        fixation_offset_status = "not_tracked"
        exposure_loss = None
        if self.fixation_gate is not None:
            exposure_loss = self.fixation_gate.exposure_loss(onset.actual_perf_s, offset.actual_perf_s)
            fixation_offset_status = "sampled_through_offset" if covered else "unresolved"
            if not completed and item.get("outcome") == "fixation_broken":
                fixation_offset_status = "broken"
            elif exposure_loss is not None:
                fixation_offset_status = exposure_loss
        if completed:
            # Tolerate a blink for the fixation bout, never for a visual
            # exposure. Keep both scheduled flips and the full grey gap.
            if exposure_loss is not None:
                item["outcome"] = exposure_loss
                completed = False
            else:
                self.completed_trials += 1
            self.logger.log_event(
                trial_num=self.current_trial, event="inter_trial_interval", event_type="lifecycle",
                timestamp_perf_ns=offset.actual_perf_ns, requested_duration=self.iti.requested_s,
            )
        elif self.on_interrupted_clear is not None:
            self.on_interrupted_clear(offset)
        exposure_s = (offset.actual_perf_ns - onset.actual_perf_ns) / 1e9
        shape, color, lum = item["metadata"]
        self.behavior.writerow({
            "trial_num": self.trial_num, "completed_trials": self.completed_trials,
            **item.get("settings", {}),
            "completed": int(completed), "shape_0": shape, "color_0": color, "lum_0": lum,
            "shape_id_0": item["pair"][0], "color_id_0": item["pair"][1],
            **option_position_values([item["position"]]),
            "outcome": "completed" if completed else item.get("outcome", "interrupted"),
            "exposure_duration_s": f"{exposure_s:.9f}",
            "exposure_timing_error_s": f"{exposure_s - self.duration.scheduled_s:.9f}",
            "fixation_offset_status": fixation_offset_status,
            "main_display_transition_count": self.scheduler.transition_count,
            "main_display_transition_misses": self.scheduler.missed_transition_count,
            "main_display_max_transition_error_s": self.scheduler.maximum_absolute_error_s,
        })
        if self.messages is not None:
            self.messages.log("INFO", f"main_display_timing trial_num={trial_num} "
                f"transitions={self.scheduler.transition_count} "
                f"misses={self.scheduler.missed_transition_count} "
                f"max_abs_error_s={self.scheduler.maximum_absolute_error_s:.9f} "
                "scope=scheduled_visual_transitions")
        self.preview(None)
        # The completed trial owns its ITI. Acquisition cues start a new bout
        # with no trial number until the next stimulus actually appears.
        return completed, offset

    def finish_iti(self, onset_s):
        # The last stimulus still gets its full configured grey interval.
        return wait_until(onset_s + self.iti.scheduled_s, poll_callback=self.poll)
