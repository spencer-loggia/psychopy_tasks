"""Optional one-second context symbol shared by visual task blocks."""

from .frame_timing import FrameTransitionScheduler, flip_with_timestamps, plan_frame_duration
from .screen import oriented_size


def show_block_context(win, symbol, *, frame_duration_s, logger, rotation_degrees=0,
                       preview=None, poll_callback=None):
    if symbol is None or symbol == "":
        return True
    if not isinstance(symbol, str):
        raise ValueError("block_context_symbol must be a string")
    from psychopy import event, visual

    if preview is not None:
        # Task windows use rgb; also accept a custom rgb255 window.
        preview_bg = tuple(round(float(v) if win.colorSpace == "rgb255" else (float(v) + 1) * 127.5)
                           for v in win.color)
        preview_size = oriented_size(tuple(win.size), rotation_degrees)
    background = visual.Rect(
        win, width=win.size[0], height=win.size[1], units="pix",
        fillColor=win.color, lineColor=win.color, colorSpace=win.colorSpace,
    )
    label = visual.TextStim(
        win, text=symbol, pos=(0, 0), height=min(win.size) * 0.25,
        units="pix", color=(1, 1, 1), colorSpace="rgb", ori=rotation_degrees,
        autoLog=False,
    )
    background.draw()
    label.draw()
    onset = flip_with_timestamps(win)
    logger.log_frame_flip(
        trial_num=None, event="block_context_on", requested_duration=1.0,
        timestamp_perf_ns=onset.actual_perf_ns,
        requested_timestamp_perf_ns=onset.requested_perf_ns,
    )
    if preview is not None:
        preview.show_block_context(symbol, bg_rgb_255=preview_bg, main_size=preview_size)
    background.draw()

    def poll():
        return bool((preview is not None and preview.poll()) or
                    event.getKeys(["escape"]) or
                    (poll_callback is not None and poll_callback()))

    plan = plan_frame_duration(1.0, 1 / frame_duration_s, minimum_frames=1)
    offset = FrameTransitionScheduler(frame_duration_s).flip_at(
        win, onset.actual_perf_s + plan.scheduled_s, poll_callback=poll,
    )
    completed = offset is not None
    if offset is None:
        background.draw()
        offset = flip_with_timestamps(win)
    logger.log_frame_flip(
        trial_num=None, event="block_context_off", timestamp_perf_ns=offset.actual_perf_ns,
        requested_timestamp_perf_ns=offset.requested_perf_ns,
    )
    if preview is not None:
        preview.show_block_context("", bg_rgb_255=preview_bg, main_size=preview_size)
    return completed
