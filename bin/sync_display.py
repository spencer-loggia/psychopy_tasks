"""Integrate a sync bar with sparse PsychoPy scene presentation.

Sync-only swaps preserve the pending task scene entirely on the GPU. They also
isolate pending callOnFlip/autoDraw work, so an upcoming task transition cannot
accidentally happen on an earlier sync refresh.
"""
from __future__ import annotations

import atexit
import ctypes
import math
from pathlib import Path
import time

from . import frame_timing
from .sync_bar import BIT_RATE_HZ, SyncBar, SyncBarConfig
from .video_playback import is_raspberry_pi, raspberry_pi_model


def open_header_gpio_chip(gpio):
    """Open the controller serving the header and return its handle and chip number."""
    model = raspberry_pi_model().lower()
    if "raspberry pi 5" not in model and "raspberry pi compute module 5" not in model:
        handle = gpio.gpiochip_open(0)
        if handle < 0:
            raise RuntimeError(f"gpiochip_open returned {handle}")
        return handle, 0

    # Linux assigns gpiochip device numbers. RP1 owns the Pi 5 header lines.
    for device in sorted(Path("/dev").glob("gpiochip[0-9]*")):
        number = device.name.removeprefix("gpiochip")
        if not number.isdecimal():
            continue
        try:
            handle = gpio.gpiochip_open(int(number))
        except Exception:
            continue
        if handle < 0:
            continue
        try:
            info = gpio.gpio_get_chip_info(handle)
            if isinstance(info, (list, tuple)) and len(info) == 4 and info[0] == 0 and info[3] == "pinctrl-rp1":
                return handle, int(number)
        except Exception:
            pass
        gpio.gpiochip_close(handle)
    raise RuntimeError("Could not open the RP1 header GPIO controller (pinctrl-rp1)")


class PendingSceneBuffer:
    """One reusable GPU buffer; no screenshots, readback, or texture uploads."""

    def __init__(self, win):
        from pyglet import gl

        self.gl = gl
        self.win = win
        self.width, self.height = map(int, win.size)
        self.framebuffer = gl.GLuint()
        self.renderbuffer = gl.GLuint()
        win._setCurrent()
        self.target = getattr(win, "frameBuffer", 0) if win.useFBO else 0
        self.target_buffer = gl.GL_COLOR_ATTACHMENT0 if win.useFBO else gl.GL_BACK
        try:
            gl.glGenFramebuffers(1, ctypes.byref(self.framebuffer))
            gl.glGenRenderbuffers(1, ctypes.byref(self.renderbuffer))
            gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, self.renderbuffer)
            gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, gl.GL_RGBA8, self.width, self.height)
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.framebuffer)
            gl.glFramebufferRenderbuffer(
                gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0,
                gl.GL_RENDERBUFFER, self.renderbuffer,
            )
            if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
                raise RuntimeError("Sync bar requires a complete GPU scene buffer")
        except BaseException:
            self.close()
            raise
        finally:
            gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, 0)
            self._bind_task_buffer()

    def _bind_task_buffer(self):
        gl = self.gl
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.target)
        gl.glReadBuffer(self.target_buffer)
        gl.glDrawBuffer(self.target_buffer)

    def _copy(self, source, source_buffer, target, target_buffer):
        gl = self.gl
        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, source)
        gl.glReadBuffer(source_buffer)
        gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, target)
        gl.glDrawBuffer(target_buffer)
        gl.glBlitFramebuffer(
            0, 0, self.width, self.height, 0, 0, self.width, self.height,
            gl.GL_COLOR_BUFFER_BIT, gl.GL_NEAREST,
        )

    def save_and_show_front(self):
        gl = self.gl
        self.win._setCurrent()
        self._scissor = bool(gl.glIsEnabled(gl.GL_SCISSOR_TEST))
        self._scissor_box = (gl.GLint * 4)()
        gl.glGetIntegerv(gl.GL_SCISSOR_BOX, self._scissor_box)
        gl.glDisable(gl.GL_SCISSOR_TEST)
        self._copy(self.target, self.target_buffer, self.framebuffer, gl.GL_COLOR_ATTACHMENT0)
        self._copy(0, gl.GL_FRONT, self.target, self.target_buffer)
        self._bind_task_buffer()

    def restore(self):
        gl = self.gl
        gl.glDisable(gl.GL_SCISSOR_TEST)
        self._copy(self.framebuffer, gl.GL_COLOR_ATTACHMENT0, self.target, self.target_buffer)
        self._bind_task_buffer()
        gl.glScissor(*self._scissor_box)
        if self._scissor:
            gl.glEnable(gl.GL_SCISSOR_TEST)
        else:
            gl.glDisable(gl.GL_SCISSOR_TEST)

    def close(self):
        self.win._setCurrent()
        gl = self.gl
        gl.glDeleteFramebuffers(1, ctypes.byref(self.framebuffer))
        gl.glDeleteRenderbuffers(1, ctypes.byref(self.renderbuffer))


class SyncDisplay:
    def __init__(self, win, bar, frame_duration_s, *, scene_buffer=None, gpio_module=None,
                 gpio_chip=None, codeword_callback=None, event_driven=False):
        self.win = win
        self.bar = bar
        self.codeword_callback = codeword_callback
        self.frame_duration_s = float(frame_duration_s)
        if not math.isfinite(self.frame_duration_s) or self.frame_duration_s <= 0:
            raise ValueError("frame_duration_s must be positive and finite")
        self.gpio_module, self.gpio_chip = gpio_module, gpio_chip
        self.original_flip = win.flip
        self.last_flip_perf_s = None
        self.extra_flip_count = 0
        self.closed = False
        self._header_complete = False
        self._footer_started = False
        self._footer_complete = False
        self.event_driven = event_driven
        self._intertrial_idle = False
        self._idle_swap_budget_s = 3 * self.frame_duration_s
        self._task_transition = None
        self._codeword_active = False
        # A symbol occupies whole refreshes and is never shorter than 1/15 s.
        frames = max(1, math.ceil(1 / (BIT_RATE_HZ * self.frame_duration_s) - 1e-9))
        self.bar.bit_period_ns = math.ceil(max(1 / BIT_RATE_HZ, frames * self.frame_duration_s) * 1e9)
        minimum = self.bar.config.interval_mean_seconds - self.bar.config.interval_variance_seconds
        if minimum + 1e-8 < 3 * self.bar.bit_period_ns / 1e9:
            raise ValueError("sync_bar minimum random interval must span at least three codeword bits")
        self.buffer = PendingSceneBuffer(win) if scene_buffer is None else scene_buffer
        win.flip = self.flip
        atexit.register(self.close)

    def _capture_flip(self):
        self.last_flip_perf_s = time.perf_counter()

    def _next_refresh(self, now):
        if self.last_flip_perf_s is None:
            return now + self.frame_duration_s
        frames = max(1, math.floor((now - self.last_flip_perf_s) / self.frame_duration_s) + 1)
        return self.last_flip_perf_s + frames * self.frame_duration_s

    def flip(self, *args, **kwargs):
        task_transition, self._task_transition = self._task_transition, None
        return self._present(args, kwargs, allow_random=not self.event_driven,
                             task_transition=task_transition)

    def _present(self, args, kwargs, *, allow_random, task_transition=None):
        queued = len(self.win._toCall)
        captures = [item for item in self.win._toCall
                    if item["function"] is frame_timing.capture_perf_counter_on_flip]
        # A single swap changes both the task scene and bar. Share its existing
        # visual clock capture so downstream reconstruction can group the rows.
        capture = captures[0]["args"][0] if captures else None
        target = self._next_refresh(time.perf_counter()) + self.frame_duration_s / 2
        self.bar.prepare_flip(target, allow_random=allow_random, task_transition=task_transition, flip_capture=capture)
        self.win.callOnFlip(self._capture_flip)
        # Keep the display timestamp and GPIO edge ahead of task callbacks
        # (which may reset input devices or do more expensive bookkeeping).
        sync_callbacks = self.win._toCall[queued:]
        self.win._toCall[queued:] = []
        self.win._toCall[:] = [item for item in self.win._toCall
                              if item["function"] is not frame_timing.capture_perf_counter_on_flip]
        self.win._toCall[:0] = captures + sync_callbacks[-1:] + sync_callbacks[:-1]
        result = self.original_flip(*args, **kwargs)
        self.bar.flush_events()
        return result

    def request_task_transition(self, event=None, *, phase=None):
        """Put one inversion or explicit phase on the next ordinary task swap."""
        if self.event_driven and not self.closed and not self._codeword_active:
            if phase is not None and (type(phase) is not int or phase not in (0, 1)):
                raise ValueError("Task sync phase must be 0, 1, or None")
            self._task_transition = (event, phase, time.perf_counter_ns())

    def set_intertrial_idle(self, enabled):
        """Let task-declared static waits service the random sync schedule."""
        self._intertrial_idle = enabled

    def service(self, *, deadline_perf_s=None):
        if self.closed or self.last_flip_perf_s is None:
            return
        if self.event_driven and (not self._intertrial_idle or self._codeword_active
                                  or self._task_transition is not None):
            return
        target = self.bar.next_flip_perf_s
        if target is None:
            return
        now = time.perf_counter()
        if now < target - frame_timing.DEFAULT_FLIP_SUBMISSION_LEAD_FRACTION * self.frame_duration_s:
            return
        refresh = self._next_refresh(now)
        # Keep room to prepare the next task swap. In event-driven mode an
        # idle swap also budgets for the buffer copies and any measured stall.
        # The task's next marked swap can supply an edge if the idle one is due too late.
        ready = max(refresh, now + self._idle_swap_budget_s) if self.event_driven else refresh
        if deadline_perf_s is not None and ready + self.frame_duration_s >= deadline_perf_s:
            return
        self._flip_sync_only(allow_random=True)
        if self.event_driven:
            self._idle_swap_budget_s = max(self._idle_swap_budget_s, time.perf_counter() - now)

    def _run_word(self, kind, *, mask=False):
        first = True
        while self.bar.word_end_perf_s is None:
            frame_timing.wait_until_flip_submission(
                self.bar.next_flip_perf_s, self.frame_duration_s,
            )
            self._flip_sync_only(mask=mask and first)
            if first and self.bar.word_start_perf_ns is not None:
                if self.bar.event_logger is not None:
                    self.bar.event_logger.log_event(
                        trial_num=None, event=f"sync_{kind}_begin", event_type="lifecycle",
                        timestamp_perf_ns=self.bar.word_start_perf_ns,
                    )
                first = False
        frame_timing.wait_until(self.bar.word_end_perf_s)
        if self.bar.event_logger is not None:
            self.bar.event_logger.log_event(
                trial_num=None, event=f"sync_{kind}_end", event_type="lifecycle",
                timestamp_perf_ns=time.perf_counter_ns(),
            )

    def _codeword_mode(self, active):
        self._codeword_active = active
        self.bar.preview_enabled = not active
        if not active and self.bar.preview_callback is not None:
            self.bar.preview_callback(self.bar.phase)
        if self.codeword_callback is not None:
            self.codeword_callback(active)

    def start_block_signal(self, experiment_number=0, block_number=0):
        """Finish the identity codeword before allowing task presentation."""
        if self.closed or self._header_complete:
            return
        if self.event_driven:
            self._flip_sync_only(mask=True)
            self._hold_codeword_guard(self.last_flip_perf_s)
        if not self.bar.start(block_start=True, experiment_number=experiment_number, block_number=block_number):
            return
        self._codeword_mode(True)
        try:
            self._run_word("start")
            if self.event_driven:
                self._hold_codeword_guard(self.last_flip_perf_s)
            self._header_complete = True
        finally:
            self._codeword_mode(False)

    def finish_block_signal(self, experiment_date):
        """Mask the task and transmit the date before acquisition/window teardown."""
        if self.closed or not self._header_complete or self._footer_complete:
            return
        if self._footer_started:
            raise RuntimeError("The block end codeword was interrupted and is incomplete")
        self._footer_started = True
        if self.event_driven:
            self.set_intertrial_idle(False)
            self._task_transition = None
            self._flip_sync_only(mask=True, task_transition=(None, 0, time.perf_counter_ns()))
            self._hold_codeword_guard(self.last_flip_perf_s)
        self.bar.finish(experiment_date)
        self._codeword_mode(True)
        try:
            self._run_word("end", mask=not self.event_driven)
            # Return mask and GPIO to idle on a real swap after the final hold.
            self.bar.idle()
            self._flip_sync_only()
            self._footer_complete = True
        finally:
            self._codeword_mode(False)

    def _hold_codeword_guard(self, onset_perf_s):
        frame_timing.wait_until(onset_perf_s + 3 * self.bar.bit_period_ns / 1e9)

    def _flip_sync_only(self, *, mask=False, allow_random=None, task_transition=None):
        """Swap just the bar, leaving the next task scene and callbacks queued."""
        pending = {}
        for name in ("_toCall", "_toLog", "_toDraw", "_toDrawDepths"):
            if hasattr(self.win, name):
                pending[name] = getattr(self.win, name)
                setattr(self.win, name, [])
        try:
            self.buffer.save_and_show_front()
            try:
                if mask:
                    self.win.clearBuffer()
                self._present((), {}, allow_random=not self.event_driven if allow_random is None else allow_random,
                              task_transition=task_transition)
                self.extra_flip_count += 1
            finally:
                self.buffer.restore()
        finally:
            for name, value in pending.items():
                setattr(self.win, name, value)

    def close(self):
        if self.closed:
            return
        self.closed = True
        atexit.unregister(self.close)
        self.win.flip = self.original_flip
        frame_timing.set_background_presenter(None)
        try:
            self.bar.close()
        finally:
            try:
                self.buffer.close()
            finally:
                if self.gpio_module is not None:
                    self.gpio_module.gpiochip_close(self.gpio_chip)


def configure_sync_bar(
    win, config=None, *, sync_pin=18, event_logger=None,
    experimenter_preview=None, rotation_degrees=0, frame_duration_s=1 / 60,
    msg_logger=None, experiment_number=0, block_number=0, before_start=None, event_driven=False,
    reset_random_on_task_flip=True,
):
    config = SyncBarConfig.from_mapping(config, sync_pin=sync_pin)
    sync_pin = config.sync_pin
    if not config.enabled:
        return None
    if getattr(win, "_neuro_tasks_sync_display", None) is not None:
        raise RuntimeError("Sync bar is already configured for this window")
    gpio, chip = None, None
    if sync_pin is not None:
        try:
            import lgpio

            chip, chip_number = open_header_gpio_chip(lgpio)
            gpio = lgpio
            result = gpio.gpio_claim_output(chip, sync_pin, 0)
            if result < 0:
                raise RuntimeError(f"gpio_claim_output returned {result}")
        except Exception as exc:
            if gpio is not None:
                gpio.gpiochip_close(chip)
            gpio, chip = None, None
            if is_raspberry_pi():
                raise RuntimeError(
                    f"Sync bar requires GPIO output on Raspberry Pi; "
                    f"could not initialize BCM pin {sync_pin}: {exc}"
                ) from exc
            if msg_logger is not None:
                msg_logger.log("WARN", f"sync_gpio_unavailable pin={sync_pin} error={exc}")
    display = None
    try:
        if gpio is not None and msg_logger is not None:
            msg_logger.log("INFO", f"sync_gpio_ready pin={sync_pin} chip={chip_number}")
        preview_callback = None
        if experimenter_preview is not None:
            experimenter_preview.configure_sync_bar(config.height, win.size, rotation_degrees)
            preview_callback = experimenter_preview.set_sync_bar_phase
        bar = SyncBar(
            win, config, rotation_degrees=rotation_degrees,
            event_logger=event_logger, message_logger=msg_logger, gpio_module=gpio, gpio_chip=chip,
            sync_pin=sync_pin, preview_callback=preview_callback,
            reset_random_on_task_flip=reset_random_on_task_flip,
        )
        display = SyncDisplay(
            win, bar, frame_duration_s, gpio_module=gpio, gpio_chip=chip,
            codeword_callback=(getattr(experimenter_preview, "set_sync_codeword", None)
                               if experimenter_preview is not None else None),
            event_driven=event_driven,
        )
        if before_start is not None:
            before_start()
        display.start_block_signal(experiment_number, block_number)
    except BaseException:
        if display is not None:
            display.close()
        elif gpio is not None:
            gpio.gpiochip_close(chip)
        raise
    win._neuro_tasks_sync_display = display
    frame_timing.set_background_presenter(display)
    return display
