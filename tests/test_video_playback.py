from collections import deque
import csv
from dataclasses import asdict
import ctypes
import importlib.util
import json
import math
from multiprocessing import shared_memory
import os
import queue
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from bin.buffered_video import (
    BufferedVideoFrameStream,
    DEFAULT_BUFFER_BYTES,
    VideoBufferUnderrun,
    _decode_worker,
    copy_ffpyplayer_rgb24,
    plan_video_chunks,
)
from bin.eye_tracking import EyeCalibration, EyeTrackerState
from bin.eye_tracking_config import EyeTrackingSettings, load_eye_tracking_settings
from bin.video_playback import (
    SharedVideoFrameBuffer,
    SharedVideoFrameReader,
    VideoPlaybackFailure,
    center_crop_bounds,
    parse_frame_rate,
    plan_video_clip,
    plan_video_refresh_cadence,
    probe_video_stream,
    resolve_video_sources,
    select_random_video_clip,
    upload_rgb_texture,
    validate_hevc_stream,
    video_duration_seconds,
)


class VideoPlaybackTests(unittest.TestCase):
    def test_abort_checker_propagates_sync_presenter_failures(self):
        failure = RuntimeError("sync GPIO write failed")
        checker = Mock(side_effect=failure)
        with self.assertRaises(RuntimeError) as raised:
            BufferedVideoFrameStream._abort_reason(checker)
        self.assertIs(raised.exception, failure)
        checker.assert_called_once_with()

    def test_video_probe_uses_container_duration_fallback(self):
        probe_result = types.SimpleNamespace(
            stdout=(
                '{"streams":[{"codec_name":"hevc","duration":"N/A"}],'
                '"format":{"duration":"12.5"}}'
            )
        )
        with (
            patch("bin.video_playback.shutil.which", return_value="/ffprobe"),
            patch(
                "bin.video_playback.subprocess.run",
                return_value=probe_result,
            ) as run,
        ):
            stream = probe_video_stream("clip.mp4")

        self.assertEqual(stream["codec_name"], "hevc")
        self.assertEqual(stream["duration"], "12.5")
        self.assertEqual(run.call_args.args[0][0], "/ffprobe")

    def test_video_probe_with_deadline_uses_bounded_subprocess_for_network_path(self):
        with patch.object(Path, "is_file", side_effect=AssertionError("network stat on task thread")):
            source, = resolve_video_sources({"example": ["/mnt/data/demo.mp4", 10, 20]})
        timeout = subprocess.TimeoutExpired("ffprobe", 0.5)
        with patch("bin.video_playback.run_command_bounded", side_effect=timeout) as run:
            self.assertEqual(probe_video_stream(source.path, timeout_s=0.5), {})
        self.assertEqual(run.call_args.args[0][-1], "/mnt/data/demo.mp4")
        self.assertEqual(run.call_args.kwargs, {"check": True, "timeout_s": 0.5})

    def test_texture_upload_resets_client_unpack_state_and_unbinds_pbo(self):
        fake_gl = types.SimpleNamespace(
            GLubyte=ctypes.c_ubyte,
            GL_NO_ERROR=0,
            GL_PIXEL_UNPACK_BUFFER=1,
            GL_UNPACK_ALIGNMENT=2,
            GL_UNPACK_ROW_LENGTH=3,
            GL_UNPACK_SKIP_ROWS=4,
            GL_UNPACK_SKIP_PIXELS=5,
            GL_UNPACK_IMAGE_HEIGHT=6,
            GL_UNPACK_SKIP_IMAGES=7,
            GL_UNPACK_SWAP_BYTES=8,
            GL_UNPACK_LSB_FIRST=9,
            GL_TEXTURE0=10,
            GL_TEXTURE_2D=11,
            GL_RGB=12,
            GL_UNSIGNED_BYTE=13,
            glGetError=Mock(return_value=0),
            glBindBuffer=Mock(),
            glPixelStorei=Mock(),
            glActiveTexture=Mock(),
            glBindTexture=Mock(),
            glTexSubImage2D=Mock(),
        )
        pyglet = types.ModuleType("pyglet")
        pyglet.gl = fake_gl
        rgb = np.zeros((2, 4, 3), dtype=np.uint8)

        with patch.dict(sys.modules, {"pyglet": pyglet}):
            upload_rgb_texture(types.SimpleNamespace(_texID=99), rgb)

        fake_gl.glBindBuffer.assert_called_once_with(
            fake_gl.GL_PIXEL_UNPACK_BUFFER,
            0,
        )
        self.assertIn(
            ((fake_gl.GL_UNPACK_ALIGNMENT, 1), {}),
            [(call.args, call.kwargs) for call in fake_gl.glPixelStorei.call_args_list],
        )
        self.assertIn(
            ((fake_gl.GL_UNPACK_ROW_LENGTH, 0), {}),
            [(call.args, call.kwargs) for call in fake_gl.glPixelStorei.call_args_list],
        )
        fake_gl.glTexSubImage2D.assert_called_once()

    @staticmethod
    def _make_buffered_stream_state_machine():
        frame_bytes = 2 * 1 * 3
        layout = plan_video_chunks(
            (2, 1),
            frame_count=8,
            frame_rate=8.0,
            memory_budget_bytes=3 * 2 * frame_bytes,
        )
        stream = object.__new__(BufferedVideoFrameStream)
        stream.layout = layout
        stream._started = True
        stream._closed = False
        stream._pending_chunks = deque()
        stream._current_chunk = None
        stream._current_chunk_offset = 0
        stream._next_frame_index = 0
        stream._producer_eof = False
        stream._ready_chunks = queue.Queue()
        stream._free_slots = queue.Queue(maxsize=layout.slot_count)
        stream._shm = types.SimpleNamespace(buf=bytearray(layout.total_bytes))
        stream._slot_views = tuple(
            np.ndarray(
                (
                    layout.frames_per_chunk,
                    layout.height,
                    layout.width,
                    3,
                ),
                dtype=np.uint8,
                buffer=stream._shm.buf,
                offset=slot_index * layout.slot_bytes,
            )
            for slot_index in range(layout.slot_count)
        )
        return stream

    def test_parse_frame_rate_accepts_ffprobe_fraction(self):
        self.assertAlmostEqual(parse_frame_rate("30000/1001"), 29.97002997)

    def test_hevc_main_yuv420p_is_pi5_compatible(self):
        validate_hevc_stream(
            "clip.mp4",
            {
                "codec_name": "hevc",
                "profile": "Main",
                "pix_fmt": "yuv420p",
                "width": 720,
                "height": 1280,
                "avg_frame_rate": "30/1",
            },
            require_pi5_compatible=True,
        )

    def test_non_hevc_video_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "required hevc/H.265"):
            validate_hevc_stream(
                "clip.mp4",
                {
                    "codec_name": "h264",
                    "profile": "High",
                    "pix_fmt": "yuv420p",
                    "width": 720,
                    "height": 1280,
                    "avg_frame_rate": "30/1",
                },
            )

    def test_fixed_clip_uses_frame_timebase_and_first_frame_origin(self):
        clip = plan_video_clip({"duration": 20, "start_time": 1.5}, 2, start_time_s=3.09, frame_rate=24)
        self.assertEqual(clip.start_frame, 74)
        self.assertEqual(clip.frame_count, 48)
        self.assertAlmostEqual(clip.start_s, 1.5 + 74 / 24)
        self.assertAlmostEqual(clip.end_s, clip.start_s + 2)
        self.assertEqual(plan_video_clip({"duration": 20}, 2, start_time_s=18).end_s, 20)
        for start in (-1, float("nan"), 18.01):
            with self.subTest(start=start), self.assertRaises(ValueError):
                plan_video_clip({"duration": 20}, 2, start_time_s=start)

    def test_random_clip_is_frame_aligned_and_within_source(self):
        stream = {
            "duration": "120.0",
            "avg_frame_rate": "30/1",
        }
        clip = select_random_video_clip(
            stream,
            10.0,
            rng=random.Random(17),
        )

        self.assertEqual(clip.duration_s, 10.0)
        self.assertEqual(clip.source_time_origin_s, 0.0)
        self.assertGreaterEqual(clip.start_s, 0.0)
        self.assertLessEqual(clip.end_s, 120.0)
        self.assertAlmostEqual(clip.end_s - clip.start_s, 10.0)
        self.assertAlmostEqual(
            (clip.start_s - clip.source_time_origin_s) * 30.0,
            clip.start_frame,
        )
        self.assertEqual(clip.frame_count, 300)
        self.assertEqual(clip.frame_rate, 30.0)

    def test_random_clip_preserves_nonzero_source_time_origin(self):
        rng = Mock()
        rng.randint.return_value = 3

        clip = select_random_video_clip(
            {
                "duration": "10.0",
                "start_time": "4.25",
                "avg_frame_rate": "2/1",
            },
            2.0,
            rng=rng,
            frame_rate=2.0,
        )

        rng.randint.assert_called_once_with(0, 16)
        self.assertEqual(clip.source_time_origin_s, 4.25)
        self.assertEqual(clip.start_frame, 3)
        self.assertEqual(clip.start_s, 5.75)
        self.assertEqual(clip.end_s, 7.75)
        self.assertEqual(clip.duration_s, 2.0)

    def test_bounded_clips_align_inward_on_the_source_frame_grid(self):
        stream = {"duration": 10, "start_time": 1.25}
        bounds = (0.001, 4.999)
        for start_frame in (1, 71):
            rng = Mock()
            rng.randint.return_value = start_frame
            clip = select_random_video_clip(stream, 2.01, rng=rng, frame_rate=24, bounds_s=bounds)
            rng.randint.assert_called_once_with(1, 71)
            self.assertGreaterEqual(clip.start_s - 1.25, bounds[0])
            self.assertLessEqual(clip.end_s - 1.25, bounds[1])

        for start in (0.001, 2.999):
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, "Frame-aligned reference"):
                plan_video_clip(stream, 2, start_time_s=start, frame_rate=24, bounds_s=bounds)
        exact = plan_video_clip(stream, 2, start_time_s=2, frame_rate=24, bounds_s=(2, 4))
        self.assertEqual((exact.start_s, exact.end_s), (3.25, 5.25))

    def test_configured_frame_rate_is_authoritative_for_clip_selection(self):
        clip = select_random_video_clip(
            {"duration": "10.0", "avg_frame_rate": "24000/1001"},
            0.11,
            rng=random.Random(4),
            frame_rate=30.0,
        )

        self.assertEqual(clip.frame_count, 3)
        self.assertAlmostEqual(clip.duration_s, 0.1)
        self.assertAlmostEqual(clip.start_s * 30.0, clip.start_frame)
        self.assertAlmostEqual(clip.requested_duration_s, 0.11)

    def test_chunk_plan_buffers_a_small_clip_in_one_slot(self):
        layout = plan_video_chunks(
            (4, 3),
            frame_count=5,
            frame_rate=30.0,
            memory_budget_bytes=5 * 4 * 3 * 3,
        )

        self.assertEqual(layout.frame_bytes, 4 * 3 * 3)
        self.assertEqual(layout.frames_per_chunk, 5)
        self.assertEqual(layout.slot_count, 1)
        self.assertEqual(layout.slot_bytes, 5 * 4 * 3 * 3)
        self.assertEqual(layout.total_bytes, layout.slot_bytes)
        self.assertEqual(layout.total_chunks, 1)
        self.assertEqual(layout.preload_chunks, 1)

    def test_chunk_plan_uses_bounded_three_slot_ring_for_large_clip(self):
        frame_bytes = 4 * 3 * 3
        layout = plan_video_chunks(
            (4, 3),
            frame_count=100,
            frame_rate=10.0,
            memory_budget_bytes=3 * 4 * frame_bytes,
        )

        self.assertEqual(layout.frames_per_chunk, 3)
        self.assertEqual(layout.slot_count, 3)
        self.assertEqual(layout.slot_bytes, 3 * frame_bytes)
        self.assertEqual(layout.total_bytes, 3 * 3 * frame_bytes)
        self.assertEqual(layout.total_chunks, 34)
        self.assertEqual(layout.preload_chunks, 2)

    def test_chunk_plan_streams_long_clip_even_when_it_fits_memory(self):
        frame_bytes = 4 * 3 * 3
        layout = plan_video_chunks(
            (4, 3),
            frame_count=60,
            frame_rate=30.0,
            memory_budget_bytes=60 * frame_bytes,
        )

        self.assertEqual(layout.frames_per_chunk, 8)
        self.assertEqual(layout.slot_count, 3)
        self.assertEqual(layout.preload_chunks, 2)
        self.assertEqual(layout.total_bytes, 24 * frame_bytes)

    def test_random_clip_rejects_source_shorter_than_requested_clip(self):
        with self.assertRaisesRegex(ValueError, "exceeds source duration"):
            select_random_video_clip(
                {"duration": "4.0", "avg_frame_rate": "30/1"},
                5.0,
            )

    def test_video_duration_rejects_nonfinite_metadata(self):
        self.assertEqual(video_duration_seconds({"duration": "nan"}), 0.0)

    def test_copy_ffpyplayer_rgb24_removes_row_padding(self):
        width, height = 2, 2
        line_size = 8
        padded_rows = bytearray(
            [
                1,
                2,
                3,
                4,
                5,
                6,
                250,
                251,
                7,
                8,
                9,
                10,
                11,
                12,
                252,
                253,
            ]
        )

        class FakeImage:
            @staticmethod
            def get_pixel_format():
                return "rgb24"

            @staticmethod
            def get_size():
                return width, height

            @staticmethod
            def get_linesizes(*, keep_align):
                self.assertTrue(keep_align)
                return (line_size,)

            @staticmethod
            def to_memoryview(*, keep_align):
                self.assertTrue(keep_align)
                return (types.SimpleNamespace(memview=memoryview(padded_rows)),)

        target = np.empty((height, width, 3), dtype=np.uint8)
        copy_ffpyplayer_rgb24(FakeImage(), target)

        np.testing.assert_array_equal(
            target,
            np.array(
                [
                    [[1, 2, 3], [4, 5, 6]],
                    [[7, 8, 9], [10, 11, 12]],
                ],
                dtype=np.uint8,
            ),
        )

    def test_decode_worker_seeks_before_consuming_and_discards_stale_pts(self):
        self._exercise_decode_worker((0, 0, 2, 2), "crop=2:2:0:0")

    def test_odd_rgb_copy_removes_only_explicit_even_padding(self):
        for width, height in ((175, 175), (175, 150), (150, 175), (150, 150)):
            with self.subTest(size=(width, height)):
                decoded_width, decoded_height = width + width % 2, height + height % 2
                row_stride = decoded_width * 3 + 8
                pixels = np.full((decoded_height, row_stride), 255, dtype=np.uint8)
                expected = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
                pixels[:height, :width * 3] = expected.reshape(height, width * 3)
                image = Mock()
                image.get_pixel_format.return_value = "rgb24"
                image.get_size.return_value = (decoded_width, decoded_height)
                image.get_linesizes.return_value = (row_stride,)
                image.to_memoryview.return_value = (memoryview(pixels),)
                target = np.empty_like(expected)
                copy_ffpyplayer_rgb24(image, target, padded_to_even=True)
                np.testing.assert_array_equal(target, expected)
                for wrong_size in ((width - 1, height - 1), (decoded_width + 2, decoded_height)):
                    image.get_size.return_value = wrong_size
                    with self.assertRaisesRegex(RuntimeError, "frame size"):
                        copy_ffpyplayer_rgb24(image, target, padded_to_even=True)

    @unittest.skipUnless(
        shutil.which("ffmpeg") and importlib.util.find_spec("ffpyplayer"),
        "requires ffmpeg and ffpyplayer for real decoder regression",
    )
    def test_real_decoder_preserves_requested_odd_and_even_frame_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.mp4"
            subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24",
                "-t", "1", "-c:v", "mpeg4", "-pix_fmt", "yuv420p", str(source),
            ], check=True, capture_output=True, timeout=20)
            for width, height, start in (
                (175, 175, 0.25), (175, 150, 0.25), (150, 175, 0.25), (150, 150, 0.25), (240, 240, 0),
            ):
                with self.subTest(size=(width, height), start=start):
                    stream = BufferedVideoFrameStream(
                        video_path=source, source_size=(320, 240), crop_bounds=(40, 0, 280, 240),
                        output_size=(width, height), clip_start_s=start, frame_count=3,
                        frame_rate=24, seek_timeout_s=10, memory_budget_bytes=3 * width * height * 3,
                    )
                    try:
                        stream.wait_until_ready()
                        for index in range(3):
                            frame = stream.next_frame()
                            self.assertIsNotNone(frame)
                            self.assertAlmostEqual(frame.source_pts_s, start + index / 24)
                            self.assertEqual(frame.rgb.shape, (height, width, 3))
                            self.assertTrue(frame.rgb.flags.c_contiguous)
                            self.assertGreater(int(frame.rgb.max()), 0)
                        self.assertIsNone(stream.next_frame())
                    finally:
                        stream.close()

    def test_decode_worker_scales_calibration_frames_before_shared_memory(self):
        self._exercise_decode_worker((0, 0, 4, 4), "crop=4:4:0:0,scale=2:2")

    def _exercise_decode_worker(self, crop_bounds, expected_filter):
        layout = plan_video_chunks(
            (2, 2),
            frame_count=3,
            frame_rate=2.0,
            memory_budget_bytes=3 * 2 * 2 * 3,
        )

        class FakeImage:
            def __init__(self, value):
                self._pixels = bytearray([value] * (2 * 2 * 3))

            @staticmethod
            def get_pixel_format():
                return "rgb24"

            @staticmethod
            def get_size():
                return (2, 2)

            @staticmethod
            def get_linesizes(*, keep_align):
                return (6,)

            def to_memoryview(self, *, keep_align):
                return (
                    types.SimpleNamespace(memview=memoryview(self._pixels)),
                )

        player_calls = []
        decoded_frames = deque(
            [
                ("stale", FakeImage(99), 10.5),
                ("target", FakeImage(10), 10.0),
                ("repeated_target", FakeImage(10), 10.0),
                ("next", FakeImage(20), 10.5),
                ("last", FakeImage(30), 11.0),
            ]
        )

        class FakeMediaPlayer:
            def __init__(self):
                self.metadata_calls = 0
                self.seek_args = None

            def get_metadata(self):
                player_calls.append("metadata")
                self.metadata_calls += 1
                return {
                    "src_vid_size": (
                        (0, 0) if self.metadata_calls == 1 else (2, 2)
                    )
                }

            def seek(self, *args, **kwargs):
                player_calls.append("seek")
                self.seek_args = (args, kwargs)

            def get_frame(self):
                label, image, pts = decoded_frames.popleft()
                player_calls.append(f"frame:{label}")
                return (image, pts), 0.0

            def close_player(self):
                player_calls.append("close")

        player = FakeMediaPlayer()
        media_player_factory = Mock(return_value=player)
        fake_player_module = types.ModuleType("ffpyplayer.player")
        fake_player_module.MediaPlayer = media_player_factory
        fake_ffpyplayer = types.ModuleType("ffpyplayer")
        fake_ffpyplayer.__path__ = []
        fake_ffpyplayer.player = fake_player_module

        owner = shared_memory.SharedMemory(
            create=True,
            size=layout.total_bytes,
        )
        free_slots = queue.Queue()
        for slot_index in range(layout.slot_count):
            free_slots.put(slot_index)
        ready_chunks = queue.Queue()
        try:
            with (
                patch.dict(
                    sys.modules,
                    {
                        "ffpyplayer": fake_ffpyplayer,
                        "ffpyplayer.player": fake_player_module,
                    },
                ),
                patch("bin.buffered_video.time.sleep") as sleep,
            ):
                _decode_worker(
                    video_path="unused.mp4",
                    shared_memory_name=owner.name,
                    layout=layout,
                    crop_bounds=crop_bounds,
                    clip_start_s=10.0,
                    seek_timeout_s=1.0,
                    free_slots=free_slots,
                    ready_chunks=ready_chunks,
                    stop_event=threading.Event(),
                )

            messages = []
            while not ready_chunks.empty():
                messages.append(ready_chunks.get_nowait())

            self.assertEqual(
                player_calls,
                [
                    "metadata",
                    "metadata",
                    "seek",
                    "frame:stale",
                    "frame:target",
                    "frame:repeated_target",
                    "frame:next",
                    "frame:last",
                    "close",
                ],
            )
            sleep.assert_called_once_with(0.002)
            self.assertEqual(
                player.seek_args,
                (
                    (10.0,),
                    {
                        "relative": False,
                        "seek_by_bytes": False,
                        "accurate": True,
                    },
                ),
            )
            player_options = media_player_factory.call_args.kwargs["ff_opts"]
            self.assertEqual(
                player_options["vf"],
                [expected_filter],
            )
            self.assertEqual(
                messages,
                [
                    (
                        "info",
                        {
                            "video_filter": expected_filter,
                            "pixel_format": "rgb24",
                        },
                    ),
                    ("chunk", 0, 0, 1, (10.0,)),
                    ("chunk", 1, 1, 1, (10.5,)),
                    ("chunk", 2, 2, 1, (11.0,)),
                    ("eof", 3),
                ],
            )

            shared_frames = np.ndarray(
                (3, 2, 2, 3),
                dtype=np.uint8,
                buffer=owner.buf,
            )
            self.assertEqual(
                [int(frame[0, 0, 0]) for frame in shared_frames],
                [10, 20, 30],
            )
        finally:
            owner.close()
            owner.unlink()

    def test_buffered_stream_crosses_ready_chunk_boundary_without_waiting(self):
        stream = self._make_buffered_stream_state_machine()
        stream._process_message(("chunk", 0, 0, 2, (10.0, 10.5)))
        stream._ready_chunks.put_nowait(
            ("chunk", 1, 2, 2, (11.0, 11.5))
        )
        stream._receive_message = Mock(
            side_effect=AssertionError("presentation must not wait for a chunk")
        )

        shared_slots = np.ndarray(
            (
                stream.layout.slot_count,
                stream.layout.frames_per_chunk,
                stream.layout.height,
                stream.layout.width,
                3,
            ),
            dtype=np.uint8,
            buffer=stream._shm.buf,
        )
        shared_slots[0].fill(10)
        shared_slots[1].fill(20)

        first = stream.next_frame()
        second = stream.next_frame()
        third = stream.next_frame()

        self.assertEqual(
            [first.frame_index, second.frame_index, third.frame_index],
            [0, 1, 2],
        )
        self.assertEqual(third.source_pts_s, 11.0)
        np.testing.assert_array_equal(
            third.rgb,
            np.full((1, 2, 3), 20, dtype=np.uint8),
        )
        self.assertEqual(stream._free_slots.get_nowait(), 0)
        stream._receive_message.assert_not_called()

    def test_buffered_stream_raises_immediate_underrun_at_chunk_boundary(self):
        stream = self._make_buffered_stream_state_machine()
        stream._process_message(("chunk", 0, 0, 2, (10.0, 10.5)))
        stream._receive_message = Mock(
            side_effect=AssertionError("presentation must not wait for a chunk")
        )

        self.assertEqual(stream.next_frame().frame_index, 0)
        self.assertEqual(stream.next_frame().frame_index, 1)
        with self.assertRaisesRegex(
            VideoBufferUnderrun,
            "prepared frame 2 was unavailable",
        ):
            stream.next_frame()

        self.assertEqual(stream._free_slots.get_nowait(), 0)
        stream._receive_message.assert_not_called()

    def test_buffered_stream_rejects_invalid_chunk_slot(self):
        stream = self._make_buffered_stream_state_machine()

        with self.assertRaisesRegex(RuntimeError, "invalid slot 3"):
            stream._process_message(
                ("chunk", stream.layout.slot_count, 0, 2, (10.0, 10.5))
            )

        self.assertFalse(stream._pending_chunks)

    def test_buffered_stream_rejects_inconsistent_chunk_metadata(self):
        stream = self._make_buffered_stream_state_machine()

        with self.assertRaisesRegex(RuntimeError, "metadata is inconsistent"):
            stream._process_message(("chunk", 0, 0, 2, (10.0,)))

        self.assertFalse(stream._pending_chunks)

    def test_buffered_stream_rejects_noncontiguous_next_chunk(self):
        stream = self._make_buffered_stream_state_machine()
        stream._process_message(("chunk", 0, 1, 2, (10.0, 10.5)))

        with self.assertRaisesRegex(
            RuntimeError,
            "non-contiguous prepared chunk starts at 1; expected 0",
        ):
            stream.next_frame()

    def test_shared_frame_buffer_publishes_latest_rgb_without_decoding(self):
        width, height = 4, 3
        source = np.arange(width * height * 3, dtype=np.uint8).reshape(
            height,
            width,
            3,
        )
        shared = SharedVideoFrameBuffer(source.nbytes)
        reader = SharedVideoFrameReader(shared.name, source.nbytes)
        try:
            sequence = shared.publish_rgb(
                source,
                source_frame_index=17,
                source_media_time_s=12.5,
                main_display_flip_perf_s=345.25,
                trial_num=8,
            )
            frame = reader.read_latest(0)

            self.assertEqual(shared.descriptor()["slot_count"], 4)
            self.assertEqual(frame.sequence, sequence)
            self.assertEqual(frame.source_frame_index, 17)
            self.assertEqual(frame.source_media_time_s, 12.5)
            self.assertEqual(frame.main_display_flip_perf_s, 345.25)
            self.assertEqual(frame.trial_num, 8)
            self.assertEqual(frame.rgb.shape, (height, width, 3))
            np.testing.assert_array_equal(frame.rgb, source)
            self.assertIsNone(reader.read_latest(sequence))
        finally:
            reader.close()
            shared.close()

    def test_shared_frame_ring_skips_to_latest_after_slot_rollover(self):
        width, height = 2, 2
        frame_bytes = width * height * 3
        shared = SharedVideoFrameBuffer(frame_bytes)
        reader = SharedVideoFrameReader(
            shared.name,
            frame_bytes,
            slot_count=shared.slot_count,
        )
        try:
            for frame_index in range(1, 8):
                source = np.full(
                    (height, width, 3),
                    frame_index,
                    dtype=np.uint8,
                )
                shared.publish_rgb(
                    source,
                    source_frame_index=frame_index,
                    source_media_time_s=frame_index / 30.0,
                    main_display_flip_perf_s=100.0 + frame_index / 60.0,
                    trial_num=3,
                )

            frame = reader.read_latest(0)

            self.assertEqual(frame.sequence, 7)
            self.assertEqual(frame.source_frame_index, 7)
            self.assertEqual(frame.trial_num, 3)
            np.testing.assert_array_equal(
                frame.rgb,
                np.full((height, width, 3), 7, dtype=np.uint8),
            )
        finally:
            reader.close()
            shared.close()

    def test_center_crop_bounds_match_target_aspect(self):
        self.assertEqual(
            center_crop_bounds((1920, 1080), (1080, 1920)),
            (656, 0, 1264, 1080),
        )
        self.assertEqual(
            center_crop_bounds((1080, 1920), (1920, 1080)),
            (0, 656, 1080, 1264),
        )

    def test_source_boundary_presenter_recovers_one_adjacent_vbl_miss(self):
        self._exercise_source_boundary_presenter()

    def test_fatal_decoder_error_preserves_realized_frame_and_clear(self):
        self._exercise_source_boundary_presenter(decoder_failure=True)

    def _exercise_source_boundary_presenter(self, *, decoder_failure=False):
        video_utils = self._load_utils_without_psychopy_runtime()

        class FakeClock:
            def __init__(self):
                self.anchor_s = 100.0
                self.now_s = self.anchor_s

            def perf_counter(self):
                return self.now_s

            def sleep(self, duration_s):
                self.now_s += float(duration_s)

        class FakeWindow:
            def __init__(self, clock):
                self.clock = clock
                self.size = (2, 2)
                self.flip_count = 0
                self.refresh_index = 0
                self.recordFrameIntervals = False
                self.refreshThreshold = 0.1
                self.nDroppedFrames = 0
                self._flip_callbacks = []

            def callOnFlip(self, callback, *args, **kwargs):
                self._flip_callbacks.append((callback, args, kwargs))

            def flip(self):
                self.flip_count += 1
                earliest_refresh = math.ceil(
                    (self.clock.now_s - self.clock.anchor_s) * 60.0
                    - 1e-9
                )
                self.refresh_index = max(
                    self.refresh_index + 1,
                    earliest_refresh,
                )
                # Delay source frame 1 by one VBL. The absolute schedule must
                # recover on frame 2 without skipping either source frame.
                if self.flip_count == 4:
                    self.refresh_index += 1
                self.clock.now_s = (
                    self.clock.anchor_s + self.refresh_index / 60.0
                )
                callbacks, self._flip_callbacks = self._flip_callbacks, []
                for callback, args, kwargs in callbacks:
                    callback(*args, **kwargs)
                return self.flip_count

        clock = FakeClock()
        win = FakeWindow(clock)
        frames = [
            types.SimpleNamespace(
                frame_index=frame_index,
                source_pts_s=frame_index / 24.0,
                rgb=np.full((2, 2, 3), frame_index, dtype=np.uint8),
            )
            for frame_index in range(3)
        ]
        frame_stream = types.SimpleNamespace(
            layout=types.SimpleNamespace(
                slot_count=1,
                frames_per_chunk=3,
                preload_chunks=1,
                total_bytes=sum(frame.rgb.nbytes for frame in frames),
            ),
            startup_wait_s=0.0,
            wait_until_ready=Mock(),
            next_frame=Mock(side_effect=([frames[0], RuntimeError("decode failed")] if decoder_failure else frames)),
            close=Mock(),
        )
        stimulus = types.SimpleNamespace(current_frame=None)
        drawn_frames = []
        stimulus.draw = Mock(
            side_effect=lambda: drawn_frames.append(stimulus.current_frame)
        )
        uploaded_frames = []

        def record_upload(target_stimulus, rgb):
            frame_index = int(rgb[0, 0, 0])
            self.assertIs(target_stimulus, stimulus)
            target_stimulus.current_frame = frame_index
            uploaded_frames.append(frame_index)

        frame_publisher = Mock()
        event_logger = Mock()
        message_logger = Mock()
        onset_callback = Mock()
        background = Mock()
        # Deliberately reproduce a noisy measured rate while the fake panel's
        # actual VBLs remain 60 Hz. Absolute source-time targets must not drift
        # when this estimate is slightly wrong.
        measured_refresh_rate = 60.342108

        with (
            patch.object(
                video_utils,
                "BufferedVideoFrameStream",
                return_value=frame_stream,
            ),
            patch(
                "bin.image_stim.make_image_stim",
                return_value=stimulus,
            ) as image_stim,
            patch.object(
                video_utils,
                "upload_rgb_texture",
                side_effect=record_upload,
            ) as upload_texture,
            patch.object(
                video_utils.time,
                "perf_counter",
                side_effect=clock.perf_counter,
            ),
            patch.object(video_utils.time, "perf_counter_ns",
                         side_effect=lambda: round(clock.perf_counter() * 1_000_000_000)),
            patch.object(
                video_utils.time,
                "sleep",
                side_effect=clock.sleep,
            ) as sleep,
            patch.object(
                video_utils,
                "query_glx_swap_interval",
                return_value=(1, "GLX_EXT_swap_control"),
            ),
            patch.object(
                video_utils,
                "query_glx_sync_values",
                side_effect=[
                    (
                        {"ust": 100_000_000, "msc": 100, "sbc": 10},
                        "GLX_OML_sync_control",
                    ),
                    (
                        {"ust": 100_133_333, "msc": 108, "sbc": 13},
                        "GLX_OML_sync_control",
                    ),
                ],
            ),
        ):
            playback_args = dict(
                win=win,
                video_path="unused.mp4",
                logger=event_logger,
                msg_logger=message_logger,
                bg_rect=background,
                allow_escape=False,
                stream_info={
                    "duration": "1.0",
                    "start_time": "0.0",
                    "width": 2,
                    "height": 2,
                },
                frame_publisher=frame_publisher,
                frame_publish_interval_s=0.0,
                clip_start_s=0.0,
                clip_duration_s=0.125,
                requested_clip_duration_s=0.125,
                video_frame_rate=24.0,
                video_frame_count=3,
                display_refresh_rate=measured_refresh_rate,
                native_target_size=(2, 2),
                video_onset_callback=onset_callback,
            )
            if decoder_failure:
                with self.assertRaisesRegex(VideoPlaybackFailure, "decode failed") as failure:
                    video_utils.play_video_fill_screen(**playback_args)
                result = failure.exception.playback_info
                self.assertTrue(result["aborted"])
                self.assertEqual(result["frames_presented"], 1)
                self.assertEqual(result["timing_validation_status"], "FAIL")
                self.assertEqual(len(result["frame_timing_records"]), 1)
                self.assertGreater(result["frame_timing_records"][0]["realized_hold_s"], 0)
                self.assertEqual(
                    [call.kwargs["event"] for call in event_logger.log_frame_flip.call_args_list],
                    ["video_clip_start", "video_clip_end"],
                )
                return
            result = video_utils.play_video_fill_screen(**playback_args)

        self.assertEqual(frame_stream.next_frame.call_count, 3)
        self.assertEqual(upload_texture.call_count, 4)
        self.assertEqual(uploaded_frames, [0, 0, 1, 2])
        self.assertEqual(drawn_frames, [0, 0, 0, 1, 2])
        self.assertEqual(stimulus.draw.call_count, 5)
        self.assertEqual(win.flip_count, 6)
        image_stim.assert_called_once()
        self.assertEqual(sleep.call_count, 3)
        # Opaque aspect-cover video does not redraw the hidden full-screen
        # background; it is drawn only for the final clear/offset flip.
        background.draw.assert_called_once_with()
        frame_stream.close.assert_called_once()

        flip_time = lambda flip_index: clock.anchor_s + flip_index / 60.0
        self.assertEqual(result["start_flip_psychopy_s"], 3)
        self.assertAlmostEqual(result["start_flip_perf_s"], flip_time(3))
        self.assertAlmostEqual(result["last_frame_on_perf_s"], flip_time(8))
        self.assertNotIn("final_repeat_flip_perf_s", result)
        self.assertAlmostEqual(result["clip_offset_perf_s"], flip_time(11))
        self.assertAlmostEqual(result["displayed_duration_s"], 8.0 / 60.0)
        self.assertAlmostEqual(
            result["clear_flip_submitted_perf_s"],
            flip_time(3)
            + 3.0 / 24.0
            - 0.49 / measured_refresh_rate,
        )
        self.assertAlmostEqual(
            result["end_requested_perf_s"],
            flip_time(3)
            + 3.0 / 24.0
            - 0.49 / measured_refresh_rate,
        )
        self.assertAlmostEqual(
            result["requested_end_perf_s"],
            flip_time(3) + 3.0 / 24.0,
        )
        self.assertEqual(result["frames_presented"], 3)
        self.assertEqual(result["source_frame_holds_completed"], 3)
        self.assertEqual(result["display_refreshes_presented"], 8)
        self.assertEqual(result["display_warmup_flips"], 2)
        self.assertEqual(result["dropped_frames"], 0)
        self.assertEqual(result["late_frame_count"], 1)
        self.assertEqual(result["timing_validation_status"], "WARN")
        self.assertEqual(result["main_vblank_validation_status"], "PASS")
        self.assertEqual(result["glx_swap_interval"], 1)
        self.assertEqual(result["main_vblank_delta_msc"], 8)
        self.assertEqual(result["main_vblank_expected_delta_msc"], 8)
        self.assertEqual(result["main_vblank_delta_sbc"], 3)
        self.assertEqual(result["main_vblank_expected_delta_sbc"], 3)
        self.assertTrue(result["source_pts_contiguous"])
        self.assertEqual(len(result["frame_timing_records"]), 3)
        self.assertEqual(
            result["realized_refresh_hold_histogram"],
            {4: 1, 1: 1, 3: 1},
        )
        onset_callback.assert_called_once_with(flip_time(3))
        warning_messages = [
            call.args[1]
            for call in message_logger.log.call_args_list
            if call.args[0] == "WARN"
        ]
        self.assertTrue(
            any(
                "video_frame_boundary_missed" in message
                and "action=continue_absolute_schedule" in message
                for message in warning_messages
            )
        )
        validation_messages = [
            call.args[1]
            for call in message_logger.log.call_args_list
            if "video_frame_validation" in call.args[1]
        ]
        self.assertEqual(len(validation_messages), 1)
        self.assertIn("status=WARN", validation_messages[0])
        self.assertIn("source_pts_contiguous=1", validation_messages[0])
        self.assertIn("cadence_mismatches=2", validation_messages[0])
        vblank_messages = [
            call.args[1]
            for call in message_logger.log.call_args_list
            if "video_main_vblank_validation" in call.args[1]
        ]
        self.assertEqual(len(vblank_messages), 1)
        self.assertIn("status=PASS", vblank_messages[0])
        self.assertIn("delta_msc=8 expected_delta_msc=8", vblank_messages[0])
        self.assertIn("delta_sbc=3 expected_delta_sbc=3", vblank_messages[0])

        self.assertEqual(frame_publisher.publish_rgb.call_count, 3)
        publish_calls = frame_publisher.publish_rgb.call_args_list
        self.assertEqual(
            [call.kwargs["source_frame_index"] for call in publish_calls],
            [0, 1, 2],
        )
        self.assertEqual(
            [
                call.kwargs["main_display_flip_perf_s"]
                for call in publish_calls
            ],
            [round(flip_time(i) * 1_000_000_000) / 1_000_000_000 for i in (3, 7, 8)],
        )

        end_flip_call = next(
            call
            for call in event_logger.log_frame_flip.call_args_list
            if call.kwargs["event"] == "video_clip_end"
        )
        self.assertAlmostEqual(
            end_flip_call.kwargs["requested_timestamp_perf_ns"] / 1_000_000_000,
            flip_time(3)
            + 3.0 / 24.0
            - 0.49 / measured_refresh_rate,
        )
        self.assertAlmostEqual(
            end_flip_call.kwargs["timestamp_perf_ns"] / 1_000_000_000,
            flip_time(11),
        )
        self.assertEqual(result["last_frame_end_perf_ns"], end_flip_call.kwargs["timestamp_perf_ns"])
        self.assertEqual(result["start_flip_perf_ns"], round(flip_time(3) * 1_000_000_000))

    @staticmethod
    def _load_utils_without_psychopy_runtime():
        fake_psychopy = types.ModuleType("psychopy")
        fake_psychopy.visual = types.SimpleNamespace(
            Window=object,
            ImageStim=object,
            Circle=object,
            Rect=object,
            TextStim=object,
        )
        fake_psychopy.event = types.SimpleNamespace(
            Mouse=object,
            clearEvents=Mock(),
            getKeys=Mock(return_value=[]),
        )
        with patch.dict(sys.modules, {"psychopy": fake_psychopy}):
            import bin.utils as video_utils

        return video_utils

    def test_refresh_cadence_is_uniform_for_exact_rate_multiple(self):
        cadence = plan_video_refresh_cadence(4, 30.0, 60.0)

        self.assertEqual(cadence.frame_refresh_counts, (2, 2, 2, 2))
        self.assertEqual(cadence.refresh_boundaries, (0, 2, 4, 6, 8))
        self.assertEqual(cadence.refresh_count_histogram, ((2, 4),))
        self.assertEqual(cadence.total_refreshes, 8)
        self.assertEqual(cadence.final_phase_error_s, 0.0)

    def test_timing_validation_passes_correct_three_two_pulldown(self):
        video_utils = self._load_utils_without_psychopy_runtime()
        onset_s = 100.0
        records = [
            {
                "source_frame_index": frame_index,
                "source_media_time_s": frame_index / 24.0,
                "expected_source_pts_s": frame_index / 24.0,
                "flip_requested_perf_s": flip_s - 0.001,
                "actual_flip_perf_s": flip_s,
            }
            for frame_index, flip_s in enumerate(
                (onset_s, onset_s + 3.0 / 60.0, onset_s + 5.0 / 60.0)
            )
        ]

        validation = video_utils._summarize_video_frame_timing(
            records,
            clip_offset_perf_s=onset_s + 8.0 / 60.0,
            expected_frame_count=3,
            video_frame_rate=24.0,
            display_refresh_rate=60.0,
            planned_refresh_counts=(3, 2, 3),
            timing_failure_threshold_s=0.5 / 60.0 + 0.001,
            aborted=False,
            source_frames_skipped=0,
        )

        self.assertEqual(validation["status"], "PASS")
        self.assertTrue(validation["source_pts_contiguous"])
        self.assertTrue(validation["nonuniform_cadence"])
        self.assertEqual(validation["cadence_mismatch_count"], 0)
        self.assertEqual(validation["realized_hold_histogram"], {3: 2, 2: 1})

    def test_refresh_cadence_absorbs_5994_rate_without_phase_drift(self):
        cadence = plan_video_refresh_cadence(1800, 30.0, 59.94)

        self.assertEqual(cadence.refresh_count_histogram, ((1, 4), (2, 1796)))
        self.assertEqual(cadence.total_refreshes, 3596)
        self.assertEqual(min(cadence.frame_refresh_counts), 1)
        self.assertEqual(max(cadence.frame_refresh_counts), 2)
        self.assertLessEqual(
            cadence.maximum_absolute_phase_error_s,
            (0.5 / 59.94) + 1e-12,
        )
        self.assertLessEqual(
            abs(cadence.final_phase_error_s),
            (0.5 / 59.94) + 1e-12,
        )

    def test_refresh_cadence_uses_balanced_three_two_pulldown(self):
        cadence = plan_video_refresh_cadence(6, 24.0, 60.0)

        self.assertEqual(cadence.frame_refresh_counts, (3, 2, 3, 2, 3, 2))
        self.assertEqual(cadence.total_refreshes, 15)

    def test_refresh_cadence_rejects_any_zero_refresh_source_frame(self):
        with self.assertRaisesRegex(
            ValueError,
            "would receive zero physical refreshes",
        ):
            plan_video_refresh_cadence(30, 30.0, 20.0)


class PlayVideoTaskTests(unittest.TestCase):
    @staticmethod
    def _load_task_module(fake_utils, fake_screen, fake_psychopy):
        import bin as bin_package

        task_path = Path(__file__).resolve().parents[1] / "task" / "play_video.py"
        spec = importlib.util.spec_from_file_location(
            "_test_play_video_task_rotation",
            task_path,
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load task module from {task_path}")
        module = importlib.util.module_from_spec(spec)
        with (
            patch.dict(
                sys.modules,
                {
                    "psychopy": fake_psychopy,
                    "bin.utils": fake_utils,
                    "bin.screen": fake_screen,
                },
            ),
            patch.object(bin_package, "utils", fake_utils, create=True),
            patch.object(bin_package, "screen", fake_screen, create=True),
        ):
            spec.loader.exec_module(module)
        return module

    def _make_validation_harness(self, *, source_rate, monitor_rate):
        mouse = types.SimpleNamespace(
            getPressed=Mock(return_value=(False, False, False)),
            clickReset=Mock(),
        )
        fake_event = types.SimpleNamespace(
            Mouse=Mock(return_value=mouse),
            clearEvents=Mock(),
        )
        fake_psychopy = types.ModuleType("psychopy")
        fake_psychopy.event = fake_event
        fake_psychopy.logging = types.SimpleNamespace(
            CRITICAL=50,
            console=types.SimpleNamespace(setLevel=Mock()),
        )

        main_screen = types.SimpleNamespace(
            index=0,
            x=0,
            y=0,
            width=2560,
            height=1600,
            name="MAIN",
            rotation="normal",
        )
        win = types.SimpleNamespace(
            size=(2560, 1600),
            _neuro_tasks_refresh_sync_requested=True,
            close=Mock(),
        )
        fake_screen = types.ModuleType("bin.screen")
        fake_screen.ExperimenterPreview = Mock()
        fake_screen.describe_screen = lambda screen: screen.name if screen else "none"
        fake_screen.load_screen_config = Mock()
        fake_screen.oriented_size = Mock(return_value=(1600, 2560))
        fake_screen.resolve_scene_size = Mock(return_value=(2560, 1600))
        fake_screen.software_stimulus_rotation = Mock(return_value=90)

        stream = {
            "codec_name": "hevc",
            "profile": "Main",
            "pix_fmt": "yuv420p",
            "width": 1920,
            "height": 1080,
            "duration": "60.0",
            "avg_frame_rate": source_rate,
        }
        fake_utils = types.ModuleType("bin.utils")
        fake_utils.setup_task_window = Mock(
            return_value=(win, main_screen, None)
        )
        fake_utils.make_bg_rect = Mock(return_value=object())
        fake_utils.configure_sync_bar = Mock()
        fake_utils.service_sync_bar = Mock()
        fake_utils.finish_block_sync = Mock()
        fake_utils.resolve_frame_rate = Mock(
            return_value=(float(monitor_rate), 1.0 / float(monitor_rate))
        )
        fake_utils.play_video_fill_screen = Mock()
        fake_utils.verify_task_window_vblank = Mock(
            return_value=types.SimpleNamespace(
                primary_verification_detail="test main output confirmed",
                primary_lease=types.SimpleNamespace(changed=False),
                refresh_sync_requested=True,
                swap_interval=1,
                swap_interval_detail="test swap interval",
            )
        )
        fake_utils.close_task_window = Mock(return_value="test restore")

        module = self._load_task_module(
            fake_utils,
            fake_screen,
            fake_psychopy,
        )
        module.probe_video_stream = Mock(return_value=stream)
        messages = []
        session_logs = types.SimpleNamespace(
            event_logger=types.SimpleNamespace(
                task_time_ns=lambda timestamp=None, timestamp_perf_ns=None: timestamp_perf_ns if timestamp_perf_ns is not None else timestamp
            ),
            message_logger=types.SimpleNamespace(
                log=Mock(side_effect=lambda level, message, **kwargs: messages.append((level, message)))
            ),
            behavior_logger=types.SimpleNamespace(writerow=Mock()),
            session_dir=Path("test-session"),
            set_eye_tracking_screen=Mock(),
            flush=Mock(),
            close=Mock(),
        )
        module.SessionLogBundle = Mock(return_value=session_logs)
        module.build_main_and_worker_affinity_plan = Mock(
            return_value={
                "supported": False,
                "reason": "test",
                "current_affinity": None,
                "main_cpu_affinity": None,
                "worker_cpu_affinity": None,
            }
        )
        return module, fake_utils, messages

    def test_run_task_rejects_source_frame_rate_mismatch_before_window(self):
        module, fake_utils, _ = self._make_validation_harness(
            source_rate="24000/1001",
            monitor_rate=60.0,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = Path(tmpdir) / "clip.mp4"
            video_path.touch()
            with self.assertRaisesRegex(
                ValueError,
                "does not match configured frame_rate 30.000000",
            ):
                module.run_task(
                    video_files=[str(video_path)],
                    clip_duration_seconds=2.0,
                    output_dir=tmpdir,
                    num_clips=1,
                    frame_rate=30.0,
                )

        fake_utils.setup_task_window.assert_not_called()
        fake_utils.play_video_fill_screen.assert_not_called()

    def test_eye_tracking_session_starts_before_display_and_closes_on_setup_failure(self):
        module, fake_utils, _ = self._make_validation_harness(
            source_rate="30/1", monitor_rate=60.0,
        )
        settings = object()

        def setup(*args, **kwargs):
            module.SessionLogBundle.assert_called_once()
            self.assertIs(module.SessionLogBundle.call_args.kwargs["eye_tracking_config"], settings)
            raise RuntimeError("display failed")

        fake_utils.setup_task_window.side_effect = setup
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "clip.mp4"
            path.touch()
            with self.assertRaisesRegex(RuntimeError, "display failed"):
                module.run_task(
                    video_files=[str(path)], clip_duration_seconds=2.0,
                    output_dir=tmpdir, num_clips=1, frame_rate=30.0,
                    eye_tracking_config=settings,
                )
        module.SessionLogBundle.return_value.close.assert_called_once_with()

    def test_run_task_accepts_noninteger_monitor_cadence_without_drift(self):
        module, fake_utils, messages = self._make_validation_harness(
            source_rate="30/1",
            monitor_rate=59.94,
        )
        fake_utils.play_video_fill_screen.return_value = {
            "video_name": "clip.mp4",
            "frames_presented": 60,
            "aborted": False,
            "abort_reason": "",
            "dropped_frames": 0,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = Path(tmpdir) / "clip.mp4"
            video_path.touch()
            stop_reason = module.run_task(
                video_files=[str(video_path)],
                clip_duration_seconds=2.0,
                output_dir=tmpdir,
                num_clips=1,
                frame_rate=30.0,
            )

        self.assertEqual(stop_reason, "done")
        fake_utils.setup_task_window.assert_called_once()
        fake_utils.play_video_fill_screen.assert_called_once()
        self.assertTrue(
            any(
                level == "INFO"
                and message.startswith("video_cadence")
                and "schedule=absolute_source_time_nearest_vbl" in message
                for level, message in messages
            )
        )

    def test_reward_interval_config_and_cli_override_reach_task(self):
        module, _, _ = self._make_validation_harness(
            source_rate="30/1", monitor_rate=60,
        )
        module.load_config = Mock(return_value={
            "config_name": "video", "output_dir": "unused", "video_files": ["clip.mp4"],
            "clip_duration_seconds": 2, "num_clips": 1, "reward_interval": 4,
        })
        module.run_task = Mock(return_value="done")
        for extra_args, expected in (([], 4), (["--reward_interval", "2.5"], 2.5)):
            with self.subTest(extra_args=extra_args), patch.object(
                sys, "argv", ["play_video", "--config", "video.json", *extra_args],
            ):
                module.main()
                self.assertEqual(module.run_task.call_args.kwargs["reward_interval"], expected)

    def test_sync_config_and_pin_cli_override_reach_task(self):
        module, _, _ = self._make_validation_harness(source_rate="30/1", monitor_rate=60)
        sync_config = {"enabled": True, "height": 24}
        module.load_config = Mock(return_value={
            "config_name": "video", "output_dir": "unused", "video_files": ["clip.mp4"],
            "clip_duration_seconds": 2, "num_clips": 1,
            "sync_pin": 18, "sync_bar": sync_config,
        })
        module.run_task = Mock(return_value="done")
        for configured_pin, extra_args, expected_pin in ((18, [], 18), (18, ["--sync_pin", "23"], 23), (None, [], None)):
            module.load_config.return_value["sync_pin"] = configured_pin
            with self.subTest(extra_args=extra_args), patch.object(
                sys, "argv", ["play_video", "--config", "video.json", *extra_args],
            ):
                module.main()
                self.assertEqual(module.run_task.call_args.kwargs["sync_pin"], expected_pin)
                expected_sync = {**sync_config, **({"sync_pin": expected_pin} if extra_args else {})}
                self.assertEqual(module.run_task.call_args.kwargs["sync_bar"], expected_sync)

        for nested_pin in (24, None):
            sync_config["sync_pin"] = nested_pin
            for extra_args in ([], ["--sync_pin", "23"]):
                with patch.object(sys, "argv", ["play_video", "--config", "video.json", *extra_args]):
                    module.main()
                self.assertEqual(module.run_task.call_args.kwargs["sync_bar"]["sync_pin"], 23 if extra_args else nested_pin)
                self.assertEqual(sync_config["sync_pin"], nested_pin)

    def test_video_abort_poll_does_not_consume_a_source_refresh(self):
        module, utils, _ = self._make_validation_harness(source_rate="30/1", monitor_rate=60)

        def play(**kwargs):
            sync_calls = utils.service_sync_bar.call_count
            self.assertFalse(kwargs["external_abort_checker"]())
            self.assertEqual(utils.service_sync_bar.call_count, sync_calls)
            return {"video_name": "clip.mp4", "aborted": False}

        utils.play_video_fill_screen.side_effect = play
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            path.touch()
            self.assertEqual(module.run_task(
                video_files=[str(path)], clip_duration_seconds=2, num_clips=1,
                output_dir=tmp,
            ), "done")
        self.assertEqual(utils.service_sync_bar.call_count, 1)

    def test_enabled_eye_tracking_connects_acquisition_to_pump_gate_without_preview(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                module, fake_utils, messages = self._make_validation_harness(
                    source_rate="30/1", monitor_rate=60,
                )
                settings = EyeTrackingSettings(show_preview=False) if enabled else None
                controller = Mock(failed=False, failure=None)
                controller.drain_edges.return_value = []
                module.PeriodicDOUTPulseController = Mock(return_value=controller)
                fake_utils.play_video_fill_screen.return_value = {
                    "video_name": "clip.mp4", "aborted": False,
                }

                def start(*, anchor_perf_s):
                    policy = module.PeriodicDOUTPulseController.call_args.kwargs["reward_policy"]
                    observe = module.SessionLogBundle.call_args.kwargs["on_eye_state"]
                    if not enabled:
                        self.assertIsNone(policy)
                        self.assertIsNone(observe)
                        return
                    self.assertTrue(policy.status(now_s=anchor_perf_s).enabled)
                    self.assertFalse(policy.status(now_s=anchor_perf_s + 1).due)
                    # The same UART observer updates the actual pump's gate.
                    for ms in range(1001):
                        observe(EyeTrackerState(
                            timestamp_perf_s=anchor_perf_s + ms / 1000,
                            frame_sequence=ms + 1, valid=True,
                        ))
                    self.assertTrue(policy.status(now_s=anchor_perf_s + 1).due)
                    observe(EyeTrackerState(
                        timestamp_perf_s=anchor_perf_s + 1, frame_sequence=1001,
                        valid=False, rejection_reason="uart_error",
                    ))
                    self.assertFalse(policy.status(now_s=anchor_perf_s + 1).due)

                controller.start.side_effect = start
                with tempfile.TemporaryDirectory() as tmpdir:
                    path = Path(tmpdir) / "clip.mp4"
                    path.touch()
                    self.assertEqual(module.run_task(
                        video_files=[str(path)], clip_duration_seconds=2,
                        output_dir=tmpdir, num_clips=1, raspi=True,
                        reward_interval=1, pump_pulse_time_seconds=0.1,
                        eye_tracking_config=settings,
                    ), "done")
                controller.stop.assert_called_once()
                self.assertEqual(module.PeriodicDOUTPulseController.call_args.kwargs["interval_s"], 1)
                schedule = "screen_fixation" if enabled else "absolute_onset"
                self.assertTrue(any(f"schedule={schedule}" in message for _, message in messages))

    def test_checked_in_video_configs_start_with_their_reward_and_recording_settings(self):
        root = Path(__file__).resolve().parents[1]
        for filename in ("play_video_5min_config.json", "play_video_config.json"):
            with self.subTest(config=filename), tempfile.TemporaryDirectory() as tmp:
                cfg = json.loads((root / "config_files/video" / filename).read_text())
                module, utils, _ = self._make_validation_harness(
                    source_rate="24/1", monitor_rate=60,
                )
                module.probe_video_stream.return_value["duration"] = "5000"
                path = Path(tmp) / "clip.mp4"
                path.touch()
                cfg.update(asdict(EyeCalibration()))
                settings = load_eye_tracking_settings(cfg)
                outputs = Mock(validate_bit=int)
                module.DAQC2DigitalOutputs = Mock(
                    return_value=outputs, validate_bit=int, validate_address=int,
                )
                utils.play_video_fill_screen.return_value = {
                    "video_name": "clip.mp4", "aborted": False,
                }
                files = cfg["video_files"]
                if isinstance(files, dict):
                    sources = {name: [str(Path(tmp) / f"{name}.mp4"), *entry[1:]]
                               for name, entry in files.items()}
                    for entry in sources.values():
                        Path(entry[0]).touch()
                else:
                    sources = [str(path)]
                self.assertEqual(module.run_task(
                    video_files=sources, output_dir=tmp, raspi=True,
                    reference=cfg.get("reference"), seed=1,
                    clip_duration_seconds=cfg["clip_duration_seconds"],
                    num_clips=cfg["num_clips"], frame_rate=cfg["frame_rate"],
                    pump_pulse_time_seconds=cfg["pump_pulse_time_seconds"],
                    reward_interval=cfg["reward_interval"], eye_tracking_config=settings,
                ), "done")
                session_args = module.SessionLogBundle.call_args.kwargs
                self.addCleanup(session_args["live_settings"].close,
                                module.SessionLogBundle.return_value.message_logger)
                if cfg["eye_tracking"]["enabled"]:
                    self.assertIs(session_args["eye_tracking_config"].uart.record_video,
                                  cfg["eye_tracking"]["record_video"])
                else:
                    self.assertIsNone(session_args["eye_tracking_config"])
                self.assertEqual(utils.play_video_fill_screen.call_count, 1)
                row = module.SessionLogBundle.return_value.behavior_logger.writerow.call_args.args[0]
                if "reference" in cfg:
                    self.assertEqual(row["reference_clip_name"], "")
                    selected = utils.play_video_fill_screen.call_args.kwargs
                    _, start, end = sources[selected["video_path"].stem]
                    self.assertGreaterEqual(selected["clip_start_s"], start)
                    self.assertLessEqual(selected["clip_start_s"] + selected["clip_duration_s"], end)
                self.assertEqual(row["pump_pulse_time"], cfg["pump_pulse_time_seconds"])
                self.assertEqual(float(row["requested_clip_duration_seconds"]), cfg["clip_duration_seconds"])
                self.assertTrue(outputs.write.call_args_list)
                self.assertTrue(all(call.args == (0, False) for call in outputs.write.call_args_list))

    def test_video_reference_validation_precedes_window_even_for_undrawn_clips(self):
        module, utils, _ = self._make_validation_harness(source_rate="30/1", monitor_rate=60)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "movie.mp4"
            path.touch()
            valid = ["opening", "movie", 10]
            for interval, clips in (
                (2, []), (2, [valid, valid]), (2, [["a", "missing", 10]]),
                (2, [["a", "movie"]]), (2, [["", "movie", 10]]),
                (2, [["a", "movie", -1]]), (2, [["a", "movie", "10"]]),
                (2, [valid, ["before_start", "movie", 9]]),
                (2, [valid, ["past_end", "movie", 39]]),
                (0, [valid]), (True, [valid]), (1.2, [valid]),
            ):
                with self.subTest(clips=clips), self.assertRaises(ValueError):
                    module.run_task(
                        video_files={"movie": [str(path), 10, 40]}, output_dir=tmp, num_clips=1,
                        clip_duration_seconds=2, reference=dict(ref_every=interval, clips=clips),
                    )
            utils.setup_task_window.assert_not_called()

    def test_video_source_weights_use_available_seconds_and_clips_stay_in_bounds(self):
        module, utils, _ = self._make_validation_harness(source_rate="24/1", monitor_rate=60)
        utils.play_video_fill_screen.return_value = {"video_name": "source.mp4", "aborted": False}
        with tempfile.TemporaryDirectory() as tmp:
            bounded, unbounded = Path(tmp) / "bounded.mp4", Path(tmp) / "unbounded.mp4"
            bounded.touch()
            unbounded.touch()
            rng = Mock()
            rng.choices.side_effect = lambda sources, **kwargs: [sources[rng.choices.call_count - 1]]
            rng.randint.side_effect = lambda first, last: last
            with patch.object(module.random, "Random", return_value=rng):
                module.run_task(video_files=[[bounded, 40, 65], unbounded], output_dir=tmp,
                                frame_rate=24, clip_duration_seconds=2, num_clips=2)

            self.assertEqual([call.kwargs["weights"] for call in rng.choices.call_args_list], [[20, 60]] * 2)
            calls = utils.play_video_fill_screen.call_args_list
            self.assertEqual([call.kwargs["video_path"] for call in calls], [bounded, unbounded])
            self.assertEqual([call.kwargs["clip_start_s"] for call in calls], [58, 58])
            self.assertEqual([call.args for call in rng.randint.call_args_list], [(960, 1392), (0, 1392)])

    def test_invalid_video_source_bounds_are_rejected_before_window(self):
        module, utils, _ = self._make_validation_harness(source_rate="24/1", monitor_rate=60)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "movie.mp4"
            path.touch()
            for bounds in ((-1, 5), (5, 5), (0, float("inf")), (0, "5"), (0.001, 2.001), (59, 63)):
                with self.subTest(bounds=bounds), self.assertRaisesRegex(ValueError, "bounds"):
                    module.run_task(video_files={"movie": [path, *bounds]}, output_dir=tmp,
                                    frame_rate=24, clip_duration_seconds=2, num_clips=1)
        utils.setup_task_window.assert_not_called()

    def test_video_reference_cadence_and_named_sources(self):
        module, utils, messages = self._make_validation_harness(source_rate="24/1", monitor_rate=60)
        module.probe_video_stream.return_value["start_time"] = 1.25
        utils.play_video_fill_screen.return_value = {
            "video_name": "source.mp4", "aborted": False, "start_flip_perf_ns": 12345,
        }
        with tempfile.TemporaryDirectory() as tmp:
            sources = {"a": Path(tmp) / "alpha.mp4", "b": Path(tmp) / "beta.mp4"}
            for path in sources.values():
                path.touch()
            source_rates = {sources["a"]: 24, sources["b"]: 25}
            module.probe_video_stream.side_effect = lambda path, **kwargs: dict(
                module.probe_video_stream.return_value, avg_frame_rate=f"{source_rates[path]}/1",
            )
            clips = [["first", "a", 2], ["second", "b", 12]]
            with patch.object(module, "select_random_video_clip", wraps=module.select_random_video_clip) as random_clip:
                module.run_task(video_files=sources, output_dir=tmp, frame_rate="source", seed=1,
                                clip_duration_seconds=2, num_clips=6, reference=dict(ref_every=3, clips=clips))
                self.assertEqual(random_clip.call_count, 4)
            self.assertEqual(module.probe_video_stream.call_count, 2)
            behavior = module.SessionLogBundle.return_value.behavior_logger.writerow.call_args_list
            rows = [call.args[0] for call in behavior]
            self.assertEqual([row["reference_shown"] for row in rows], [0, 0, 1, 0, 0, 1])
            calls = utils.play_video_fill_screen.call_args_list
            self.assertCountEqual([rows[i]["reference_clip_name"] for i in (2, 5)], ["first", "second"])
            for i in (2, 5):
                name = rows[i]["reference_video_name"]
                self.assertEqual(calls[i].kwargs["video_path"], sources[name])
                self.assertEqual(calls[i].kwargs["clip_start_s"], {"a": 3.25, "b": 13.25}[name])
            for call in calls:
                rate = source_rates[call.kwargs["video_path"]]
                self.assertEqual(call.kwargs["video_frame_rate"], rate)
                self.assertEqual(call.kwargs["video_frame_count"], 2 * rate)
                cadence = call.kwargs["refresh_cadence"]
                self.assertEqual((cadence.video_frame_rate, cadence.video_frame_count), (rate, 2 * rate))
            self.assertEqual(sum(msg.startswith("reference_clip ") for _, msg in messages), 2)

    def test_video_reference_state_tracks_onsets_across_blocks_and_cycles(self):
        from bin.logger import SessionLogBundle
        from interface.experiment_manager import ExperimentManager

        root = Path(__file__).resolve().parents[1]
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        work = Path(temp.name)
        shutil.copy(root / "event_name_library.json", work)
        source = work / "movie.mp4"
        source.touch()
        config = work / "video.json"
        cfg = dict(config_name="movie", video_files={"movie": str(source)}, seed=10,
                   frame_rate="source", clip_duration_seconds=2, num_clips=3, raspi=False,
                   reference=dict(ref_every=1, clips=[["A", "movie", 1], ["B", "movie", 3]]))
        manager = ExperimentManager(working_dir=work, launch_config_path=work / "launch.json",
                                    launch_config={"initial_state": {}}, subject_name="Yuri", subject_code="Y")
        self.addCleanup(manager.finish)

        def progress():
            return json.loads(manager.state_path.read_text())["video_reference"]

        def run(mode):
            config.write_text(json.dumps(cfg))
            block = manager.prepare_block(task_name="Video", launch_value=str(root / "task/play_video.py"),
                                          config_value=str(config))
            module, utils, _ = self._make_validation_harness(source_rate="24/1", monitor_rate=60)
            module.SessionLogBundle = SessionLogBundle

            def play(**kwargs):
                if mode == "unseen":
                    return dict(video_name="movie.mp4", frames_presented=0, aborted=True, abort_reason="escape")
                onset = time.perf_counter_ns()
                if kwargs["video_onset_callback"]:
                    kwargs["video_onset_callback"](onset / 1e9)
                if mode == "error":
                    raise RuntimeError("decoder stopped after onset")
                return dict(video_name="movie.mp4", start_flip_perf_ns=onset, frames_presented=1,
                            aborted=mode == "partial", abort_reason="escape" if mode == "partial" else "")

            utils.play_video_fill_screen.side_effect = play
            with patch.dict(os.environ, manager.subprocess_environment(block)), patch.object(
                    sys, "argv", ["play_video", "--config", str(block.config_path)]):
                if mode == "done":
                    module.main()
                else:
                    with self.assertRaises(SystemExit) as stopped, patch.object(sys, "stderr"):
                        module.main()
                    self.assertEqual(stopped.exception.code, 1 if mode == "error" else module.USER_EXIT_CODE)
            manager.finish_block(block)
            snapshot = json.loads(block.config_path.read_text())
            self.assertNotIn("video_reference", snapshot)
            with (block.output_dir / "behavior_log.tsv").open() as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            return snapshot.get("reference_info"), rows

        info, rows = run("unseen")
        self.assertEqual(info["num_shown"], 0)
        self.assertEqual(rows[0]["reference_shown"], "0")
        self.assertEqual(progress()["current_position"], 0)
        first = progress()["permutations"][0]
        info, rows = run("partial")
        self.assertEqual(info["ref_set"], first[:1])
        self.assertEqual(rows[0]["reference_shown"], "1")
        self.assertEqual(progress()["current_position"], 1)
        info, _ = run("done")
        state = progress()
        self.assertEqual(info["ref_set"], first[1:] + state["permutations"][1])
        self.assertEqual((state["current_permutation"], state["current_position"]), (2, 0))
        self.assertEqual(len(state["permutations"]), 3)
        self.assertEqual([row["block_num"] for row in state["history"]], [2, 3, 3, 3])
        self.assertTrue(all(row["task_time_ns"] >= 0 for row in state["history"]))
        cfg["reference"]["enabled"] = False
        info, rows = run("done")
        self.assertIsNone(info)
        self.assertNotIn("reference_shown", rows[0])
        self.assertEqual(progress(), state)
        cfg["reference"]["enabled"] = True
        info, rows = run("error")
        self.assertEqual(info["num_shown"], 1)
        self.assertEqual(rows[0]["reference_shown"], "1")
        self.assertEqual(progress()["current_position"], 1)
        original = progress()
        cfg["reference"]["clips"] = [["new", "movie", 7]]
        info, _ = run("partial")
        self.assertEqual(info["ref_set"][0]["clip_name"], "new")
        self.assertEqual(len(progress()["history"]), 1)
        cfg["reference"]["clips"] = [["A", "movie", 1], ["B", "movie", 3]]
        info, _ = run("unseen")
        self.assertEqual(info["start_position"], 1)
        self.assertEqual(progress()["history"], original["history"])
        self.assertEqual(progress()["permutations"], original["permutations"])

        cfg.update(num_clips=1, reference=dict(ref_every=2, clips=[["alternate", "movie", 5]]))
        for mode, expected_start_count, selects_reference, expected_shown, expected_clip_count in (
            ("unseen", 0, False, 0, 0),
            ("error", 0, False, 0, 1),
            ("unseen", 1, True, 0, 1),
            ("done", 1, True, 1, 2),
            ("done", 2, False, 0, 3),
            ("done", 3, True, 1, 4),
        ):
            with self.subTest(mode=mode, start=expected_start_count):
                info, rows = run(mode)
                self.assertEqual(info["start_clip_count"], expected_start_count)
                self.assertEqual(rows[0]["reference_clip_name"], "alternate" if selects_reference else "")
                self.assertEqual(info["num_shown"], expected_shown)
                self.assertEqual(progress().get("clips_shown", 0), expected_clip_count)

    def test_failed_clip_writes_partial_behavior_and_frame_timing(self):
        module, utils, _ = self._make_validation_harness(source_rate="24/1", monitor_rate=60)
        logs = module.SessionLogBundle.return_value
        frame_logger = Mock()
        logs.table_loggers = {"video_frame_timing": frame_logger}
        utils.play_video_fill_screen.side_effect = VideoPlaybackFailure(RuntimeError("decode failed"), {
            "start_flip_perf_ns": 1_000_000_000,
            "last_frame_end_perf_ns": 1_050_000_000,
            "frames_presented": 1,
            "frame_timing_records": [{
                "source_frame_index": 0, "source_media_time_s": 0.0, "expected_source_pts_s": 0.0,
                "source_pts_error_s": 0.0, "flip_requested_perf_ns": 999_000_000,
                "expected_flip_perf_s": 1.0, "actual_flip_perf_ns": 1_000_000_000, "timing_error_s": 0.0,
            }],
        })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "movie.mp4"
            path.touch()
            with self.assertRaisesRegex(VideoPlaybackFailure, "decode failed"):
                module.run_task(video_files=[path], output_dir=tmp, frame_rate=24,
                                clip_duration_seconds=2, num_clips=1)
        row = logs.behavior_logger.writerow.call_args.args[0]
        self.assertEqual((row["aborted"], row["display_frames"], row["stop_reason"]),
                         (1, 1, "playback_error:RuntimeError"))
        self.assertEqual(row["first_frame_task_time_ns"], "1000000000")
        frame_logger.writerow.assert_called_once()

    def test_video_reports_session_cleanup_failure_after_playback(self):
        module, utils, _ = self._make_validation_harness(source_rate="24/1", monitor_rate=60)
        logs = module.SessionLogBundle.return_value
        logs.close.side_effect = RuntimeError("eye CSV writer did not stop")
        utils.play_video_fill_screen.return_value = {"video_name": "movie.mp4", "aborted": False}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "movie.mp4"
            path.touch()
            with self.assertRaisesRegex(RuntimeError, "eye CSV writer did not stop"):
                module.run_task(video_files=[path], output_dir=tmp, frame_rate=24,
                                clip_duration_seconds=2, num_clips=1)
        self.assertEqual(logs.behavior_logger.writerow.call_args.args[0]["aborted"], 0)

    def test_pulse_edit_updates_next_clip_controller_and_behavior_row(self):
        from bin.pump_control import PumpPulseControl

        module, utils, _ = self._make_validation_harness(source_rate="30/1", monitor_rate=60)
        control = PumpPulseControl(0.1, allow_zero=False, reward_interval=1, boundary="clip")
        self.addCleanup(control.settings.close, module.SessionLogBundle.return_value.message_logger)
        module.PumpPulseControl = Mock(return_value=control)
        controller = Mock(failed=False, failure=None)
        controller.drain_edges.return_value = []
        module.PeriodicDOUTPulseController = Mock(return_value=controller)
        durations = []

        def play(*args, **kwargs):
            durations.append(control.snapshot()[0])
            control.request(0.2)
            return {"video_name": "clip.mp4", "aborted": False}

        utils.play_video_fill_screen.side_effect = play
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            path.touch()
            self.assertEqual(module.run_task(
                video_files=[str(path)], clip_duration_seconds=2, num_clips=2,
                output_dir=tmp, raspi=True, reward_interval=1, pump_pulse_time_seconds=0.1,
            ), "done")
        self.assertEqual(durations, [0.1, 0.2])
        self.assertEqual([call.kwargs for call in controller.set_timing.call_args_list], [
            {"interval_s": 1, "pulse_duration_s": 0.2},
        ])
        rows = module.SessionLogBundle.return_value.behavior_logger.writerow.call_args_list
        self.assertEqual([call.args[0]["pump_pulse_time"] for call in rows], [0.1, 0.2])

    def test_grouped_reward_edits_apply_next_clip_and_reset_screen_fixation_history(self):
        from bin.pump_control import PumpPulseControl

        module, utils, _ = self._make_validation_harness(source_rate="30/1", monitor_rate=60)
        control = PumpPulseControl(0.4, allow_zero=False, reward_interval=1, boundary="clip")
        logger = module.SessionLogBundle.return_value.message_logger
        self.addCleanup(control.settings.close, logger)
        module.PumpPulseControl = Mock(return_value=control)
        controller = Mock(failed=False, failure=None)
        controller.drain_edges.return_value = []
        module.PeriodicDOUTPulseController = Mock(return_value=controller)
        clock = [100.0]
        clip_values = []
        update_order = []

        def policy():
            return module.PeriodicDOUTPulseController.call_args.kwargs["reward_policy"]

        def observe_window(start_s, duration_ms, sequence_start):
            observe = module.SessionLogBundle.call_args.kwargs["on_eye_state"]
            for ms in range(duration_ms + 1):
                observe(EyeTrackerState(
                    timestamp_perf_s=start_s + ms / 1000,
                    frame_sequence=sequence_start + ms, valid=True,
                ))

        def set_timing(**timing):
            # The pump receives the complete new pair before the separate
            # fixation policy is reset. The old width cannot fit the new
            # interval, making separate partial timing writes unsafe.
            update_order.append((timing, policy().reward_interval))

        controller.set_timing.side_effect = set_timing

        def play(*args, **kwargs):
            clip_values.append(control.settings.values)
            if len(clip_values) == 1:
                observe_window(100, 1000, 1)
                self.assertTrue(policy().status(now_s=101).due)
                clock[0] = 101
                control.settings.request("pump_pulse_time", 0.1)
                clock[0] = 101.05
                control.settings.request("reward_interval", 0.2)
                controller.set_timing.assert_not_called()
                self.assertEqual(policy().reward_interval, 1)
                self.assertEqual(control.settings.values, clip_values[0])
                clock[0] = 102
            else:
                self.assertEqual(policy().reward_interval, 0.2)
                self.assertFalse(policy().status(now_s=102).due)
                observe_window(101, 1000, 2000)
                self.assertFalse(policy().status(now_s=102).due)
                observe_window(102, 210, 4000)
                self.assertTrue(policy().status(now_s=102.21).due)
            return {"video_name": "clip.mp4", "aborted": False}

        utils.play_video_fill_screen.side_effect = play
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            module.time, "perf_counter", side_effect=lambda: clock[0],
        ), patch.object(module.time, "perf_counter_ns", side_effect=lambda: round(clock[0] * 1e9)):
            path = Path(tmp) / "clip.mp4"
            path.touch()
            self.assertEqual(module.run_task(
                video_files=[str(path)], clip_duration_seconds=2, num_clips=2,
                output_dir=tmp, raspi=True, reward_interval=1, pump_pulse_time_seconds=0.4,
                eye_tracking_config=EyeTrackingSettings(show_preview=False),
            ), "done")
            control.settings.log_requests(logger, finish=True)

        self.assertEqual(clip_values, [
            {"pump_pulse_time": 0.4, "reward_interval": 1},
            {"pump_pulse_time": 0.1, "reward_interval": 0.2},
        ])
        self.assertEqual(update_order, [({"interval_s": 0.2, "pulse_duration_s": 0.1}, 1)])
        rows = [call.args[0] for call in module.SessionLogBundle.return_value.behavior_logger.writerow.call_args_list]
        self.assertEqual([row["pump_pulse_time"] for row in rows], [0.4, 0.1])
        self.assertEqual([row["reward_interval"] for row in rows], [1, 0.2])
        audits = [
            (json.loads(call.args[1].removeprefix("live_setting ")), call.kwargs["timestamp_perf_ns"])
            for call in logger.log.call_args_list if call.args[1].startswith("live_setting ")
        ]
        self.assertEqual(
            [(item["name"], item["new_value"], timestamp) for item, timestamp in audits if item["phase"] == "confirmed"],
            [("pump_pulse_time", 0.1, 101_000_000_000), ("reward_interval", 0.2, 101_050_000_000)],
        )
        self.assertEqual(
            [(item["name"], item["new_value"], timestamp) for item, timestamp in audits if item["phase"] == "applied"],
            [("pump_pulse_time", 0.1, 102_000_000_000), ("reward_interval", 0.2, 102_000_000_000)],
        )

    def test_busy_fixation_policy_defers_entire_edit_without_waiting_for_acquisition(self):
        from bin.pump_control import PumpPulseControl

        module, utils, _ = self._make_validation_harness(source_rate="30/1", monitor_rate=60)
        control = PumpPulseControl(0.1, allow_zero=False, reward_interval=1, boundary="clip")
        self.addCleanup(control.settings.close, module.SessionLogBundle.return_value.message_logger)
        module.PumpPulseControl = Mock(return_value=control)
        controller = Mock(failed=False, failure=None)
        controller.drain_edges.return_value = []
        module.PeriodicDOUTPulseController = Mock(return_value=controller)
        values_by_clip = []
        policy_lock = []

        class BusyAcquisitionLock:
            def acquire(self, blocking=True):
                if blocking:
                    raise AssertionError("The clip boundary must not wait for eye acquisition")
                return False

        def play(*args, **kwargs):
            policy = module.PeriodicDOUTPulseController.call_args.kwargs["reward_policy"]
            values_by_clip.append(control.settings.values["reward_interval"])
            if len(values_by_clip) == 1:
                control.settings.request("reward_interval", 0.5)
                policy_lock.append(policy._lock)
                policy._lock = BusyAcquisitionLock()
            elif len(values_by_clip) == 2:
                controller.set_timing.assert_not_called()
                self.assertEqual(policy.reward_interval, 1)
                policy._lock = policy_lock.pop()
            else:
                self.assertEqual(policy.reward_interval, 0.5)
            return {"video_name": "clip.mp4", "aborted": False}

        utils.play_video_fill_screen.side_effect = play
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            path.touch()
            self.assertEqual(module.run_task(
                video_files=[str(path)], clip_duration_seconds=2, num_clips=3,
                output_dir=tmp, raspi=True, reward_interval=1, pump_pulse_time_seconds=0.1,
                eye_tracking_config=EyeTrackingSettings(show_preview=False),
            ), "done")
        self.assertEqual(values_by_clip, [1, 1, 0.5])
        controller.set_timing.assert_called_once_with(interval_s=0.5, pulse_duration_s=0.1)
        rows = module.SessionLogBundle.return_value.behavior_logger.writerow.call_args_list
        self.assertEqual([call.args[0]["reward_interval"] for call in rows], [1, 1, 0.5])

    def test_run_task_propagates_native_geometry_and_clockwise_rotation(self):
        mouse = types.SimpleNamespace(
            getPressed=Mock(return_value=(True, False, False)),
            clickReset=Mock(),
        )
        fake_event = types.SimpleNamespace(
            Mouse=Mock(return_value=mouse),
            clearEvents=Mock(),
        )
        fake_psychopy = types.ModuleType("psychopy")
        fake_psychopy.event = fake_event
        fake_psychopy.logging = types.SimpleNamespace(
            CRITICAL=50,
            console=types.SimpleNamespace(setLevel=Mock()),
        )

        main_screen = types.SimpleNamespace(
            index=0,
            x=0,
            y=0,
            width=2560,
            height=1600,
            name="MAIN",
            rotation="normal",
        )
        experimenter_screen = types.SimpleNamespace(
            index=1,
            x=2560,
            y=0,
            width=1920,
            height=1080,
            name="PREVIEW",
            rotation="normal",
        )
        resolve_scene_size = Mock(return_value=(2560, 1600))
        software_stimulus_rotation = Mock(return_value=90)
        oriented_size = Mock(return_value=(1600, 2560))

        preview_instances = []

        class FakePreview:
            def __init__(self, *args, **kwargs):
                self.clear_calls = []
                self.play_calls = []
                self.video_start_calls = []
                self.closed = False
                preview_instances.append(self)

            def clear_scene(self, **kwargs):
                self.clear_calls.append(kwargs)

            def play_shared_video(self, **kwargs):
                self.play_calls.append(kwargs)

            def mark_video_started(self, onset_perf_s):
                self.video_start_calls.append(float(onset_perf_s))

            def poll(self):
                return False

            def close(self):
                self.closed = True

        fake_screen = types.ModuleType("bin.screen")
        fake_screen.ExperimenterPreview = FakePreview
        fake_screen.describe_screen = lambda screen: screen.name
        fake_screen.load_screen_config = Mock()
        fake_screen.oriented_size = oriented_size
        fake_screen.resolve_scene_size = resolve_scene_size
        fake_screen.software_stimulus_rotation = software_stimulus_rotation

        stream = {
            "codec_name": "hevc",
            "profile": "Main",
            "pix_fmt": "yuv420p",
            "width": 1920,
            "height": 1080,
            "duration": "60.0",
            "avg_frame_rate": "30/1",
        }
        win = types.SimpleNamespace(
            size=(2560, 1600),
            _neuro_tasks_refresh_sync_requested=True,
            close=Mock(),
        )
        playback_result = {
            "start_flip_perf_s": 10.0,
                    "start_flip_perf_ns": 10000000000,
            "last_frame_end_perf_s": 12.0,
                    "last_frame_end_perf_ns": 12000000000,
            "video_path": Path("clip.mp4"),
            "video_name": "clip.mp4",
            "source_duration_s": 60.0,
            "clip_start_s": 1.0,
            "clip_end_s": 3.0,
            "clip_duration_s": 2.0,
            "actual_source_start_s": 1.0,
            "actual_source_last_frame_s": 1.0 + (59.0 / 30.0),
            "displayed_duration_s": 2.0,
            "frames_presented": 60,
            "aborted": False,
            "abort_reason": "",
            "dropped_frames": 0,
        }
        play_video_fill_screen = Mock(return_value=playback_result)
        fake_utils = types.ModuleType("bin.utils")
        fake_utils.setup_task_window = Mock(
            return_value=(win, main_screen, experimenter_screen)
        )
        fake_utils.make_bg_rect = Mock(return_value=object())
        fake_utils.configure_sync_bar = Mock()
        fake_utils.service_sync_bar = Mock()
        fake_utils.finish_block_sync = Mock()
        fake_utils.resolve_frame_rate = Mock(return_value=(60.0, 1.0 / 60.0))
        fake_utils.play_video_fill_screen = play_video_fill_screen
        fake_utils.verify_task_window_vblank = Mock(
            return_value=types.SimpleNamespace(
                primary_verification_detail="test main output confirmed",
                primary_lease=types.SimpleNamespace(changed=False),
                refresh_sync_requested=True,
                swap_interval=1,
                swap_interval_detail="test swap interval",
            )
        )
        fake_utils.close_task_window = Mock(return_value="test restore")

        module = self._load_task_module(
            fake_utils,
            fake_screen,
            fake_psychopy,
        )
        module.probe_video_stream = Mock(return_value=stream)
        with self.assertRaisesRegex(ValueError, "num_clips must be a positive integer"):
            module.run_task([], 2.0, "unused", num_clips=0)

        class FakeFramePublisher:
            name = "raw-frame-buffer"
            slot_count = 4
            sequence = 0

            def __init__(self, maximum_frame_bytes):
                self.maximum_frame_bytes = maximum_frame_bytes
                self.closed = False

            def descriptor(self):
                return {
                    "name": self.name,
                    "maximum_frame_bytes": self.maximum_frame_bytes,
                    "slot_count": self.slot_count,
                }

            def close(self):
                self.closed = True

        class FakeEventLogger:
            @staticmethod
            def task_time_ns(timestamp=None, timestamp_perf_ns=None):
                return timestamp_perf_ns if timestamp_perf_ns is not None else timestamp

        class FakeBehaviorLogger:
            def __init__(self):
                self.rows = []

            def writerow(self, row):
                self.rows.append(row)

        class FakeMessageLogger:
            def __init__(self):
                self.messages = []

            def log(self, level, message):
                self.messages.append((level, message))

        class FakeSessionLogs:
            eye_tracking_preview = None

            def __init__(self):
                self.event_logger = FakeEventLogger()
                self.message_logger = FakeMessageLogger()
                self.behavior_logger = FakeBehaviorLogger()
                self.session_dir = Path("test-session")
                self.closed = False
                self.set_eye_tracking_screen = Mock()

            def flush(self):
                pass

            def close(self):
                self.closed = True

        session_logs = FakeSessionLogs()
        module.SessionLogBundle = Mock(return_value=session_logs)
        module.SharedVideoFrameBuffer = FakeFramePublisher
        module.build_main_and_worker_affinity_plan = Mock(
            return_value={
                "supported": False,
                "reason": "test",
                "current_affinity": None,
                "main_cpu_affinity": None,
                "worker_cpu_affinity": None,
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = Path(tmpdir) / "clip.mp4"
            video_path.touch()
            stop_reason = module.run_task(
                video_files=[str(video_path)],
                clip_duration_seconds=2.0,
                output_dir=tmpdir,
                num_clips=2,
                screen_config={"main": "MAIN", "experimenter": "PREVIEW"},
            )

        self.assertEqual(stop_reason, "done")
        fake_utils.setup_task_window.assert_called_once_with(
            {"main": "MAIN", "experimenter": "PREVIEW"},
            bg_rgb_255=(0, 0, 0),
            fullscreen=True,
            size=None,
            allow_same_screen=True,
        )
        software_stimulus_rotation.assert_called_once_with("normal")
        oriented_size.assert_called_once_with((2560, 1600), 90)
        session_logs.set_eye_tracking_screen.assert_called_once_with((2560, 1600), 90)

        self.assertEqual(play_video_fill_screen.call_count, 2)
        playback_kwargs = play_video_fill_screen.call_args.kwargs
        self.assertFalse(playback_kwargs["stop_on_mouse_click"])
        self.assertEqual(playback_kwargs["native_target_size"], (2560, 1600))
        self.assertEqual(playback_kwargs["stimulus_rotation_degrees"], 90)
        self.assertEqual(playback_kwargs["video_frame_rate"], 30.0)
        self.assertEqual(playback_kwargs["video_frame_count"], 60)
        self.assertEqual(playback_kwargs["display_refresh_rate"], 60.0)
        self.assertNotIn("require_main_vblank_validation", playback_kwargs)
        cadence = playback_kwargs["refresh_cadence"]
        self.assertEqual(cadence.frame_refresh_counts, (2,) * 60)
        self.assertEqual(cadence.total_refreshes, 120)
        self.assertNotIn("flip_request_lead_s", playback_kwargs)
        self.assertEqual(
            playback_kwargs["video_buffer_bytes"],
            DEFAULT_BUFFER_BYTES,
        )

        preview = preview_instances[0]
        onset_callback = playback_kwargs["video_onset_callback"]
        self.assertTrue(callable(onset_callback))
        onset_callback(123.456)
        self.assertEqual(preview.video_start_calls, [123.456])
        self.assertEqual(len(preview.play_calls), 2)
        self.assertEqual(preview.play_calls[0]["video_size"], (674, 1080))
        self.assertEqual(
            preview.play_calls[0]["shared_frame_buffer"][
                "maximum_frame_bytes"
            ],
            674 * 1080 * 3,
        )
        self.assertEqual(preview.play_calls[0]["main_size"], (2560, 1600))
        self.assertEqual(preview.play_calls[0]["main_rotation_deg"], 90)
        self.assertEqual(len(preview.clear_calls), 3)
        for clear_call in preview.clear_calls:
            self.assertEqual(clear_call["main_size"], (2560, 1600))
            self.assertEqual(clear_call["main_rotation_deg"], 90)

        messages = [message for _, message in session_logs.message_logger.messages]
        geometry_message = next(
            message for message in messages if message.startswith("resolved_main_scene_size")
        )
        self.assertIn("native_size=2560x1600", geometry_message)
        self.assertIn("subject_size=1600x2560", geometry_message)
        self.assertIn("stimulus_rotation_deg=90", geometry_message)
        vblank_message = next(
            message
            for message in messages
            if message.startswith("main_vblank_reference")
        )
        self.assertIn("output=MAIN", vblank_message)
        self.assertIn("swap_interval=1", vblank_message)
        self.assertIn("status=confirmed", vblank_message)

if __name__ == "__main__":
    unittest.main()
