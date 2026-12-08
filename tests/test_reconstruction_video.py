import csv
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from reconstruction.reeconstruct_block import frame_schedule, parse_fps, reconstruct_block


class FrameScheduleTests(unittest.TestCase):
    def test_frame_clock_holds_actual_scene_and_does_not_move_flips(self):
        timeline = SimpleNamespace(start_task_time_ns=100_000_000, end_task_time_ns=200_000_000,
                                   scenes=[SimpleNamespace(task_time_ns=t) for t in (100_000_000, 123_000_000, 150_000_000)])
        frames = list(frame_schedule(timeline))
        self.assertEqual(len(frames), 6)
        self.assertEqual([row[3] for row in frames], [0, 0, 1, 2, 2, 2])
        self.assertEqual(frames[2][2], 133_333_333)
        self.assertEqual(frames[-1][1], 83_333_333)

    def test_fractional_rate_has_no_accumulated_timestamp_drift(self):
        timeline = SimpleNamespace(start_task_time_ns=7, end_task_time_ns=10_000_000_007,
                                   scenes=[SimpleNamespace(task_time_ns=7)])
        frames = list(frame_schedule(timeline, '60000/1001'))
        self.assertEqual(len(frames), 600)
        self.assertEqual(frames[-1][2], 7 + round(Fraction(599 * 1_000_000_000 * 1001, 60000)))
        for value in (0, -1, 'nan', 'inf', '1/0'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_fps(value)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg and ffprobe required')
class ReconstructionVideoTests(unittest.TestCase):
    def fixture(self, block, task, size=(64, 48)):
        config = dict(task=task, background_rgb=[128, 128, 128], image_size=[16, 16],
                      fixation_size=0, dot_size=12, dot_color=[255, 0, 0], n_colors=0,
                      initiation_cue_style='blob')
        (block / 'config.json').write_text(json.dumps(config))
        with (block / 'message_log.tsv').open('w') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(['task_time_ns', 'level', 'message'])
            writer.writerow([0, 'INFO', f'session_start task={task}'])
            writer.writerow([0, 'INFO', f'resolved_main_scene_size native_size={size[0]}x{size[1]} subject_size={size[0]}x{size[1]}'])
            writer.writerow([100_000_000, 'INFO', 'session_end status=done'])
        with (block / 'event_log.tsv').open('w') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(['task_time_ns', 'trial_num', 'event', 'event_type'])
            writer.writerow([0, '', 'option_1_dot' if task == 'rsvp' else 'onset_cue_on', 'frame_flip'])
            writer.writerow([50_000_000, '', 'timeout_interval', 'frame_flip'])

    def test_real_mp4_encoding_and_sidecar_match_for_both_tasks(self):
        for task in ('rsvp', 'active_foraging'):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as directory:
                block = Path(directory)
                self.fixture(block, task)
                video, sidecar = reconstruct_block(block)
                data = json.loads(sidecar.read_text())
                self.assertEqual(data['frame_count'], 6)
                self.assertEqual(len(data['frames']), 6)
                self.assertEqual([f['task_time_ns'] for f in data['frames']],
                                 [0, 16_666_667, 33_333_333, 50_000_000, 66_666_667, 83_333_333])
                self.assertEqual(data['encoded_size_px'], [64, 48])
                result = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-show_streams',
                                         '-of', 'json', str(video)], check=True, capture_output=True, text=True)
                stream = json.loads(result.stdout)['streams'][0]
                self.assertEqual((stream['codec_name'], stream['pix_fmt']), ('h264', 'yuv420p'))
                self.assertEqual((stream['width'], stream['height']), (64, 48))
                self.assertEqual(stream['r_frame_rate'], '60/1')
                self.assertEqual(int(stream['nb_read_frames']), len(data['frames']))
                # Decode the actual video to check that the display becomes grey.
                decoded = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-f', 'rawvideo',
                                          '-pix_fmt', 'rgb24', 'pipe:1'], check=True, capture_output=True).stdout
                final = decoded[-64 * 48 * 3:]
                self.assertLess(max(final) - min(final), 5)
                with self.assertRaises(FileExistsError):
                    reconstruct_block(block)

    def test_odd_original_geometry_is_preserved_without_resizing(self):
        with tempfile.TemporaryDirectory() as directory:
            block = Path(directory)
            self.fixture(block, 'rsvp', size=(65, 49))
            video, sidecar = reconstruct_block(block)
            data = json.loads(sidecar.read_text())
            self.assertEqual(data['encoded_size_px'], [65, 49])
            self.assertEqual(data['pixel_format'], 'yuv444p')
            result = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(video)],
                                    check=True, capture_output=True, text=True)
            stream = json.loads(result.stdout)['streams'][0]
            self.assertEqual((stream['width'], stream['height']), (65, 49))

    def test_missing_encoder_does_not_leave_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            block = Path(directory)
            self.fixture(block, 'rsvp')
            with self.assertRaisesRegex(ValueError, 'FFmpeg was not found'):
                reconstruct_block(block, ffmpeg=str(block / 'nonexistent-encoder'))
            self.assertFalse((block / 'reconstruction.mp4').exists())
            self.assertFalse((block / 'reconstruction.json').exists())

    @unittest.skipUnless(shutil.which('false'), 'false executable required')
    def test_failed_encoder_cleans_up_and_reports_encoding_error(self):
        with tempfile.TemporaryDirectory() as directory:
            block = Path(directory)
            self.fixture(block, 'rsvp')
            with self.assertRaisesRegex(RuntimeError, 'FFmpeg encoding failed'):
                reconstruct_block(block, ffmpeg=shutil.which('false'))
            self.assertFalse((block / 'reconstruction.mp4').exists())
            self.assertFalse((block / 'reconstruction.json').exists())
            self.assertEqual(list(block.glob('.reconstruction-*')), [])


if __name__ == '__main__':
    unittest.main()
