"""Reconstruct an active_foraging or RSVP block as a subject-view MP4.

Usage: python -m reconstruction.reeconstruct_block /path/to/block
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_fps(value):
    """Accept integer, decimal, or rational frame rates without clock drift."""
    try:
        fps = Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("fps must be a positive finite number or ratio") from exc
    if fps <= 0:
        raise ValueError("fps must be positive")
    return fps


def frame_schedule(timeline, fps=60):
    """Yield (frame index, video PTS ns, task time ns, source scene index).

    Display contents are held until the next logged transition, never blended.
    The task clock is sampled uniformly; a video frame need not coincide with
    a recorded display flip. Integer/rational arithmetic avoids accumulated
    timing error, including at 60000/1001 fps.
    """
    fps = parse_fps(fps)
    start, end = timeline.start_task_time_ns, timeline.end_task_time_ns
    if end <= start or not timeline.scenes:
        raise ValueError("block has no positive-duration visual timeline")
    times = [scene.task_time_ns for scene in timeline.scenes]
    if times != sorted(times) or times[0] > start:
        raise ValueError("scene timeline must be sorted and cover its start time")
    count = math.ceil(Fraction((end - start) * fps.numerator, 1_000_000_000 * fps.denominator))
    for index in range(count):
        pts_ns = round(Fraction(index * 1_000_000_000 * fps.denominator, fps.numerator))
        task_ns = start + pts_ns
        yield index, pts_ns, task_ns, bisect_right(times, task_ns) - 1


def reconstruct_block(block_dir, *, output=None, fps=60, config_path=None,
                      resource_root=None, scene_size=None, crf=18, preset="medium",
                      ffmpeg="ffmpeg", overwrite=False, progress_callback=None):
    """Write a video and frame-indexed JSON sidecar; return their paths."""
    from reconstruction.timeline import load_block
    from reconstruction.rendering import SceneRenderer

    fps = parse_fps(fps)
    if not isinstance(crf, int) or not 0 <= crf <= 51:
        raise ValueError("crf must be an integer from 0 to 51")
    if preset not in ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"):
        raise ValueError("unknown x264 preset")
    executable = shutil.which(str(ffmpeg))
    if executable is None:
        raise ValueError("FFmpeg was not found; install an FFmpeg build with the libx264 encoder")
    block_dir = Path(block_dir).expanduser().resolve()
    output = Path(output).expanduser().resolve() if output else block_dir / "reconstruction.mp4"
    if output.suffix.lower() != ".mp4":
        raise ValueError("output filename must end in .mp4")
    sidecar = output.with_suffix(".json")
    if not overwrite and (output.exists() or sidecar.exists()):
        raise FileExistsError(f"Output already exists: {output} or {sidecar}; use --overwrite to replace it")
    timeline = load_block(block_dir, config_path=config_path, scene_size=scene_size)
    renderer = SceneRenderer(timeline.config, scene_size=timeline.scene_size,
                             block_dir=block_dir, resource_root=resource_root)
    width, height = timeline.scene_size
    encoded_size = (width, height)
    # H.264 4:2:0 needs even dimensions. Preserve odd original geometries
    # exactly too, using 4:4:4 only when required and disclose that tradeoff.
    pixel_format = "yuv444p" if width % 2 or height % 2 else "yuv420p"
    frame_count = math.ceil(Fraction(
        (timeline.end_task_time_ns - timeline.start_task_time_ns) * fps.numerator,
        1_000_000_000 * fps.denominator,
    ))
    if frame_count <= 0:
        raise ValueError("block has no positive-duration visual timeline")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema_version": 1,
        "video_file": output.name,
        "source_block": str(block_dir),
        "task": timeline.task,
        "fps": float(fps),
        "fps_numerator": fps.numerator,
        "fps_denominator": fps.denominator,
        "frame_count": frame_count,
        "subject_size_px": list(timeline.scene_size),
        "encoded_size_px": list(encoded_size),
        "codec": "h264",
        "pixel_format": pixel_format,
        "crf": crf,
        "preset": preset,
        "start_task_time_ns": timeline.start_task_time_ns,
        "end_task_time_ns": timeline.end_task_time_ns,
        "timestamp_units": "nanoseconds",
        "frame_index_base": 0,
        "timing_policy": "Uniform task-time sampling; hold the most recent logged scene, without blending or stretching intervals. The final video frame may extend past block end by less than one frame.",
        "fidelity": "Reconstruction from logged display events and source assets, not a screen recording. See warnings for incomplete source information.",
        "scene_transitions": [
            {"scene_index": i, "task_time_ns": scene.task_time_ns, "scene": scene.scene,
             "events": list(scene.events), "estimated": scene.estimated}
            for i, scene in enumerate(timeline.scenes)
        ],
    }
    with tempfile.TemporaryDirectory(prefix=".reconstruction-", dir=output.parent) as temporary:
        temporary = Path(temporary)
        video_tmp, json_tmp = temporary / "video.mp4", temporary / "video.json"
        command = [
            executable, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{encoded_size[0]}x{encoded_size[1]}",
            "-framerate", f"{fps.numerator}/{fps.denominator}", "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-pix_fmt", pixel_format, "-profile:v", "high444" if pixel_format == "yuv444p" else "high", "-tag:v", "avc1",
            "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
            "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-movflags", "+faststart", str(video_tmp),
        ]
        with tempfile.TemporaryFile() as errors, json_tmp.open("w", encoding="utf-8") as handle:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
            used_scenes = set()
            last_scene, rgb = None, None
            try:
                header = json.dumps(metadata, indent=2, allow_nan=False)
                handle.write(header[:-2] + ',\n  "frames": [\n')
                for index, pts_ns, task_ns, scene_index in frame_schedule(timeline, fps):
                    if scene_index != last_scene:
                        frame = renderer.render(timeline.scenes[scene_index].scene).convert("RGB")
                        if frame.size != (width, height):
                            raise ValueError(f"renderer returned {frame.size}, expected {(width, height)}")
                        rgb = frame.tobytes()
                        last_scene = scene_index
                    process.stdin.write(rgb)
                    record = {
                        "frame_index": index, "video_time_ns": pts_ns, "task_time_ns": task_ns,
                        "source_scene_index": scene_index,
                        "source_flip_task_time_ns": timeline.scenes[scene_index].task_time_ns,
                        "source_transition_estimated": timeline.scenes[scene_index].estimated,
                    }
                    handle.write(("    " if index == 0 else ",\n    ") + json.dumps(record))
                    used_scenes.add(scene_index)
                    if progress_callback and ((index + 1) % max(1, round(float(fps) * 60)) == 0 or index + 1 == frame_count):
                        progress_callback(index + 1, frame_count)
                process.stdin.close()
                if process.wait() != 0:
                    errors.seek(0)
                    raise RuntimeError("FFmpeg encoding failed: " + errors.read().decode(errors="replace").strip())
                warnings = list(dict.fromkeys([*timeline.warnings, *renderer.warnings]))
                if pixel_format == "yuv444p":
                    warnings.append("Odd original display dimensions require H.264 4:4:4 to preserve the exact geometry; hardware/browser playback compatibility is lower than the usual 4:2:0 output.")
                unsampled = [i for i, scene in enumerate(timeline.scenes)
                             if i not in used_scenes and scene.task_time_ns < timeline.end_task_time_ns]
                if unsampled:
                    warnings.append(f"{len(unsampled)} scene transitions fall between output frames. All original transitions remain in scene_transitions; increase --fps to represent shorter intervals.")
                handle.write('\n  ],\n  "unsampled_scene_indices": ' + json.dumps(unsampled))
                handle.write(',\n  "warnings": ' + json.dumps(warnings, indent=2) + "\n}\n")
            except BaseException as exc:
                if process.poll() is None:
                    process.kill()
                process.wait()
                if process.stdin and not process.stdin.closed:
                    try:
                        process.stdin.close()
                    except OSError:
                        pass
                if isinstance(exc, BrokenPipeError):
                    errors.seek(0)
                    raise RuntimeError("FFmpeg encoding failed: " + errors.read().decode(errors="replace").strip()) from exc
                raise
        if not overwrite and (output.exists() or sidecar.exists()):
            raise FileExistsError("Output was created while encoding; completed temporary outputs were not installed")
        os.replace(video_tmp, output)
        os.replace(json_tmp, sidecar)
    return output, sidecar


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block_dir", type=Path)
    parser.add_argument("--output", "-o", type=Path, help="MP4 path (default: BLOCK/reconstruction.mp4)")
    parser.add_argument("--fps", default="60", help="Output rate, e.g. 60 or 60000/1001 (default: 60)")
    parser.add_argument("--config", dest="config_path", type=Path, help="Explicit config snapshot for blocks lacking config.json")
    parser.add_argument("--resource-root", type=Path, help="Root containing relocated stimulus resources")
    parser.add_argument("--scene-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), help="Explicit participant-view dimensions when missing from logs")
    parser.add_argument("--crf", type=int, default=18, help="H.264 quality (lower is higher quality; default: 18)")
    parser.add_argument("--preset", default="medium", help="x264 speed/compression preset (default: medium)")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        output, sidecar = reconstruct_block(**vars(args), progress_callback=lambda done, total:
                                           print(f"Encoded {done}/{total} frames ({done / total:.0%})", file=sys.stderr, flush=True))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Reconstruction failed: {exc}\n")
    print(f"Video: {output}\nFrame timestamps: {sidecar}")
    with sidecar.open(encoding="utf-8") as handle:
        for warning in json.load(handle).get("warnings", []):
            print(f"Warning: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
