# Reconstruct a subject display

```sh
python -m reconstruction.reeconstruct_block /path/to/block
```

The script retains the requested spelling, `reeconstruct_block`. Direct execution
with `python reconstruction/reeconstruct_block.py` also works. Install NumPy,
Pillow and CairoSVG from the repository dependencies, plus FFmpeg with `libx264`.
PsychoPy and a connected display are not required.

Supported tasks are `active_foraging` and `rsvp`. The command reads `config.json`,
`event_log.tsv`, `message_log.tsv`, `behavior_log.tsv`, and the original color/shape
TSV and SVG resources. It reuses the repository's stimulus and initiation-cue
renderers and never reruns trial randomization.

Defaults: `BLOCK/reconstruction.mp4` and `BLOCK/reconstruction.json`, 60 fps,
H.264 CRF 18, medium preset, 8-bit 4:2:0, MP4 fast-start. Existing outputs are
protected unless `--overwrite` is supplied. Encoding and frame JSON are streamed;
only complete outputs are installed at the requested paths.

```sh
python -m reconstruction.reeconstruct_block /path/to/block \
  --output /path/to/block/recontructed/reconstruction.mp4
```

The video uses the **original recorded participant-view dimensions**, positions,
and orientation, regardless of the reconstruction computer or monitor. There is
no resizing, letterboxing, or reapplication of the original hardware rotation.
Odd original dimensions require H.264 4:4:4 to preserve the exact size; a sidecar
warning identifies the reduced playback compatibility in that unusual case.

Other options:

- `--fps 60` (also accepts rational rates such as `60000/1001`).
- `--resource-root /path/to/original/repository` for relocated resources.
- `--config /path/to/original/config.json` for old blocks without a snapshot.
- `--scene-size WIDTH HEIGHT` when original subject dimensions are missing.
- `--crf 18`, `--preset slow`, `--ffmpeg /path/to/ffmpeg` for encoding control.

## Timing and the sidecar

The video begins at the first logged visual transition and ends at the last
recorded block timestamp, including a final declared ITI. It retains idle gaps,
timeouts, interruptions and blink delays. Each uniformly sampled video frame
shows the latest scene at or before its task timestamp. Images are not blended,
and the source events are never shifted to make them fit the output frame grid.

The JSON contains one `frames` entry per encoded frame:

```json
{
  "frame_index": 0,
  "video_time_ns": 0,
  "task_time_ns": 6389781010098,
  "source_scene_index": 0,
  "source_flip_task_time_ns": 6389781010098,
  "source_transition_estimated": false
}
```

Indices are zero-based; timestamps are integer nanoseconds. `task_time_ns`
preserves the original task/experiment clock, while `video_time_ns` starts at
zero. Rational arithmetic prevents cumulative timestamp drift. The last frame
may extend past the recorded end by less than one output frame.

`scene_transitions` preserves every source scene, event name, time, and estimated
timing flag. `unsampled_scene_indices` identifies transitions too short to appear
on the requested frame grid. Increasing `--fps` can represent shorter intervals.

## Fidelity limits

This is an event-log reconstruction, not a screen recording. It reconstructs
stimulus identities, positions, actual presentation times, choice phases,
initiation cues, fixation crosses, dots, context symbols and sync phases.
Experimenter overlays and gaze traces are not part of the subject display.

Older active-foraging logs omit pressed/reset initiation-cue flip timestamps.
Pressed feedback is estimated from touch time; reset timing cannot always be
recovered. New recordings log `onset_cue_pressed` and `onset_cue_reset` at actual
swaps. Legacy cue size uses the historical display-relative rule when no resolved
cue size was logged. Text rasterization can differ slightly from the original
operating system and PsychoPy. Startup displays before the first recorded visual
transition cannot be recovered. These limitations appear in `warnings` and stderr.

Use original TSV/SVG resource versions: older blocks have no hashes to prove
whether separately stored resources have changed. Missing essential information
or unsupported visual events produce an error rather than an invented scene.
