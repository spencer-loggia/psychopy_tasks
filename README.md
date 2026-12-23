# Neuro Tasks

Repository layout

- `bin/`: shared presentation, timing, hardware, screen, and TSV logging helpers.
- `task/`: runnable tasks, including `active_foraging.py`, `match2cue.py`, `afc_csc1.py`, `afc_trial_sequence.py`, standalone image/video stimulus tasks, and hardware setup utilities.
- `task/trainings/`: behavior-shaping tasks (touch-and-hold, and future action/fixation training) whose sessions are not experimental data.
- `config_files/`: deployment configurations.
- `reconstruction/`: [subject-display video reconstruction](reconstruction/README.md) for active-foraging and RSVP block logs.
- `test_configs/` and `tests/`: development configurations and automated tests.

Live reward and fixation controls
---------------------------------
The experimenter preview offers compact numeric controls shared by all reward tasks:

| Control | Tasks | Units |
| --- | --- | --- |
| Pump | All juice-reward tasks | Pulse duration in seconds |
| Hold interval | Touch-and-hold | Seconds of continuous contact between rewards |
| Fix interval | Eye calibration and video with eye tracking/reward enabled | Fixation reward interval in seconds |
| Reward interval | Video with reward output but no eye tracking | Seconds between reward onsets |
| Fix radius | Eye calibration | `fixation_window` radius in subject-display pixels |
| Fix radius | Active foraging with fixation gating | `fixation_window_radius` in subject-display pixels; applies next trial |

Click a control to edit; typing replaces the value, Enter confirms, and Esc cancels
without exiting the task. Invalid values leave the editor open with an explanation.
Pump duration and reward interval are validated together: the pulse must remain
shorter than the interval, including when several edits are pending. The display
shows the applied value and a `Next` value until the edit takes effect. Controls and
text entry stay in a reserved 60-pixel bottom strip, or the calibration preview's
existing side gutter, outside the subject-scene image. Video fixation remains fixed
to the full screen and has no radius control.

Trial-based tasks apply changes at the next trial boundary (next clip for video);
touch-and-hold can apply them while waiting for a fresh initiation touch. All pulses
within that trial use the same configured settings. Calibration and continuous
training apply changes between pulses. A changed interval or fixation radius clears
old acceptance history and requires a fresh full interval; a pump-only edit preserves
that history. No edit truncates a pulse already in progress. An explicit
`inter_pump_interval` stays fixed; its omitted default in active foraging and
match-to-cue follows the pump duration.

Every trial behavior row contains `pump_pulse_time` in seconds; touch-and-hold and
reward-enabled video also record `reward_interval`. A video block without reward
output leaves these columns blank. Calibration and continuous training have no trial
rows. Their pulse events still record the requested pulse width.
Active foraging also records the applied `fixation_window_radius` in subject-display
pixels on each trial row (blank when gaze gating is disabled). Edits confirmed during
a trial appear in the next trial's snapshot.

All tasks, including pump-only tasks, write `live_setting` JSON records in
`message_log.tsv`: `initial`, `confirmed`, and `applied` phases. Records identify the
setting, units, old/new values and request ID. The normal `task_time_ns` column records
the original confirmation or effective application time in the experiment clock;
application records also retain `requested_perf_ns`. Superseded or unapplied edits
remain in the confirmation history. Buffered records may be written out of timestamp
order: sort by `task_time_ns` when reconstructing changes. Edits affect the running
block and do not rewrite its source config; saved calibration metadata contains the
last applied interval and radius.

The reusable implementation is `bin/live_settings.py` (`SettingSpec`, `LiveSettings`,
and the `reward_settings` factory) plus `bin/live_settings_ui.py` (`SettingsPanel`).
New tasks supply specs/initial values, pass the model as `live_settings` to
`ExperimenterPreview` and `SessionLogBundle`, and call
`apply_pending(message_logger, on_apply=...)` at an appropriate boundary. The callback
receives the complete setting snapshot and effective performance timestamp; the
returned snapshot supplies behavior-log values. Stop the preview before closing logs.
`PumpPulseControl` remains a compatibility facade for the common reward specs.

Input and rendering run exclusively in the separate preview process. The task tries
the settings lock once without waiting; a busy editor defers the update. Application
performs no preview IPC wait, hardware write, or disk flush. Change confirmations use
a separate ordered queue and are drained at existing log flush points and shutdown,
so the preview's latest-scene mailbox cannot lose them. Trial display deadlines and
in-flight pulse deadlines remain intact.

Touch-and-hold training
-----------------------
Select `trainings` → `touch_and_hold` in the Raspberry Pi interface, or run:

```bash
python task/trainings/touch_and_hold.py --config config_files/trainings/touch_and_hold.json
```

The initial config uses the same dotted checker initiation cue, `[300, -480]` subject-centered
position, palette background, cue size, Gaussian mask, and pressed feedback as
`config_files/csc2/af_classic_eyetrack_20261106.json`. Position conversion,
software screen rotation, and cue construction are shared with active foraging.

- `duration`: trial length in seconds from the first cue touch; `null` removes the time limit.
- `end_on_release`: when `true`, lifting off or moving outside the cue immediately ends the
  trial, including when `duration` is `null`. There is no release grace period.
- `iti`: seconds with the cue hidden after a trial ends, measured from cue removal.
  A fresh touch is required after the cue reappears; holding through ITI does not start a trial.
- `reward_interval`: seconds of uninterrupted cue contact before the first reward and between
  subsequent rewards. Release resets this timer. When `end_on_release` is `false`, recontact
  can earn rewards within the original trial duration.
- With `duration: null` and `end_on_release: false`, the cue remains continuously present,
  there are no trial boundaries or ITIs, and `n` is ignored.
- `n`: number of completed trials; `null` runs until Exit/Escape. The initial config uses
  100 trials, `duration: 5.0`, `reward_interval: 1.0`, `iti: 0.2`, and `end_on_release: true`.
- `pump_pulse_time_seconds`: pulse width (initially 0.275), which must be positive and shorter
  than `reward_interval`. Automatic pulses stop on release or trial end. Reward timing and
  release detection continue during pulses; missed intervals do not produce catch-up rewards.

The simplified active-foraging experimenter preview shows the cue and gaze, subject/trial
progress, completed trials, and automatic/manual reward counts. The shared `rew.` / `r`
manual reward and Exit/Escape controls are available. Eye tracking uses the same settings
and calibration loader as active foraging; it monitors gaze without gating touch rewards.
The initial config enables eye tracking, so standalone runs need a saved calibration or
explicit calibration coefficients; the interface supplies the subject's calibration.

Standalone diagnostic logs default to `logs/trainings/`. Interface runs use their assigned
experiment block directory. Each session includes `training.json` with
`"session_type": "training"` and `"experimental_data": false`, plus event/message logs
and the eye recording when enabled. Bounded trials also have a behavior log with their
pump pulse durations, hold reward intervals, and end reasons. These remain training records, not experimental data.

Experiment Manager
------------------

Launch the touch interface with an interface configuration:

```bash
python interface/touch_interface.py --config config_files/interface/rpi_launch_config.json
```

The interface opens on a root menu with Start Experiment, Debug Mode, Run System Diagnostic, Shell, the context-dependent Rig
Mode/Portable Mode switch, Desktop, and Shutdown actions. Start Experiment opens subject selection. The launch
config's `subjects` object maps each displayed full name to the short subject code used in directory names.
Selecting a subject starts a new experiment under `logs`:

`exp_[subject_code]_[YYYYMMDD]_[incrementing_id]`

**Debug Mode** opens a touch-compatible hardware menu on the experimenter screen, with a fallback to the
remaining connected display if a saved display selector is unavailable. It needs no main display, subject,
eye tracker, camera, network connection, or successful system diagnostic. With a valid dual-display setup,
the configured main-screen mask and static sync bar appear when the manager opens. Mask setup is best-effort:
a missing main display, bad mask configuration, or unavailable touchscreen never blocks Debug Mode.
Experiment configuration validation, mode initialization, and startup code updates remain deferred until
Start Experiment or Run System Diagnostic is selected. Even an unreadable launcher config leaves Debug Mode available.
Missing files, malformed JSON, invalid configuration fields, and unresolvable config paths all leave the
manager's opening menu accessible. A broken screen selector falls back to another valid selector (including
`SECONDARY_SCREEN`), then the detected secondary display or the only connected display. Configured working
directories are not accessed until an experiment, shell, or cleanup action needs them.

The manager can also open without any configuration file:

```bash
python interface/touch_interface.py
python interface/touch_interface.py --debug-mode
```

Both commands support Debug Mode; starting an experiment still requires a valid `--config`.

Tap a **GPIO 0–27** button to drive that BCM GPIO HIGH for five seconds, then LOW, or select **DAQC2 DOUT**
and tap **DOUT 0–7** for a five-second logical ON pulse. DAQC2 outputs are open-drain: ON pulls the terminal
low, and OFF releases it. The **Chip** and **Address** buttons cycle through 0–7; the initial GPIO chip and
DAQC2 address default to 0. Only the selected GPIO is claimed; busy/unavailable pins report inline errors
without disabling other pins. Hardware helpers run with the interface config's `environment.python`, including
the configured virtual environment's packages and executable search path. For the rig this is currently
`/opt/psychopy/PsychoPy-2025.1.1-Python3.10/.venv/bin/python`; shell activation before launching the manager
is not required. The touch menu keeps its own Python environment and does not need `piplates` installed there.

Each hardware backend loads its driver on its helper's main thread. DOUT uses the same `DAQC2DigitalOutputs`
adapter as experiments, calling `setDOUTbit(address, bit)` for ON and `clrDOUTbit(address, bit)` for OFF,
without an extra ADC check. If the configured interpreter cannot start or import that backend's driver,
Debug Mode also tries the launcher's interpreter. A missing or broken environment never prevents the menu
from opening, and a DAQC2 failure does not block GPIO. Per-pin status includes the interpreter actually used.
Returning from Debug Mode releases the helper processes before experiments can start.

**Stop All** cancels this menu's pulses and retries failed OFF commands. **Back** stops outputs before
returning to the launcher; if OFF fails, the menu stays open with the failure visible and retryable. Repeated
taps on an active pin do not extend its pulse. Errors remain local to each pin and can be retried after fixing
the connection. No physical-output state is inferred from a successful driver call; check the signal on the rig.
Optional launcher settings are `debug_mode.gpio_chip`, `debug_mode.daq_address`, and `debug_mode.daq_module`.
The DAQC2 address/module also inherit `system_diagnostic.daq_address` / `daq_module` when supplied.
To enter the same menu directly, add `--debug-mode` to the launcher command above.

For example, Yuri's first experiment on August 13, 2026 is `logs/exp_Y_20260813_001`. The experiment directory
contains:

- `launch_config.json`: a snapshot of the interface launch config.
- `event_name_library.json`: a snapshot of the shared event-name/code library used by its blocks.
- `state.json`: the unique `experiment_id` (UUID), current mutable experiment state, and launch-time Git commit, hostname, OS details, and Python version.
- `blocks.tsv`: blocks in launch order, with human-readable start and end datetimes to the second.
- `clock.json`: the experiment origin (`origin_perf_counter_ns`) and its local wall-clock datetime.
- `blocks/[block_num]_[block_name]/`: the generated config and outputs for each block.

The permanent local log `logs/experiment_history.tsv` sits alongside these experiment directories. It is
excluded from data synchronization and is never removed by cache cleanup. Each row records the experiment
directory name, subject, subject code, local date, experiment number, start/last-update/end times, block count,
completed block count, runtime in seconds, and status. Numbers increase independently for each subject code
and local start date, using one more than the highest recorded number rather than reusing gaps.

Selecting a subject durably reserves its number in this log **before** creating the experiment directory or
starting the tracker. Zero-block experiments, interrupted startup, and unexpected launcher exits therefore
consume their numbers even if their experiment directories are later removed. Updates use a process lock,
atomic file replacement, and file/directory `fsync`; an unreadable history or failed reservation stops startup
instead of silently resetting the counter. Keep this file and its `.experiment_history.lock` sidecar locally.

Summaries are saved at experiment creation, block preparation, block exit, and experiment end, outside the
task's trial loop. Runtime includes time between blocks. `completed_block_count` counts blocks with a recorded
exit, including failed or aborted blocks; `block_count` includes prepared/attempted blocks. The experiment's
`blocks.tsv` records `task_status` and `task_exit_code` for each launch. `completed` is a successful task exit,
`stopped` is an orderly user exit, `failed` covers task and launcher failures, and `running` means the launcher
did not record a finish. A startup failure before any child exits has a blank exit code. `ended` means a
clean experiment end was recorded. `open` means no clean end was recorded and may represent a running,
interrupted, or partially initialized experiment. After an abrupt shutdown, its end time remains blank and
runtime is only the elapsed time through the last saved update, not an inferred shutdown time.

Existing local experiment directories are imported automatically before allocating a new number or pruning
the cache. Their rows have status `imported`; missing summary fields remain blank and available block times
provide only a lower bound on runtime. Experiments already removed locally before this log was introduced
cannot be reconstructed from local files alone.

`blocks.tsv` has the fields `block_name`, `block_num`, `block_id`, `experiment_id`, `subject`,
`start_time`, `end_time`, `out_dir`, `task_status`, and `task_exit_code`.
Every experiment and prepared block receives a new UUID. Each block directory saves both IDs in
`block.json` and the generated `config.json`, before acquisition starts. The UUIDs identify runs across
devices; the existing sequential numbers and directory names remain unchanged.
`block_name` is the task config's `config_name`, falling back to the interface button name for a task with no
source config. A row is written with a blank `end_time` before the subprocess starts and is updated when it exits,
so an interrupted or failed block remains visible in the experiment record. `start_time` and `end_time` use
`YYYY-MM-DD HH:MM:SS` (with a UTC offset when the origin is timezone-aware), derived from the experiment
origin. These describe launcher preparation and subprocess exit; precise task boundaries are in each block
event log.

Both Raspberry Pi launch configs also synchronize experiment boundaries with the tracker Pi:

```json
"eye_tracker_experiment": {
  "enabled": true,
  "start_timeout_s": 15.0,
  "uart": {"device": "/dev/ttyAMA10", "baud": 460800}
}
```

Selecting a subject queues UART `START_EXPERIMENT` (code 6) with the selected full name
(for example, `Yuri`, not its directory code `Y`), the numeric ID allocated for the local
experiment directory (`007` sends number `7`), and the experiment start datetime converted
to Unix UTC nanoseconds. When a task block starts eye tracking, its `START_TRACKING`
(or `START_TRACKING_MODE` with an explicit video policy)
command carries the local `block_num`, including calibration tasks and gaps from blocks
without eye tracking. For example, local `blocks/3_fixation/` corresponds to tracker
`blocks/3/`. Directory names retain each device's format; the tracker uses the full subject
name, UTC date and an additional start time in its experiment name.
After each acknowledged start, the same UART connection sends `SET_EXPERIMENT_ID` (code 9)
or `SET_BLOCK_ID` (code 10) with the matching UUID. Startup succeeds only after this packet is
also acknowledged. This applies to explicit recording starts as well as tracking starts.
The tracker saves the experiment UUID in `state.json` and both IDs in the block's `identity.json`.
End Experiment or closing the launcher queues `STOP_EXPERIMENT`
(code 7), which asks the tracker to flush recording and close its experiment. The tracker
must run its `pi_tracker.py CONFIG` interface with permission to set its system clock;
standalone `run`/`preview` services do not implement these experiment commands. Subject
names must match `[A-Za-z0-9][A-Za-z0-9_.-]{0,31}`; unsupported names produce a warning
and are never silently rewritten.

Use the matching tracker version supporting numbered starts and UUID commands. The number occupies little-endian
uint32 header bytes 12–15 of the existing 64-byte protocol v1 packet. Older trackers reject
this field. An existing experiment number for the same subject and UTC day is rejected;
a numbered tracking start replaces that block's directory on the tracker. Retries reuse
the identical packet and sequence so a lost acknowledgement does not restart or replace
the block again. An ID retry resends only the ID packet. UUID commands carry the 16 UUID bytes
in canonical byte order at offsets 24–39, with zero padding at 40–59; packet size, version,
subject capacity, and telemetry remain unchanged. Older receivers reject the new commands,
so update the tracker before enabling acquisition with this client.
Standalone task launches and launches with experiment synchronization
disabled retain automatic tracker numbering. `uart.manage_tracking: false` remains poll-only.

These commands run in order on a background worker. START is queued once the experiment's
number and required files exist, before Git and interpreter metadata probes (which can each
take five seconds). State commands retry a missing/invalid acknowledgement after
`uart.response_timeout_s` (0.25 s), plus a 0.02 s retry delay, using the identical packet.
Only the final normal attempt waits the full action timeout: 15 seconds for experiment start
(`eye_tracker_experiment.start_timeout_s`), or 10 seconds for other state commands
(`uart.state_timeout_s`). With retries enabled, a final timeout triggers one additional short exchange using the
identical request and sequence to retrieve a cached acknowledgement without restarting acquisition.
With the default one retry, each experiment start or ID command waits at most
about 15.52 seconds on the transport, and a single dropped request can be resent after
about 0.27 seconds instead of 15 seconds. When omitted, the start timeout is the greater of
15 seconds and `uart.state_timeout_s`. `uart.state_retries` controls the number of retries;
zero disables the short retry window and waits the full action timeout on the first attempt.
The UART is closed after each start/ID exchange or stop command. Task eye acquisition waits for the experiment-start
handoff in its own worker, so the launcher and task rendering remain responsive.
If experiment start is not confirmed, task eye acquisition stays off for that experiment
to avoid writing numbered blocks into a previously active tracker experiment.
Missing hardware, rejected commands, unexpected status flags, or recording failures write warnings
and show nonmodal diagnostics. Before presentation, an enabled task eye tracker must confirm
active tracking/configuration and (when expected) recording, plus fresh camera telemetry and
healthy local eye CSV acquisition. A blink or missing pupil does not block readiness. Transient
missing tracking/recording flags during startup are allowed to settle; health errors and sustained
communication failures remain visible.
If acquisition cannot be confirmed, a blocking **Eye acquisition unavailable** dialog appears on
the experimenter screen. **Cancel block** is the default; closing/Escape also cancels. Only an
explicit **Continue without confirmed eye data** choice allows that block to proceed, and the
choice is recorded in `message_log.tsv`. The worker may recover later, so accepted blocks can
contain partial eye data. This gate also applies when the sync bar is disabled.
Command acknowledgement requires a checksum-valid reply with the exact request sequence
and status `OK`. The `ERROR` flag separately reports tracker health: it does not undo a
successful command acknowledgement. An acknowledged active experiment releases task
startup even if a health warning is present; unsafe gaze still remains invalid. Missing
ACKs are reported as unconfirmed outcomes, since the remote action may already have run.
Noise, damaged/truncated replies, late duplicate ACKs, and uncorrelated sequence-zero
errors are skipped while waiting for the matching reply, within the transaction timeout.
The UART stays in raw, non-echoing mode between owners so a late reply cannot echo back
to the tracker. Closing explicitly releases exclusive ownership before the next task.
An isolated lost telemetry reply invalidates gaze immediately and is retried; three
consecutive failed polls produce a communication warning (non-transient errors warn
immediately). Any successful poll resets that consecutive-failure count.
Repeated warnings of the same kind are suppressed within each session. Missing recording
does not invalidate otherwise valid gaze, but stopped, unconfigured, calibrating, stale,
or error telemetry is unusable. Local eye CSV failures also warn without aborting the task.

Experiment START/UUID/STOP diagnostics are automatically appended to **`eye_tracker_uart.log`**
in the local experiment directory. The trace includes queue wait, command name, request sequence,
timeout budget, retries, UART submission/response times, status/flags, and whether block tracking
was authorized. It uses a scoped logger without enabling high-volume POLL logging. If the trace
file cannot be opened, acquisition still runs and diagnostics fall back to Python logging.
Timeout/rejection dialogs identify the command, distinguishing `START_EXPERIMENT` from
`SET_EXPERIMENT_ID`. INFO logging for `bin.eye_tracker_wire.controller` can also be enabled for
standalone/task command diagnosis. Submission of 64 bytes is not proof of remote completion;
a matching successful acknowledgement confirms the action.

A tracker can visibly enter an experiment while the task computer reports startup failure:
startup requires **both** `START_EXPERIMENT` and `SET_EXPERIMENT_ID` acknowledgements. If either
is unconfirmed, the task worker deliberately sends **no `START_TRACKING`** for that experiment.
The block warning identifies this handoff failure and points to the experiment UART trace.
STOP uses an independent command, so a successful close followed by a successful new experiment
is consistent with this failure sequence; it does not prove that the first block command was lost.
The final identical-request retry can recover a lost final ACK, but not an explicit rejection or
an outage that lasts beyond all attempts.

When investigating a first-experiment-only failure, retain this trace from both the failed and
successful experiments, plus the tracker's saved experiment `state.json` (`git_commit` and
`git_dirty`). Those fields identify the tracker launcher build at startup, even if its checkout
was updated later. One confirmed older-server cause, fixed in companion `eye_tracker` commit
`9334243`, was rejection of `SET_EXPERIMENT_ID` while replacing an already-active experiment
triggered data synchronization. The experiment had already opened, but its ID handshake failed;
the cached rejection survived identical retries. That cause requires an already-active tracker
experiment and enabled data sync; a timeout instead requires examining the recorded command and
elapsed time. Cold camera initialization cannot delay `START_EXPERIMENT` in the current tracker:
the camera opens later, on tracking start.

The tty uses nonblocking writes and raw 8-N-1 with no flow control or deliberate pre-send sleep.
Quiet-mode preparation and experiment-number reservation still precede experiment creation;
pending earlier STOP commands must finish before the next START. Task recording starts
with tracking. `eye_tracking.record_video` selects whether that block saves eye video;
when omitted, the tracker uses its `record_on_tracking` default.

Experiment synchronization defaults to disabled when this launcher section is absent;
set `enabled` to `false` (or `uart.simulate` to `true`) for hardware-free operation.
With synchronization enabled, the interface's **Shutdown** button also sends binary UART
`SHUTDOWN` (code 8), even after End Experiment has returned to the root menu. It runs
after data cleanup is accepted and after any queued experiment commands. The interface
stays responsive while awaiting the matching `SHUTTING_DOWN` acknowledgement or the
configured timeout/retries, then requests local power-off. Tracker failures show a warning
and still allow local shutdown; cancelling data cleanup sends no shutdown command.
The tracker acknowledgement confirms application cleanup and acceptance of the request,
not that its operating system has finished powering off. The tracker process must have
permission to request system power-off.
The launcher UART device/baud must match the task's UART settings and physical wiring.
Experiment start opens the tracker session; each eye-enabled task still controls tracking
through `START_TRACKING` / `STOP_TRACKING`.

### `config_name` convention

`config_name` is a stable analysis-family identifier, not a unique name for one configuration or run. Assign the
same value as broadly as possible to tasks whose trial records have compatible meanings and would normally be
pooled for analysis. For example, all active-foraging configurations in the same analysis family should retain
one `config_name` across sequential and simultaneous presentation, memory and non-memory variants, different AFC
counts, stimulus durations, other timing values, and display changes. Downstream analysis should distinguish
those variants with their specific config fields (for example `sequential`, `is_memory`, `num_afc`, or
`duration`) from the block's generated `config.json`. Subject names, dates, rig names, and labels such as
`test`, `memory`, or `delay` should likewise not be added merely to make the name unique. Use a different
`config_name` only when the task's trial meaning or fields are incompatible enough that its trials should not be
combined with the existing family. Config filenames and interface menu labels can remain specific and descriptive.

The launch config must contain `subjects`, `tasks`, and `initial_state` objects. `initial_state` is copied into
`state.json`, then its `subject` field is set to the selected full subject name. The manager also sets
`git_commit` to the full Git `HEAD` commit ID from the launcher's working directory at experiment creation
(for example, `99a093fc8a4d9e392a63f53da7472f82b4fe3f4e`). This value remains fixed through block and
calibration updates; it identifies the commit, not uncommitted edits. It is `null` if Git or a committed
checkout is unavailable. Existing experiment records are not backfilled with today's commit.

The top-level launcher option `external_aquisition` indicates that external acquisition is possible;
it defaults to `false` and does not itself mark an experiment as having external data.
When enabled, selecting a subject after **Start Experiment** opens a touch-sized blocking dialog:
"Does this experiment need external data acquisition?"

- **Yes:** saves `associated_external_data: true` in `state.json`. A separate blocking confirmation
  asks that external recording is running before the first block is prepared or launched.
  **End Experiment** requires confirmation that external recording has stopped and its data is saved
  and uploaded.
- **No:** saves `associated_external_data: false` and skips both follow-up confirmations.
- **`external_aquisition` false or omitted:** saves `associated_external_data: false` and shows none
  of these questions.

Both recording reminders
use `subject_name_YYYYMMDD_NNN`, with the full subject name, the experiment's local start date, and its
three-digit experiment number, for example `Yuri_20261112_001`. Escape, closing a dialog, or Cancel
cancels the pending start/launch/end action; a cancelled recording confirmation is shown again on retry.
The hardware choice applies to all blocks, including loops, and is asked only once per experiment.

The manager also captures these launch-time fields once and preserves them through state updates:

- `hostname`: the local machine's hostname.
- `os_details`: `system`, kernel `release` and `version`, `machine` architecture, and a human-readable
  `platform` string. Linux also includes `distribution` fields from `/etc/os-release` (or its system fallback)
  when available.
- `python_version`: the full `sys.version` string, including build/compiler details, from the task
  interpreter configured by `environment.python`. If no interpreter is configured, it uses the launcher's
  version. If the configured interpreter cannot be queried within five seconds, the field is `null`.

Eye calibration uses this initial state shape:

```json
{
  "subject": null,
  "eye_tracker_calibration": [
    {
      "x_scale": null,
      "y_scale": null,
      "x_offset": null,
      "y_offset": null,
      "task_time_ns": 0
    }
  ]
}
```

After every block, the manager checks its directory for `calibration.json`. For each top-level field that also
names a list-valued state field, the calibration object must contain all fields in that state's most recent entry
except `task_time_ns`. The manager then appends those values and supplies `task_time_ns` in integer nanoseconds
from experiment start. Extra calibration metadata is ignored. This generic matching rule allows future calibration
histories to be added to `initial_state` without adding task-specific manager code.

Accepted gaze calibrations are also saved locally per full subject name in
`logs/.subject_calibrations/`. This cache is excluded from data sync and experiment deletion.
Each new experiment starts with that subject's latest accepted calibration, selected by experiment
date/number and then block number. It preserves all twelve quadratic coefficients and the complete saved
metadata, including the gain anchor and axis directions. The experiment keeps its own
`initial_eye_calibration.json` snapshot, so later calibration updates cannot change its starting settings.
Subjects without a saved calibration continue to use the launch config's initial values.

Existing local block calibrations are imported into this cache on experiment startup and before sync
cleanup. Interrupted `calibration_recovery.json` files and runs without a completed calibration do not
replace the last accepted calibration. A cache-write failure prevents cleanup from deleting experiments.
Calibrations whose experiment folders were already deleted before this feature was installed must be
restored from their archived experiment folders or recalibrated. This cache stores the task Pi's gaze
mapping; the tracker Pi manages its pupil-image calibration separately.

Before each block, the manager creates its output directory and writes `config.json` there. It copies the task
config from its original source at block launch time, sets `config_name`, `output_dir`, and the full-name `subject`, copies
other non-list state fields except the experiment's `git_commit`, `hostname`, `os_details`, and `python_version`
metadata, and flattens the newest entry from every list-valued state field into top-level config fields, excluding
history timestamps. It never injects the calibration-history lists themselves. The task subprocess is
then launched with `--config` pointing to this generated file. Before saving, known inactive settings are
removed according to the task and its effective configuration, after all state and launcher overrides.
For example, uniform placement omits circle geometry; disabled self-initiation omits cue/hold settings;
disabled gaze gating, tracking, and sync omit their dependent settings. Active-foraging subject maps
retain only the selected subject's entry. The saved file remains runnable, and source configs are unchanged.
Unknown task scripts and extension settings are preserved. The experiment's `launch_config.json` likewise
omits details for disabled video recording, experiment eye tracking, and sync, while retaining task menus
and initial state as experiment provenance.

Interface task entries can be nested into menu pages. A normal leaf has one launch script and an optional config:

```json
{
  "launch": "task/active_foraging.py",
  "config": "config_files/csc2/example.json"
}
```

A loop leaf uses equal-length `launch` and `config` lists:

```json
{
  "launch": ["task/active_foraging.py", "task/active_foraging.py"],
  "config": ["config_files/csc2/classic.json", "config_files/csc2/memory.json"],
  "order_mode": "sequential",
  "n_iters": null
}
```

`n_iters` counts launched blocks, not complete passes through the list. `sequential` wraps to the first item after
the last; `random` samples one item independently for each block. `null` runs indefinitely, while a non-negative
integer limits the number of blocks. A natural block completion (exit `0`) advances the loop. A user exit stops the
current block and its loop immediately.

The subject and task option area scrolls with a mouse wheel (including X11 Button-4/5 wheel events) or by dragging
vertically with one finger. A touch drag must move at least 12 pixels before it becomes a scroll, so a normal tap
still activates its button while a swipe does not accidentally launch it.
All menus also support the Up and Down arrow keys to move the blue selection outline and Enter to activate the
selected button. Selection wraps at the ends of the menu and scrolls into view automatically, including on subject
selection and nested task pages. Mouse and touch controls remain available.

The root menu and top-level task menu both have a Shell button. On the Raspberry Pi it opens a new LXTerminal on
the experimenter display, starts in `environment.working_dir`, and activates the virtual environment containing
`environment.python`. The top-level task menu also has an End Experiment button. It closes the current experiment
and returns to the root menu; Desktop, Shutdown, and mode switching are available only from that root menu.

Data synchronization
--------------------

The interface config's `remote_data_url` is the NFS-backed storage root. The contents of the local `logs`
directory, except the permanent experiment history and its sidecars, are copied into
`remote_data_url/experiments/`, not directly into the storage root. Cleanup runs when
**End Experiment** is pressed and before shutdown; it does not run at startup or after individual tasks or blocks.
Cleanup checks both `remote_git_url` and `remote_data_url`, including that the data root is a mounted, non-empty NFS
filesystem. An unavailable remote, failed operation, or timeout is logged and normal interface operation continues,
with local experiment data left untouched unless synchronization completes successfully.

When storage is available, the launcher uses `rsync --archive --timeout=30 --progress --no-owner --no-group`
with root exclusions for `experiment_history.tsv` and `.experiment_history.*` to copy the contents of `logs`.
In addition to rsync's own I/O timeout, the launcher stops a transfer after 60 seconds
without progress; active transfers have no total-duration limit. Owner and group metadata are intentionally not
preserved because NFS root-squashing commonly rejects those changes; experiment contents, timestamps, permissions,
directories, and symlinks are still preserved. A modal progress window prevents tasks from launching during the copy
and offers **Cancel Sync**. Cancelling aborts the current operation without removing local data; during shutdown, it
also cancels shutdown. Any rsync failure retains every local experiment. Before copying, any previous
`.upload_complete` markers are removed from the destination experiments being synced. These markers are excluded
from rsync so a local marker cannot signal completion early. After rsync succeeds, an empty file named exactly
`.upload_complete` (no additional extension) is created in each synced experiment directory on remote storage.
Marker operations have a 30-second timeout; a failure retains all local experiments and reports sync failure.
After a fully successful copy and marker creation, all but the
most recently modified experiment are removed from the local cache. Their names and numbers must first be saved
in the permanent local history; a history read/write failure prevents pruning. The history remains in `logs`
alongside the retained experiment. Generated data directories, including this local history, are excluded by
`.gitignore`.

Code updates use `remote_git_url` from the same interface config (normally an NFS-mounted repository path). When
Start Experiment or Run System Diagnostic first passes setup, the launcher makes a bounded update attempt;
a failure or timeout is logged without preventing experiment selection. Each later cleanup also runs
`git reset --hard` and pulls from that explicit URL before data
synchronization starts.

Cleanup reports data copying and code updating separately. A failed Git update can therefore report
**Data sync completed. Code update failed.** without implying that the data drive is unavailable.
The report includes the destination and actual command/probe errors, including rsync errors captured before
a timeout. Reports are appended locally to `logs/interface_sync.log`, so they remain available when the
remote is unavailable. Startup code-update failures are also recorded there and shown in the status bar.

End Experiment keeps the cleanup summary visible on the root menu and shows details if either operation
fails. Before shutdown, the details dialog offers **Retry**, **Shut down anyway**, and **Cancel shutdown**.
Escape or closing this dialog cancels shutdown. Interface error/warning dialogs support arrow keys to select
a button, Enter or keypad Enter to activate it, and Escape to dismiss. The same keys work in the sync-cancel
dialog and the separate nonmodal eye-tracker warnings. The acquisition-readiness confirmation
described above blocks presentation until the operator chooses whether to continue.

Run System Diagnostic uses the configured `environment.python` interpreter and does not create an experiment or
block. It checks that PsychoPy can import, `lgpio` can open the header GPIO controller, and the Pi-Plates DAQC2 driver can read the
board supply voltage on ADC channel 8. It creates the GL/window stack on worker cores, waits until the launcher has
uncovered and released the main window, then pins the timing process to CPU 0. The diagnostic reads the resolved
main output's starred active-mode refresh rate from `xrandr`, requests blocking vsync, confirms that the X11/GLX
driver stored swap interval 1, and records 120 low-overhead PsychoPy flip intervals. PsychoPy's implicit
constructor timing test is disabled; the reported observed rate comes from this same controlled flip population
and is never substituted for the main output's xrandr hardware rate. When `GLX_OML_sync_control` is available, the
report also includes GLX retrace and completed-swap deltas. The flip-lock check passes when at least 90% of those
intervals match one hardware refresh and the median interval also matches the expected frame period. The
completion dialog always includes the monitor refresh rate (or `unavailable`) and a
per-check list, followed by explicit errors for failed checks. If native fullscreen placement fails but a window
exists, vsync and flip timing still run. Results on an identified different output are labeled
`WRONG-OUTPUT TIMING ONLY` and use that output's independently queried xrandr rate. An unmatched window uses the
main output's rate only as an explicitly labeled fallback reference. Only window-creation failure skips timing.

The DAQC2 check uses board address 0 by default. A rig with a different address or module name can set optional
top-level launcher settings:

```json
{
  "diagnostic": {
    "daq_address": 0,
    "daq_module": "piplates.DAQC2plate"
  }
}
```

Experiment-managed task/subprocess policies:

- Every launchable script must accept `--config`. This includes setup utilities, even if they use only a few fields.
- Natural completion returns process exit code `0`. Escape, an exit button, Ctrl-C, or another explicit user stop
  returns `130`. Other nonzero codes mean failure. The manager stops a loop for either a user stop or failure.
- Each block saves task stdout/stderr (including worker errors and tracebacks) to `process.log`. Output goes
  directly to disk with Python buffering disabled, so long blocks cannot fill a launcher pipe or an in-memory
  output buffer. Failure dialogs identify this file. After an unexpected task exit, the launcher also
  prints the full saved output to its shell, including native errors, thread dumps and Python tracebacks.
  Successful completion and normal user exits do not replay the log.
- Tasks using `SessionLogBundle` automatically write directly into the manager-created block directory when the
  manager sets `NEURO_TASK_SESSION_DIR`; they must not add another session directory.
- The manager sets `NEURO_EVENT_NAME_LIBRARY` so block event-code exports are resolved from the experiment's
  snapshot rather than a subsequently edited repository file.
- Manager-generated block configs force `fullscreen=true`; portable windowed runs remain a standalone debugging
  option and are not used by the Raspberry Pi interface.
- A state-producing task writes `calibration.json` in its block directory. Its top-level keys are state-field names,
  and each value is an object containing at least the subfields declared by that state history.
- When main-input masking is enabled, a task must signal readiness after its subject window exists but before
  timing-sensitive work. The call waits for the launcher to remove the curtain; the task then activates the
  window. `bin.utils.setup_task_window()` is the privileged and mandatory entry point for every subject-facing
  task window. Task code must never construct `visual.Window`, resolve its own main output, or call
  `setup_window()`, `initialize_psychopy_window()`, or `open_psychopy_window()` for the subject window. This one
  path owns canonical selector resolution, launcher readiness, Pyglet output binding, refresh synchronization,
  native activation, and final realized-rectangle verification. On Linux it also makes the resolved subject
  output XRandR-primary, confirms swap interval 1 on that drawable, and restores the previous primary output when
  `bin.utils.close_task_window()` closes it. Every subject task must use this matching setup/close pair.
  Secondary calibration controls use the shared `ExperimenterPreview` process.
  The diagnostic and preview process are the only other low-level window-factory users. `tests/test_screen_path_policy.py` enforces this invariant for every current task and
  rejects future direct window-factory bypasses.

Image stimuli use `bin.image_stim.make_image_stim()` on both displays, including the shared task, preview,
and video helpers. PsychoPy 2025.1.1 allocates an OpenGL display list and `_pixbuffID` buffer per image,
but its destructor omits the list and its texture cleanup checks the differently capitalized `_pixBuffID`.
Repeated trials and preview updates can therefore exhaust graphics resources during long blocks even when
Python collects the old images. The shared factory releases all image handles in their owning context and
makes repeated cleanup safe. Window and image automatic PsychoPy logging default to disabled; the task's
explicit event, message, and behavior logs remain the recording source. See the pinned
[ImageStim implementation](https://github.com/psychopy/psychopy/blob/2025.1.1/psychopy/visual/image.py) and
[texture cleanup implementation](https://github.com/psychopy/psychopy/blob/2025.1.1/psychopy/visual/basevisual.py).

X11 Main-Screen Idle Masking
----------------------------

On a dual-screen Linux/X11 rig, the experiment manager can prevent touches on the monkey-facing main screen from
moving the desktop pointer or taking focus while the interface is idle. Configure these top-level launch-config
fields:

```json
{
  "screens": {
    "main": "HDMI-1",
    "experimenter": "DSI-1"
  },
  "mask_main_inputs": true,
  "screen_mask_rgb": [174, 165, 163],
  "sync_bar": {
    "enabled": true,
    "sync_pin": 18,
    "height": 20,
    "interval_mean_seconds": 1.0,
    "interval_variance_seconds": 0.2
  },
  "main_touchscreen_xinput": "Exact XInput Touchscreen Name"
}
```

- `mask_main_inputs` defaults to `false` and must be a JSON boolean.
- `screen_mask_rgb` sets the idle main-screen mask color using three integer RGB channels in 0–255;
  it defaults to `[0, 0, 0]` (black).
- An enabled top-level `sync_bar` adds five static black/white rectangles to the mask at the
  subject's visible top, using the same height and rotation as task bars. It stays in phase 0
  between blocks for checking camera views, without scheduled transitions or GPIO output.
- When `mask_main_inputs` is `true` and the resolved main and experimenter displays differ, `main_touchscreen_xinput` is required.
  It must be the exact stable device name reported by `xinput list --name-only`; numeric XInput IDs are rejected
  because they can change after reboot.
- When both screen selectors resolve to the same display, masking is skipped completely for debugging and
  `main_touchscreen_xinput` is not required.
- Masking requires Linux with a real X11 `DISPLAY`. It intentionally does not support Xwayland.

When the manager opens with a valid dual-display mask configuration, it runs `xinput disable` only for that named touchscreen and covers the main
display with a fullscreen window colored by `screen_mask_rgb`. The experimenter touchscreen and physical mouse are not modified. A task
subprocess creates its main window, then emits a private readiness marker. The manager removes the mask window,
maps the touchscreen to the resolved main RandR output with `xinput map-to-output`, enables it, and acknowledges
release. The task waits for that acknowledgment and then activates its window before beginning timing-sensitive
work.
After every block—including errors and user exits—the manager disables the touchscreen again, restores the configured
mask and static bar, and returns focus to the interface. Choosing **Desktop**, closing the interface window, or otherwise
leaving the interface normally re-enables the touchscreen before exit.

Experiment Quiet Mode
---------------------

The Raspberry Pi launcher enables `experiment_quiet_mode` when a subject is selected and restores normal activity
when **End Experiment** is pressed or the interface exits. While active, the launcher does not perform its network
time check or `git pull`, hides itself while a task owns the displays, and blocks without polling once the task
window is ready. It also stops active systemd maintenance timers for APT updates, man-db, log rotation, filesystem
trimming/scrubbing, cron/anacron, and time synchronization. Only units that were active are restarted.
Task-owned workers, preview processes, hardware services, networking, input, logging, and the window manager are not
stopped.

Set `"experiment_quiet_mode": true` in the launcher config to use the maintained unit list. A rig can replace it
with an explicit list:

```json
{
  "experiment_quiet_mode": {
    "systemd_units": ["cron.service", "apt-daily.timer"]
  }
}
```

The interface user must be root or have non-interactive `sudo` permission to start and stop the listed units. If
quiet mode cannot be entered, experiment creation fails instead of silently running without the requested guard.
An already-running APT update is not terminated; experiment creation waits by failing clearly until that package
operation finishes.

If input remapping fails after a task starts, the manager stops that task, restores the guarded idle state, records
the block end, and reports the launch failure. An exact touchscreen name is rig-specific; enable masking only after
copying the name from that rig's `xinput list --name-only` output.

Behavioral Terminology
----------------------

- A `block` is a contiguous chunk of an experiment dedicated to one task and stimulus type. Blocks are experiment-level units and are not repeated choice cycles inside a task.
- A `trial` is one complete behavioral cycle. In active foraging this is initiation cue, option presentation, choice, reward or timeout, and the inter-trial interval. In match-to-cue it is initiation cue, match cue, delay, option presentation, choice, and inter-trial interval. In standalone image and video tasks, one presented image or clip is one trial.
- An option presentation within an AFC trial is represented by its frame-flip event. It does not receive a separate numeric identifier.
- `trial_num` identifies the enclosing trial for every task.

Logging Output
--------------
When run directly, tasks write session outputs into a dedicated run directory under the configured `output_dir`
(normally `./logs`):

`L_[YYYYMMDDHHMMSS]_[task_name]_[config_name]`

When run by the experiment manager, the same files are written directly into
`exp_.../blocks/[block_num]_[block_name]`; no `L_...` directory is added.

Each session directory contains the applicable files from this set:

- `block.json`: the block UUID and enclosing experiment UUID (null for standalone tasks)
- `event_log.tsv`
- `message_log.tsv`
- `behavior_log.tsv` when the task records trial-level behavior
- `event_code_library.json`
- `calibration.json` when the task produces runtime state that can affect a future block or task

`calibration.json` is the project-wide filename for optional runtime task output that may affect future experiment
state. It must be written inside the task's session directory. Tasks that do not produce such state do not create
the file.

The repo also includes a shared checked-in `event_name_library.json`. It is the repo-wide source of truth for event names, codes, event types, and descriptions across tasks. Not every event in that file is used by every task.

All task timestamps use **`task_time_ns`**, integer nanoseconds relative to one experiment origin:
`time.perf_counter_ns() - origin_perf_counter_ns`. The manager captures that origin once at experiment
creation and passes it to every block through `NEURO_EXPERIMENT_ORIGIN_PERF_NS`. It never resets at a
block boundary, and includes gaps between blocks. A standalone task creates one origin for its run.
Flip callbacks, GPIO writes, and input detection capture native `perf_counter_ns()` values. APIs that
supply float seconds are converted against this same origin; durations, reaction times, and
media-relative positions remain in seconds. Nanosecond units do not imply
nanosecond hardware accuracy. Camera timestamps retain their separate, unsynchronized device clock.

`event_log.tsv` is the deployment-facing timing log shared across tasks. Columns:

- `trial_num`
- `requested_task_time_ns`
- `task_time_ns`
- `event`
- `event_code`
- `event_type`
- `requested_duration`
- `sync_transition_num`
- `sync_phase`

Common event-log rules:

- `requested_task_time_ns` records when a refresh-locked flip or hardware change was submitted. For `sync_bar_flip`, it records the sampled target display time, preserving any deferral to protect task timing. It is blank for events that have no separate request time.
- `task_time_ns` records the observed flip, interaction, or individual output write, in integer nanoseconds on the experiment clock.
- `event_type` is one of `frame_flip`, `interaction`, `signal`, or `lifecycle`.
- `sync_transition_num` starts at 1 for each block and increments on each displayed sync inversion,
  across all trials and video clips. `sync_phase` records the resulting pattern: 0 is black/white/black/white/black;
  1 is white/black/white/black/white, read left to right from the subject's perspective.
  Both fields appear on the visual transition and its corresponding GPIO event, and are blank for other events.
- The first data row is `block_start` (code 1), captured as the task opens its log bundle. The last is
  `block_end` (code 2), captured once when the task closes the bundle, before log draining and eye-tracker
  shutdown. Both use native `perf_counter_ns()` captures, type `lifecycle`, and a blank `trial_num`.
  Cleanup on normal completion, user exit, and Python exceptions closes the log; a forced kill or power loss
  cannot supply an exact end timestamp and can leave `block_end` absent.
- Frame-flip times are captured in the first task `callOnFlip` callback, before GPIO callbacks and
  post-flip processing. The request is captured immediately before `win.flip()`. A backend without
  `callOnFlip` falls back to the time immediately after `flip()` returns. These are software observations
  near the swap, not measurements of physical pixel illumination.
- Touch/click presses use PsychoPy's buffered event time when available, mapped onto the performance
  clock using a bracketed `clickReset()` anchor. This preserves a press dispatched during a blocking
  flip. Without a usable buffered time, the timestamp is captured immediately after `getPressed()`,
  before position lookup, hit-testing, or logging. Hold release records the first missing-touch detection,
  even when the release is confirmed later by a grace period. Input dispatch and polling still limit
  accuracy; see [PsychoPy's mouse event implementation](https://psychopy.org/_modules/psychopy/event.html).
- Each GPIO sync edge retains the standard two columns: `requested_task_time_ns` immediately before
  `gpio_write()` and `task_time_ns` immediately after it returns. The timestamp is taken at the individual
  HIGH or LOW write, **never after waiting for the pulse duration**. Sync bar signals are scheduled on
  the display flip callback. DAQC2 writes use the same before/after capture convention. Deferred log writing
  preserves these captures and does not substitute a flip, queue-drain, or file-write time.
- Output timestamps measure the host write call, not electrical feedback. lgpio's pulse worker is
  [software timed](https://github.com/joan2937/lg/blob/master/lgPthTx.c); validate physical GPIO/display
  alignment with an external recording and photodiode when measuring hardware latency or pulse width.
- Frame-flip events describe actual display flips. Explicit lifecycle events can mark behavioral
  interval boundaries while the display remains unchanged. Zero-duration interval no-ops are not logged.
- `requested_duration` is in seconds and always retains the exact configured request, not the nearest frame-achievable duration. It is blank only when no duration was requested.

`event_code_library.json` is generated per session as the minimal subset of `event_name_library.json` that was actually used in that run. It includes:

- integer event code
- event name
- event type
- verbose description

`message_log.tsv` is the non-timing log shared across tasks. Columns:

- `task_time_ns`
- `level`
- `message`

Message timestamps use the same experiment-wide `task_time_ns`. Allowed levels are `INFO`, `WARN`, and `ERROR`.

`behavior_log.tsv` is task-specific. Every behavior log includes `trial_num` so behavior rows can be aligned with `event_log.tsv`.
Initiation timestamps use `initiation_task_time_ns`. Video behavior uses `first_frame_task_time_ns` and
`last_frame_end_task_time_ns`; `video_frame_timing.tsv` uses `requested_task_time_ns`, `expected_task_time_ns`,
and `task_time_ns` for submission, planned, and realized flips.

Network Events
--------------
Enable publishing in a task config or at the top level of the launcher config:

```json
{
  "send_network_events": {
    "enabled": true,
    "port": 5556
  }
}
```

An explicit launcher `send_network_events` value overrides the task/state value in every block.
Without a launcher override, each task's settings apply. Sending defaults to disabled.
`"send_network_events": true` is also accepted and uses the defaults: port `5556` and
`bind_address: "*"` (all local network interfaces). Set `bind_address` inside the object to a
specific local address if needed. Ports must be integers from 1 to 65535; port 5556 avoids the
elevated permissions often needed for ports below 1024. Simultaneous publishers on one computer
need different ports; publishers on different computers can use the same port.
PyZMQ is included in `requirements.txt` and is imported only by enabled sessions.

The task binds a **PUB** socket. A collector connects a **SUB** socket to one or more task
endpoints; multiple collectors can subscribe to the same publisher. Each message is a single
UTF-8 JSON object. No application acknowledgment, receipt check, or delivery retry is used.
Start the collector before starting a block, replacing these example addresses/ports with the
task computers' addresses and configured ports:

```python
import zmq

context = zmq.Context()
receiver = context.socket(zmq.SUB)
receiver.setsockopt(zmq.SUBSCRIBE, b"")  # receive every message
for endpoint in ("tcp://192.168.1.100:5556", "tcp://192.168.1.101:5557"):
    receiver.connect(endpoint)
try:
    while True:
        print(receiver.recv_json(), flush=True)
finally:
    receiver.close(linger=0)
    context.term()
```

The first message published in each block has `type: "block_start"` and a `metadata` object containing:

- `date` and `time`: local block-start date and time in ISO format, with a UTC offset on the time.
- `experiment_number`, `subject`, `block_config_name`, and `config_file_name`.
- `task_name`, `block_number`, `experiment_id`, `block_id`, and the captured block-start `task_time_ns`.

`config_file_name` is the original task config's filename; the launcher retains it through
`source_config_file` in its generated block config. For standalone runs, `subject` and optionally
`experiment_number` come from the task config. Unavailable metadata is JSON `null`.

Every accepted data row in `event_log.tsv` or `behavior_log.tsv` is then offered to the sender,
including the `block_start` and `block_end` event rows. Rows are queued when logged, even if disk
writes are buffered. Message and auxiliary table logs are not streamed. Row messages have
`type: "event_log"` or `type: "behavior_log"` and a `row` object mapping column names to the same
string cell values as the TSV (empty cells stay `""`; nanosecond values retain their exact digits).
Every message also has `version: 1`, `experiment_id`, `block_id`, and a per-block `sequence`
starting at zero for metadata. Sequence gaps identify missing messages within a received stream.

**Task timing takes priority over delivery.** The task thread only queues prepared rows; a worker
owns the socket and performs JSON serialization and nonblocking sends. After binding, the worker
allows 200 ms for existing subscribers to reconnect before publishing queued messages; the task
continues immediately. This delay does not check or guarantee a connection and is interrupted
on shutdown. The application queue and ZeroMQ's per-subscriber send queues are bounded,
defaulting to 8,192 messages each. Optional positive integer `queue_size` and
`send_high_water_mark` inside `send_network_events` adjust those limits.
Full queues drop new messages. There are no per-drop disk writes.
The local TSV logs remain complete even if the receiver is slow, disconnected, or absent.
Shutdown allows a bounded local worker drain (at most 300 ms), with socket linger set to zero;
unsent messages can be lost, including initial metadata or final rows. No delivery is guaranteed.
Worker failures and a final send/drop summary go to `message_log.tsv`; `sent` means accepted by
ZeroMQ, not confirmed reception. PUB silently discards messages for absent/slow subscribers, so
the summary cannot count those losses. These queues protect against network waits, but do not provide
hard real-time scheduling guarantees.

See the [PyZMQ send API](https://pyzmq.readthedocs.io/en/stable/api/zmq.html#zmq.Socket.send)
and [socket thread-safety guidance](https://pyzmq.readthedocs.io/en/stable/howto/morethanbindings.html#thread-safety).

Task-Specific Logging
---------------------
`active_foraging` is the most fully specified task and defines the current repo-wide target for event semantics.

Active-foraging event naming:

- Sequential runs (`sequential=true`) log option-specific frame-flip events such as `option_1_dot` and `option_1_on`.
- Simultaneous runs (`sequential=false`) log combined frame-flip events such as `options_dot` and `options_on`.
- With gaze gating enabled, simultaneous runs instead log each revealed or hidden option
  as `option_{n}_on` or `option_{n}_off`. Hiding a stimulus restores its existing dot;
  it does not start another saccade deadline. `fixation_accepted` (205) records each accepted
  fixation; the message log identifies the option. Repeated appearances retain every
  on/off row. `saccade_timeout` (206) marks a fixation failure, followed by the normal
  unrewarded `reward_interval` at the gray-screen flip, then the full `inter_trial_interval`.
- Each option still visible at a removal flip gets `option_{n}_off`, including the
  final clear to gray, incomplete-trial clears, and a memory trial's switch to dot-only
  choice. These rows share the removal flip's requested and observed timestamps with
  its phase event. Already hidden options do not receive duplicate offsets.
- `choice_start` marks the first frame where a choice can be made.
- `reward_interval` (3), or `timeout_interval` (4) on punishment trials, is the phase `frame_flip`
  event for the post-choice transition to gray, alongside any option offsets. It carries that flip's requested and observed
  timestamps and only the reward/timeout interval's requested duration. Zero-pulse outcomes
  still receive the reward interval. A configured zero-duration outcome retains this event with
  duration `0` because the choice-clear flip still occurred.
- `inter_trial_interval` (5) is a `lifecycle` event marking actual ITI onset after either interval,
  with its own requested duration and no separate request timestamp. The gray display stays
  unchanged apart from an enabled sync bar. The next phase's onset marks the preceding phase's
  end; interval-end events do not add display flips. Pump/buzzer events still record individual
  hardware edges.
- `grey_inter_trial_interval` (109) is no longer emitted by active foraging. Its shared-library
  definition and code remain reserved for historical logs. Earlier sessions retain their own
  event-code-library snapshots, including the earlier `lifecycle` types for codes 3 and 4.
- `cue_touch` and `option_touch` are the current touch interaction events.
- `pump_on/off` and `buzzer_on/off` record reward, timeout, and optional choice-onset tone output edges; sync bar events record display synchronization. Historical trial-start signal event codes remain reserved.
- `event_name_library.json` is shared across tasks. For active-foraging sequential runs it defines `option_{n}_dot` and `option_{n}_on` through templates rather than duplicating a separate static entry for each possible option index.

Active-foraging behavior log columns:

- `trial_num`
- `pump_pulse_time`
- `fixation_window_radius` (applied pixels; blank when gating is disabled)
- `initiation_task_time_ns`
- `initiation_cue_release_task_time_ns` (first missing-touch detection for a failed required hold; otherwise blank)
- `reaction_time`
- `shape_0 ... shape_(k-1)`
- `color_0 ... color_(k-1)`
- `lum_0 ... lum_(k-1)`
- `option_0_x`, `option_0_y` ... `option_(k-1)_x`, `option_(k-1)_y`
- `choice_made_index`
- `choice_made_color`
- `choice_made_shape`
- `choice_made_lum`
- `reward_level`
- `choice_touch_x`
- `choice_touch_y`
- `choice_reaction_time`

For `active_foraging`:

- Each block writes one `active_foraging_settings` JSON message with effective gate,
  hold, and presentation settings, including defaults. Its implementation section records
  the 200 ms hold-break tolerance, 100 ms hold-confirmation window, 300 × 300 px initiation cue, 350 × 350 px initiation/hold hit box,
  2 ms input poll interval, 50 ms touch-target acquisition window, fixation acceptance/radius
  tolerances, and flip-submission lead fraction.
  Initial values and timestamped `live_setting` confirmations/applications remain in
  `message_log.tsv`; trial rows record the values actually applied to that trial.
- `cue_touch` for required holds records the first current or fresh buffered contact detected inside the
  displayed cue. Tap-only initiation and `option_touch` preserve the buffered press timestamp
  when available, otherwise the first button-state detection before position lookup.
  Choice-attempt and rejection messages use that same timestamp. `initiation_cue_release` and its behavior
  column preserve the first missing-touch detection, even though failure is confirmed
  only after the grace period. This event describes a failed required hold before choice;
  permitted releases after choice opens are not hold failures.
- `choice_made_index` is zero-based.
- `reaction_time` is the time from `choice_start` until `option_touch`.
- `choice_reaction_time` is currently the same quantity as `reaction_time`, retained because it is part of the requested task-specific schema.

Every AFC behavior row (`active_foraging`, `match2cue`, `afc_csc1`, and
`afc_trial_sequence`) records each option's assigned center in `option_{i}_x` and
`option_{i}_y`, using the same zero-based index as its stimulus metadata. Values are
participant-view pixels: actual screen center `(0, 0)`, X right, Y up, independent
of the initiation cue and display rotation. These are the final placement coordinates
used for display and hit testing. They are also recorded on unsuccessful attempts;
display events indicate which options were actually shown.

For `match2cue`, the behavior log additionally records the match cue, whether that displayed match cue was tapped,
the number of matching options, the tie mode, whether the choice was correct, the resulting choice-reward
probability and pulse count, and whether match-cue and choice rewards were delivered. A no-response trial is left
blank for correctness and does not increment either experimenter-screen correctness counter.

Other tasks use the same session packaging and shared schemas but simpler task-specific behavior rows:

- `random_image_sequence` treats each image presentation as a trial and logs one behavior row per image.
- `afc_trial_sequence` logs one behavior row per trial, including the option list and any choice touch.
- `play_video` takes a `video_files` list or mapping of video names to sources, a required
  `clip_duration_seconds`, and a positive `num_clips`. Subject-screen taps do
  not interrupt playback. The task completes after `num_clips` clips. Each source
  is either a path or `[PATH, START_SECONDS, END_SECONDS]`, measured from the first
  source frame. A path on its own allows the entire video. Each ordinary trial
  selects a source in proportion to the length of its allowed interval within the
  video, uniformly selects a frame-aligned start that keeps the full clip inside
  that interval, and presents the fixed-duration clip without extracting a temporary file. A
  dedicated `multiprocessing` `spawn` worker uses ffpyplayer directly to seek,
  decode, center-crop, and prepare that clip. A numeric `frame_rate` (default `30`)
  requires every source to match that rate. Set `frame_rate` to `"source"` to play
  each file at its probed constant rate. Playback presents every source frame.
  The requested duration is rounded to the nearest count of video
  frames; both the original request and scheduled duration are logged.
- Sources must be HEVC Main/yuv420p. The task probes each unique path once and
  rejects incompatible media and intervals that cannot fit a frame-aligned clip.
- The behavior row for each completed or user-aborted trial records the full
  source path, requested and actual source timestamps, first-frame
  flip-completion time, last-frame end flip-completion time,
  requested and scheduled duration, configured rate, scheduled/displayed frame
  counts, and displayed duration. The corresponding event-log start/end records
  are main-display flips; the end flip removes the last frame. A fatal timing
  or decoder error writes an invalid attempted-trial behavior row and preserves
  exact onset, clear, and diagnostic records in the event/message logs. These
  timestamps describe flip completion near vertical blanking; use the existing
  GPIO pulse and a photodiode when physical pixel illumination time is needed.
- After the clear flip, `video_frame_timing.tsv` records every source-frame
  index and media PTS, requested/ideal/actual flip-completion times, signed
  timing error, and planned/realized refresh hold. No timing-row file I/O occurs
  during playback. `video_frame_validation` adds a one-line `PASS`, `WARN`, or
  `FAIL` summary to `message_log.tsv`, including PTS continuity, frame counts,
  median/p95/maximum boundary error, planned and realized hold histograms, and
  cadence mismatches. The same summary status and key error values are present
  in `behavior_log.tsv`.
- The shared subject-window lifecycle owns Linux/Pi XRandR-primary selection,
  main-drawable swap-interval validation, and restoration for every task.
  `play_video` revalidates that common contract after decoder/preview startup.
  Each completed clip additionally logs
  `video_main_vblank_validation`, comparing the drawable's actual GLX OML media
  stream counter (MSC) and swap buffer counter (SBC) deltas with the exact
  planned subject refreshes and source-frame swaps, including any additional sync bar swaps. These values are also saved
  in `behavior_log.tsv`. The experimenter preview runs in another process and
  synchronizes only its own drawable to its own output; it cannot become the
  subject window's swap reference. If post-preview main-output validation fails,
  playback never becomes ready.
- Playback uploads and draws source video frames only at source-frame boundaries.
  Between boundaries the front buffer repeats the same image at each hardware
  refresh. An enabled sync bar adds swaps for its own scheduled inversions while
  preserving that source image. Every source boundary is scheduled from
  the frame-zero onset plus its absolute source time; the blocking swap maps
  it to the nearest VBL. The measured monitor rate supplies the submission
  margin and cadence diagnostics, but its small measurement error is never
  multiplied across the clip. Thus 59.94/30 uses mostly two-refresh
  holds with an occasional one-refresh correction, while 60/24 uses a balanced
  three/two cadence. The phase error remains bounded to half a refresh instead
  of accumulating over the clip, and every source frame is still displayed at
  least once. A combination that would assign zero refreshes to any source
  frame is rejected. One coarse sleep positions each submission after the
  preceding VBL; the blocking flip then synchronizes to its absolute target
  VBL. Every realized boundary is checked against the onset-anchored schedule.
  A boundary that quantizes to an adjacent VBL is recorded as a timing miss,
  after which playback continues toward the next absolute boundary without
  skipping or substituting a source frame. An unavailable prepared chunk
  remains fatal. The exact hold histogram, total refresh count, realized
  boundary errors, and maximum/final phase errors are logged.
- A noninteger display/video ratio is valid but is not perceptually uniform:
  for example, 23.976/24 fps on a 60 Hz output alternates two- and
  three-refresh holds (3:2 pulldown). This produces visible judder in fast pans
  even when `video_frame_validation` passes. The task emits a separate
  `video_motion_cadence` warning with exact integer-multiple refresh-rate
  candidates; use a supported mode such as 119.88 Hz for 23.976 fps when
  uniform motion is required.
- The ffpyplayer worker writes prepared RGB24 frames into parent-owned shared
  memory. The prepared-frame budget is configured by
  `video_buffer_megabytes` and defaults to 512 MiB. If the complete prepared
  clip is no longer than one 0.25-second chunk, it is ready before playback in
  one slot. Otherwise, the pool has exactly three approximately 0.25-second
  chunks; two (about 0.5 seconds of media) are ready before playback, and the
  remaining slot lets the worker stay ahead by refilling released slots as the
  main process consumes prepared chunks. This overlaps preparation with display
  even when a longer clip would fit entirely in RAM, substantially reducing
  onset latency and memory footprint. No pixel data
  crosses a queue; queues carry only ownership, timestamp, status, and error
  messages. The main process reads each frame in place across chunk boundaries
  and uploads it once into a persistent GL texture; hardware refreshes between
  source boundaries require no redraw, copy, or pixel re-upload.
- `play_video` decodes each clip once. No faster than once every 0.1 seconds,
  the main process copies the currently displayed RGB24 frame into a four-slot,
  latest-frame-wins shared-memory preview ring. The experimenter process copies
  the newest committed slot into a private snapshot before its own GL upload;
  these consistency copies do not create a second decoder or a delayed frame
  queue. Each preview frame includes its sequence, source frame/media time,
  main-display flip time, and trial number.
- Each completed attempt emits a `video_pipeline_performance` message with
  mean/maximum shared-buffer fetch, RGB texture upload, draw submission, and
  preview-copy costs plus the minimum source-boundary submission headroom.
  `video_playback` separately reports seek/preload time and its effective
  preparation rate. These measurements distinguish decoder starvation from a
  slow GL upload or an overloaded experimenter mirror on the deployed Pi.
- The preview is a subject-view mirror: it transposes the complete native main
  framebuffer geometry (background, positions, stimuli, hit boxes, and video
  crop), rather than merely undoing each stimulus orientation. Scene commands
  use a bounded, sequenced latest-snapshot mailbox, and shared video reads the
  newest committed ring frame, so a slow preview drops stale work instead of
  accumulating lag.
- During movie playback the experimenter overlay shows a separate `Video:`
  elapsed timer. Its zero is the actual main-display first-frame flip callback,
  independent of decoder preparation time and preview transport latency.
- A fresh ffpyplayer worker owns each selected clip and exits when preparation
  is complete. For efficient random access over a mounted network filesystem,
  preprocess sources with `bin/preprocess_videos.py --frame_rate RATE`, where
  `RATE` is the source's exact native CFR and the task's configured
  `frame_rate` (for example, use `23.976023976` for `24000/1001`).
  Preprocessing center-crops and Lanczos-scales the video, automatically
  deinterlaces an interlaced input, rebases PTS to zero, encodes progressive
  HEVC Main/yuv420p, enables MP4 fast-start, disables B-frames, and uses a
  default 0.5-second maximum keyframe interval. The quality-oriented defaults
  are libx265 preset `medium`, CRF 18, and no `fastdecode` tune because that tune
  disables HEVC loop filters and can expose blocking/ringing in fast motion.
  The script refuses a source/output frame-rate mismatch by default, since the
  FFmpeg `fps` filter must duplicate or drop frames and can create periodic
  motion blips. `--allow_frame_rate_conversion` is the explicit opt-in when
  that motion change is intentional. Runtime playback performs no frame-rate
  conversion. Pass the subject-view dimensions (after output rotation) to
  `--screen_size`; runtime cropping cannot avoid decoding pixels that should
  have been removed offline. Existing outputs must be regenerated with
  `--overwrite` from the original master files (not a previously rate-converted
  output) to acquire the newer scale/quality/interlace guarantees.
- Each main-window RGB upload explicitly unbinds any pixel-unpack buffer,
  restores packed-client-memory pixel-store state, and checks the resulting GL
  error. This prevents stale context-global OpenGL state from turning an
  otherwise correctly timed upload into a shifted, partial, or transiently
  corrupted frame.
- `play_video` uses the shared `sync_bar` timing and display options. On Raspberry Pi,
  `sync_bar.sync_pin` (default `18`) toggles once per displayed bar inversion. The earlier
  video-only `sync_interval_frames` and `sync_pulse_frames` options have been removed.
- On Raspberry Pi, `play_video` also drives the reward pump through Pi-Plates
  DAQC2 `DOUT pump_pin`. Both `reward_interval` and
  `pump_pulse_time_seconds` are required, with a non-negative pulse duration shorter
  than the positive `reward_interval`. A pulse duration of `0` disables rewards
  while video playback and eye tracking continue; it does not emit zero-length
  pump pulses. Live edits can disable or re-enable rewards at the next clip boundary.
  An active pulse finishes at its original duration, and re-enabling rewards starts
  a full new interval. `reward_interval` is the standard interval name for
  timed fixation rewards, shared with eye tracker calibration; it replaces
  `pump_interval`. With eye tracking disabled, the first onset occurs one
  `reward_interval` after task startup and subsequent onsets remain on one
  absolute session schedule across clip boundaries. With eye tracking enabled,
  rewards require valid calibrated gaze within the full subject-screen rectangle
  (including its edges): more than 95% of the preceding 100 ms and more than 80%
  of the preceding `reward_interval`, matching calibration auto reward. Current
  offscreen, invalid or stale gaze blocks delivery. Rolling windows are checked
  continuously and a reward is delivered as soon as both criteria pass. Each
  reward clears both windows, requiring a full new `reward_interval` of observations;
  continuous fixation can earn repeated rewards across clips. Pump writes run on a
  worker thread so DAQC2 I/O cannot stall display flips; delayed intervals are
  skipped rather than replayed. `pump_on` and `pump_off` log rows contain both
  requested and actual edge timestamps. Optional `daq.address`/`daq_address`
  and `daq.module_name`/`daq_module_name` select the board and driver.
- `play_video` treats each clip as a trial. It logs clip start/end, shared sync
  edges, and displayed frame timings. Failed clips retain timing for frames already
  shown and the time of the clear flip when that flip succeeds.

A minimal video-source portion of the configuration is:

```json
{
  "video_files": [
    "/mnt/experiment-videos/source_01.mp4",
    "/mnt/experiment-videos/source_02.mp4"
  ],
  "clip_duration_seconds": 5.0,
  "num_clips": 10,
  "seek_timeout_seconds": 30.0,
  "frame_rate": 30,
  "video_buffer_megabytes": 512,
  "pump_pin": 0,
  "pump_pulse_time_seconds": 0.25,
  "reward_interval": 60.0
}
```

Video Reference Clips
---------------------
`config_files/video/play_video_config.json` uses named sources. Each entry in `reference.clips` is
`[CLIP_NAME, VIDEO_NAME, START_TIME]`.

```json
{
  "video_files": {
    "monkey_kingdom": ["/mnt/data/stim_videos/preproc/monkey_kingdom.mp4", 18, 4580]
  },
  "clip_duration_seconds": 80.0,
  "num_clips": 1,
  "frame_rate": 24,
  "reference": {
    "ref_every": 2,
    "clips": [
      ["mk_1", "monkey_kingdom", 600],
      ["mk_2", "monkey_kingdom", 2800]
    ]
  }
}
```

- `reference.ref_every` plays a reference on every Nth visible clip. A value of `1` plays references on every trial,
  `2` plays them on clips 2, 4, 6, and so on, and `3` plays them on clips 3, 6, 9, and so on.
  Omit `reference` or set `enabled` to false for random playback only. Older video configs that use `ref_prob`
  run on the nearest whole-number interval to `1 / ref_prob`, with zero disabling references.
- Clip names must be unique. Video names select keys in `video_files`. Start times are seconds from the first
  source frame, rounded to the nearest frame. Every reference clip must fit within its source's allowed interval.
- The launcher saves the visible clip count, shuffle position, and reference history in `state.json` under
  `video_reference`. The cadence continues across blocks using the same reference clips. The first visible frame
  counts once, even if playback stops early. A failed seek before onset leaves the count and shuffle position in place.
- The block's `reference_info` records the starting order, position, and clip count, then `ref_set`, `num_shown`,
  and `num_clips_shown` at block end.
  Check `reference_clip` in the message log and `reference_clip_name`, `reference_video_name` and
  `reference_shown` in the behavior log.

Screen Selection
----------------
**Invariant: a subject window is opened by `bin.utils.setup_task_window()` and
closed by `bin.utils.close_task_window()`.**
This is a privileged task boundary, not a convenience wrapper. Any change to
screen discovery, synchronization, task startup, window placement, or cleanup
must retain that pair in every subject-facing task and run
`tests/test_screen_path_policy.py`. Do not add a task-local fallback path.

Multi-screen tasks use `screens.main` for the subject display and `screens.experimenter` for the secondary display.
Each value can be a detected screen index or an output name such as `HDMI-1` or `DSI-1`.
Use output names on X11 rigs because numeric monitor order is not stable across display changes.
Set either value to `null` to inherit the process environment defaults: `screens.main` reads `MAIN_SCREEN`, and
`screens.experimenter` reads `SECONDARY_SCREEN`. The touch launcher exports the canonical names of the physical
outputs it resolved, marks those values authoritative for every diagnostic and child task, and persists them into
each manager-generated block config. CLI selectors remain highest priority. Outside the launcher, config selectors
retain priority over ordinary environment defaults.
Output names such as `HDMI-2` are rig configuration values, not constants in the display code.
PsychoPy presentation windows default to true fullscreen. Main X11 windows use PsychoPy's native,
window-manager-controlled fullscreen path without post-creation moves or resizing. On dual-screen launcher runs
with main-input masking, the interface is withdrawn and the already-visible subject-screen curtain becomes a
verified X11 focus anchor before launching a task or diagnostic. A child is not started unless that focus transfer
completes. After the launcher handoff and window activation, the shared factory also requests the target output
through `_NET_WM_FULLSCREEN_MONITORS`, using its original Xinerama index before PsychoPy's Linux `screen=0`
workaround. Fullscreen construction uses the target output's actual pixel dimensions. Pyglet preselection is
best-effort; the realized native rectangle is the authoritative check, allowing up to two seconds for the window
manager to finish placement. The experimenter preview synchronizes its separate drawable to its own output and uses the
same native fullscreen creation with scoped override-redirect so it remains on its configured output without
altering the subject window's presentation path. Every realized native rectangle is verified; tasks, diagnostics,
and experimenter previews all reject incorrect placement before timing begins. A preview reports ready only after
its controls and initial subject-view scene complete their first successful flip.
The shared window factory disables PsychoPy's implicit constructor timing benchmark; timing begins only after the
launcher has released and the task has reactivated the subject window.
The launcher, main-screen curtain, and experimenter controls likewise request true fullscreen after first being
positioned on their assigned output.
Display positions and sizes are read from the OS when each task starts. If display enumeration is unavailable, only
the main display is created from the native `2560x1600` fallback; detected OS dimensions always take precedence.
For `active_foraging`, setting `screens.main` and `screens.experimenter` to the same display is allowed and disables
the experimenter preview, so only the main task content is shown.

The `active_foraging` experimenter display shows the config name, current subject, and current trial as
`Trial: current / total`, in addition to the current system time and elapsed task timer. An indefinite task
(`n <= 0`) displays `∞` as its total. During option presentation, every option image is shown to the
experimenter with its reward-level outline: red for `0`, gray for `1`, yellow for `2`, and green for `3`.
An option hidden from the subject has a dot over its preview image; that overlay disappears only while
the image is actually visible on the subject display. A separate outer outline is absent until the option
has been revealed, blue after any reveal, and violet when chosen. These annotations appear only on the
experimenter display. Each visibility/status change is retained in order for at least one preview flip,
even when briefer than the preview's lower refresh interval. The preview may therefore lag during rapid
changes, but never combines separate reveals into an all-visible array. There is no synthetic post-choice
array or reward-colored choice highlight. Clicking `rew.` or pressing `r`
delivers the configured manual juice-pump pulse. The keyboard command works when either the main task window or
experimenter window has keyboard focus.
Press `Tab` to cycle through the parameter buttons and `Enter` to edit the focused value.
Type the new value and press `Enter` to confirm, or `Escape` to cancel. This also works
while the subject window has focus. Reward, exit, and controls with dedicated shortcuts
remain outside the Tab cycle.

The `match2cue` display uses the same preview, subject/trial indicator, manual reward control, and exit control.
Its running counts are `Correct`, `Incorrect`, and `Rewards delivered`; it does not show reward-level outlines.

Main-display sizes and `win_size` overrides always use native framebuffer order. On the current rig that is
`2560x1600`, with the OS output set to `normal`. `active_foraging`, `match2cue`, and `play_video` compensate by
turning subject-facing stimuli 90 degrees clockwise. If the OS output is returned to RandR `right`, the software
compensation becomes zero to avoid a double rotation. Placement, hit testing, fixation targets, preview scenes and logged positions use participant-view
pixels directly: screen center is `(0, 0)`, X is right, and Y is up. A shared PsychoPy adapter
handles rotation at the drawing/device-input boundary. AFC previews consume these participant-view
scenes directly; video previews transpose native frames to the same subject-facing view.

Eye Tracker Calibration
-----------------------
`task/calibrate_eye_tracker.py` calibrates **Eye 0 (the first UART slot)** from the digital eye tracker.
`bin/eye_tracking.py` owns acquisition, validity checks, smoothing and calibration. The controller-side wire
codec and UART routines are adapted from the companion `eye_tracker` repository; provenance and license are
in `bin/eye_tracker_wire/SOURCE.md`. No separate checkout or camera package is needed on the task Pi.

```bash
python task/calibrate_eye_tracker.py --config config_files/eye_tracking/calibration_rpi.json
```

Both Pi launchers use this config, which enables DAQC2 reward output. It uses the shared task defaults for
calibration and filtering. For a desktop control/display check, use
`--config test_configs/eye_calibration_config.json --simulate_eye` (reward output disabled). Two displays are required.
The subject window uses the same placement, realized dimensions, rotation and vblank verification as
`active_foraging`. Calibration controls run in the same fullscreen, non-vsync `ExperimenterPreview` process
as other tasks. `experimenter_win_size` is no longer used; the secondary window fills its selected display.

Connection and protocol:

- `uart.device` defaults to `/dev/ttyAMA10`, the Pi 5 dedicated **3-pin UART connector**. This differs from
  `/dev/ttyAMA0`, which selects UART0 on the 40-pin GPIO header. The current tracker profiles
  also default to `/dev/ttyAMA10`.
  `/dev/serial0` normally aliases the dedicated connector on Pi 5; an explicit device avoids alias ambiguity.
  See [Raspberry Pi UART documentation](https://github.com/raspberrypi/documentation/blob/master/documentation/asciidoc/computers/configuration/interfaces.adoc).
- Both ends must select the UART actually wired: cross TX to RX and share ground, using 3.3 V logic.
  Disable the serial login console/getty on that device and ensure the task user has serial-port access.
  If the tracker Pi also uses its 3-pin connector, set its `transport.uart_device` to `/dev/ttyAMA10` too.
- Use `uart.baud: 460800`, raw 8-N-1 without flow control, matching the tracker. `uart.poll_rate_hz` defaults
  to 125; this is a request/response protocol, not an unsolicited byte stream. Each exchange consists of a
  64-byte command and 64-byte status with CRC-32C and echoed command sequence.
- `uart.manage_tracking: true` sends an acknowledged tracking start on entry and STOP_TRACKING on exit.
  `eye_tracking.record_video: false` starts live gaze and saves eye measurements without
  video; `true` also records eye video. This per-block setting overrides the tracker's
  `record_on_tracking` default and is never inherited from a saved calibration.
  Explicit policies use START_TRACKING_MODE (code 11); update both repositories on
  the rigs before using them. Older tracker software rejects this command; there is
  no fallback that could silently record video. Omitting the setting retains legacy
  START_TRACKING and the tracker's local default. STOP flushes the saved measurements/video.
  Set this option to `false` to poll an already-running tracker without changing its state.
  State commands retry the identical command `uart.state_retries` times (default 1).
  Retry attempts start after the short `uart.response_timeout_s` wait (0.25 s) and a
  0.02 s delay; the final attempt waits up to `uart.state_timeout_s` (10 s).
  Calibration and video tasks start their UART workers before display initialization
  and vblank checks, so those operations no longer delay START_TRACKING. Configuration
  and required media validation still precede task startup. Close may wait for ACKs.
- `uart.expect_recording` defaults to `true` for legacy starts. An explicit
  `eye_tracking.record_video` sets the expected video state automatically, so live tracking
  without video can become ready normally. A mismatched video state prevents startup
  readiness and shows a warning. Explicit video policies require `uart.manage_tracking: true`.
  Error, stopped/unconfigured, calibration, and restarted-service states also produce warnings.

Eye data and calibration:

- Only slot 0 is used, whether one or two eyes are configured. Its x/y are signed Q16.16 **crop-local pixels**;
  pupil diameter is Q12.4 and confidence is 0–255. Input x points right and input y points down.
- CRC/flags/acknowledgements are checked before use. Blink, lost, stopped, unconfigured, stale or error states
  cannot earn automatic rewards or set offsets. `uart.max_sample_age_s` defaults to 0.15 s; age includes the
  reported result age, UART round trip and time since receipt. Camera timestamps are not compared across Pis.
  Duplicate frames do not update smoothing or count as additional fixation samples. A service restart
  invalidates the session and requires restarting calibration; its ROI coordinates may have changed.
- `eye_filter.ema_gamma` defaults to 0 (no added smoothing); higher values below 1 retain more of the previous
  sample. Filtering occurs at the camera frame rate, not the UART poll rate.
- The quadratic calibration maps camera crop pixels to subject-relative fractions:
  `subject_x = x_scale * eye_x + x_cross * eye_y + x_offset + x_quad_xx * eye_x² + x_quad_xy * eye_x * eye_y + x_quad_yy * eye_y²` and
  `subject_y = y_cross * eye_x + y_scale * eye_y + y_offset + y_quad_xx * eye_x² + y_quad_xy * eye_x * eye_y + y_quad_yy * eye_y²`.
  The corresponding `initial_` coefficient settings initialize calibration; non-null runtime coefficients
  supplied by the experiment manager take precedence. Defaults are +0.005 for `x_scale`, -0.005 for
  `y_scale`, and zero for cross terms, offsets and quadratic terms. Existing four- or six-coefficient files
  load with zero for missing terms and initialize the new calibration without changing their mapping.
  The six quadratic coefficients are the only new calibration parameters; there is no model switch.
  These are starting values to calibrate, not a measured mapping. **Old analog-voltage calibration values must
  be cleared/replaced in the experiment state before use.** Changing camera ROI or analysis resolution also
  requires recalibration. Analog DAQ input configuration is rejected rather than silently reused.
- Output fractions refer to the oriented subject scene, including the actual window size in windowed mode:
  x=-0.5 is left, x=0.5 right, y=-0.5 bottom and y=0.5 top. The preview preserves that scene's aspect ratio.
  With X11 `normal`, the mounted screen is compensated by 90° clockwise stimulus rotation. Subject up
  therefore maps to native-screen right, and subject left maps to native-screen up. Camera/UART pixels
  remain in their original coordinates; the display rotation is applied once, after calibration.

Click the preview to move the fixation target, or use **number-pad 8/6/2/4** for up/right/down/left
with either calibration window focused. Each keypress moves it by 2.5% of the subject-scene width or
height, stopping at the screen edges. Plain 8/6/2/4 also work. Moving the target resets auto-reward
fixation history just as clicking does. When the subject looks at the target, **Z** (or **Add point**)
captures the current valid, smoothed eye position and refits the quadratic transform using all points collected
in this calibration session. A persistent red dot marks each captured target on the experimenter preview only. One point
changes only offsets. Two points adjust the measured direction and rotate the unmeasured direction with it,
preserving its sensitivity and the mapping's handedness. This avoids the flat-line collapse that can occur
when the unmeasured direction stays fixed during a camera-axis rotation.
The fit preserves existing curvature whenever an affine correction can satisfy the points; three
noncollinear points determine that affine correction. Further points make the smallest necessary curvature
change, preserving unconstrained curvature. Six points with independent `[1, x, y, x², xy, y²]` rows
determine the full quadratic map; four rectangle corners, the center and one edge midpoint are one such
layout. Six points on a single circle or line are insufficient. Additional or inconsistent points use
least squares; repeated points average their targets. Numerically singular directions are left unchanged.
Minimum curvature change is measured by the squared entries of each symmetric quadratic matrix, followed
by minimum change to the linear mapping at the sample center (with the two-point rotation rule above).
The solve centers and scales camera coordinates internally; files retain raw-pixel coefficients.
**Delete** (or Backspace) removes the last point and restores the transform and anchor from before that capture.
Removing every point restores the pre-collection mapping. Invalid/stale eye samples cannot add points.

The bottom and left sliders show signed subject-X/Y gains from the latest fit and update automatically
after capture or undo. Each gain is the signed length of its nonconstant coefficient row, including quadratic
terms (the largest-magnitude coefficient sets its sign; the diagonal wins ties). This is a coefficient gain,
not a constant screen sensitivity, since a quadratic map's local sensitivity varies across the screen.
Manual changes scale the entire curve for that subject axis around the last captured eye position,
keeping that position fixed. The curve's shape survives zero gain and sign reversal, including after reload.
Adding another point refits the collected data and snaps the sliders to the resulting gains. Slider ranges
expand when necessary to display an automatic fit. Before the first capture, the first valid sample provides
the gain anchor; moving the target does not change it. The anchor and axis directions are saved with the
calibration, including when a gain is zero. Invalid gaze is hidden
and its status is displayed. The green reward button or `r` delivers a manual pulse; Exit or Escape ends the task.
The `f`, `z`, Delete, `r`, `a`, and `v` shortcuts work with either calibration window focused.
Arrow keys also work in either window: Right/Left increase/decrease subject-X gain, and Up/Down increase/decrease
subject-Y gain by 0.0001 per keypress, within the slider limits. The corresponding slider and its readout update
together. These are signed adjustments: Up moves a negative Y gain toward zero. The gain anchor stays fixed.
Press `f` with either calibration window focused to double the fixation cross (including stroke width) and
flash red, orange, yellow, green, blue, indigo, and violet at 7 Hz over one second.
It then returns to its original color, normal size and steady display. Pressing `f` again
restarts the cue; the target position, calibration and fixation acceptance area stay unchanged.

Press **V** to toggle attention videos (initially off). Video replaces the fixation cross in a
**150×150 subject-screen-pixel box**, centered on the current fixation location. Clicking or using
the number pad moves the video with the target, including on rotated displays. The experimenter
preview mirrors the video and retains the gaze marker. V off restores the cross; F animates the
cross when it is visible. Video toggles do not change calibration or reset auto-reward fixation history.

Calibration accepts the same media settings as `play_video.py`: `video_files`, `clip_duration_seconds`,
`frame_rate`, `seek_timeout_seconds`, `video_buffer_megabytes`, `ffprobe`, and `seed`. Set `video_size`
to `[width, height]` in pixels to change the box. The supplied calibration configs use the same
`monkey_kingdom.mp4` path as `test_configs/play_video_config.json`, with 5-second clips at 24 fps;
edit the paths and rate for your preprocessed HEVC files. Without a config, clip duration defaults to
5 seconds and `frame_rate` to 30 Hz. Sources must match the configured rate, as in `play_video`.

Random files and start points are selected repeatedly until V is toggled off; no `num_clips` limit
applies. Clips are center-cropped to the box without stretching. The shared decoder prepares the next
clip while the current clip plays and scales pixels before transfer to the display. The decoder budget
is split between these two clips. A delayed seek holds the last video frame; initial loading shows a
black box. File/decoder errors switch video off and appear in the status readout without aborting
calibration. Attention clips follow elapsed time, and a slow display uses the latest frame; the full-screen
task retains its exact-frame presentation policy. UART acquisition and calibration controls continue
during playback, and the movie continues updating during reward pulses.

Reward and fixation settings:

- `raspi: true` enables the shared `DAQC2DigitalOutputs` adapter. `daq.address` (default 0) and
  `daq.module_name` select the plate. `pump_pin` means **DAQC2 DOUT bit 0–7**, default 0, as in active foraging;
  it is not a BCM GPIO pin. Logical on uses `setDOUTbit`, off uses `clrDOUTbit`. With `raspi: false`, reward
  events are logged without hardware writes. An enabled output that fails to initialize aborts the task.
  The preview indicates when reward output is disabled; `--raspi` enables it for a direct launch with a test config.
- `pump_pulse_time_seconds` defaults to 0.25. Pulses use software timing and log actual on/off times.
  The pump is cleared on exit or exceptions, before UART/camera shutdown.
- `fixation_window` sets the allowed distance from the target as a **radius in
  subject-display pixels**, matching the units of `fixation_window_radius` in other
  tasks. The supplied configs use `300`, meaning a 300-pixel radius. **Fix radius**
  edits and their logs also use pixels. Saved acceptance metadata records
  `fixation_window`, its pixel units and radius interpretation.
  Older configs retain their physical window: if `fixation_window` is omitted,
  `fixation_radius` is a fraction of the shorter scene dimension; otherwise legacy
  `fix_diameter` is halved (default 0.05). These legacy fractions are converted to
  pixels using the realized subject scene, including windowed and rotated displays.
- Press **A** to toggle automatic rewards; the mode starts **off**. The preview shows ON/OFF and both
  fixation percentages. `reward_interval` defaults to **2 seconds** and must exceed the pump pulse duration.
  Each automatic reward requires **more than 95% fixation during the past 100 ms** and **more than 80%
  during the past `reward_interval` seconds**, plus a currently valid, in-target eye position.
- Percentages measure time inside the fixation area, using distinct camera samples and clipping their
  held durations to each window. Blink/loss count as non-fixation; stale/error states and long observation
  gaps invalidate history. Repeated UART replies cannot manufacture new camera observations.
  Both rolling windows are checked continuously. As soon as both criteria pass, a reward is delivered
  and both windows are cleared. A full new `reward_interval` of observations is required before another
  reward can qualify. Acquisition continues during pump pulses, counting toward that fresh interval,
  so sustained fixation can earn repeated rewards without a fixation break. A blink can delay a reward
  until the rolling windows qualify; rewards do not wait for fixed schedule boundaries or queue up.
- Toggling the mode or changing gain, zero, target, reward interval, or fixation radius clears history
  and requires a fresh full interval.
  Manual **R** rewards remain available and also clear both windows.
  `fix_accept_percent` is superseded by the two fixed thresholds; an older positive `fix_accept_time` is
  used as the interval only when `reward_interval` is absent.

On normal exit, `calibration.json` retains the top-level `eye_tracker_calibration` object with all twelve
coefficients and the collected `calibration_points` (smoothed camera pixels and subject-fraction targets).
The experiment manager preserves all twelve coefficients in state and later block configs, including when its
initial state declared only the older four or six coefficients. Loading a later legacy calibration clears
missing quadratic/cross terms rather than inheriting them from the previous calibration.
Additional metadata records pixel input units, `eye_id: 0`,
UART/filter settings, gain anchor, oriented/native screen dimensions, rotation and latest sample validity. The session
also contains message and pump event logs.

Calibration and task previews reuse their text layouts for changing readouts and disable automatic per-frame
stimulus logging. This avoids the label-allocation leak documented in PsychoPy 2025.1.1's `TextStim` setter;
the update helper also clears the rebuild flag set by the width setter, so the next draw retains that layout.
The calibration gaze marker and controls still update at 20 Hz.
If calibration fails after receiving a sample (including a preview-process crash), the main process turns
the pump off and saves its applied settings to `calibration_recovery.json` before shutting down.
This file is marked interrupted and is not automatically imported by the experiment manager. To resume from
it, explicitly set `eye_tracking.calibration_file` to its path in the calibration task config, check the
mapping on the rig, and exit normally to write a completed `calibration.json`.

Eye tracking in presentation tasks
---------------------------------
`active_foraging`, `play_video`, `match2cue`, `afc_csc1`, `afc_trial_sequence`, `random_image_sequence`, and `trainings/touch_and_hold`
use the same Eye 0 UART reader and calibration loader. Enable it in a task config with
`"eye_tracking": {"enabled": true}`. The experiment manager passes the latest calibration coefficients and
references the calibration artifact so UART/filter settings and pixel-coordinate metadata also carry forward.
Within an experiment, a newly completed calibration supersedes an older `calibration_file` reference.
For a standalone task, reference a saved file instead:

```json
"eye_tracking": {
  "enabled": true,
  "record_video": false,
  "calibration_file": "../calibrations/calibration.json"
}
```

Relative paths are resolved against the source config before the manager copies it into a block. Embedded
`eye_tracker_calibration` objects or histories are also accepted. Non-null flat calibration coefficients take
precedence; null placeholders fall back to saved values. All four coefficients are required for enabled
presentation tasks. Explicit `eye_tracking.uart` and `eye_tracking.filter` settings override saved settings
(for example, `"uart": {"simulate": true}` for a hardware-free check). Eye tracking defaults to disabled and
is independent of `raspi`, which controls reward hardware. Saved UART settings include `simulate`; override
it to `false` when switching a simulated calibration to hardware, and recalibrate on the rig.

The checked-in configs enable eye video in `csc2/af_ephys_20261218.json`,
`csc2/af_ephys_expanded_20261221.json`, `csc2/af_train_20261218.json`,
`csc2/ephys_rsvp_fixation.json` and `video/play_video_config.json`. The five-minute
variant, `video/play_video_5min_config.json`, disables both eye tracking and eye video.

Tasks with an experimenter preview show a blue gaze marker in the subject-oriented scene, including video.
Invalid, stale and offscreen gaze is hidden. The two sequence tasks currently have no experimenter preview,
but provide the same main-thread gaze access. In `play_video`, enabled eye tracking also gates timed
rewards using the calibration auto-reward acceptance rules over the full screen, as described above.
Video playback continues while gaze is offscreen or unavailable.

For future gaze-dependent task logic, use `session_logs.eye_tracking.get_position()` in the main task thread:
it returns an unclamped `(x, y)` pair in centered subject-scene fractions, or `None` when invalid/stale.
`get_state()` provides raw/smoothed crop pixels, validity, timestamps and frame metadata. Check that
`session_logs.eye_tracking` is not `None` when eye tracking is optional. Both methods read the worker's latest
state without serial I/O on the presentation thread. `"show_preview": false` disables the marker while keeping
that API available. The session owns tracker startup/shutdown; gaze updates do not alter stimulus commands.
Tasks needing continuous fixation history can pass `on_eye_state` to `SessionLogBundle`; it runs on the
UART worker independently of preview visibility, display flips and pump pulses, and must not block on I/O.
Tasks using `DotFixationGate` should also pass its `recalibration` as `eye_recalibration` to
`SessionLogBundle`, so automatic offset corrections reach gaze access, preview, CSV and exit-time saving.

Every enabled presentation block also writes **`eye_tracking.csv` directly in that block's directory**,
alongside `event_log.tsv` and `behavior_log.tsv`, for example:
`logs/exp_Y_20260813_001/blocks/1_active_foraging/eye_tracking.csv`.
Standalone runs put it in their usual session directory. Disabled eye tracking creates no eye CSV.

Recording is driven by **new camera measurements**, independently of screen flips, reward waits,
or the experimenter preview. UART polling defaults to **125 Hz** for the expected roughly **50 Hz** eye-position
stream. The existing protocol returns the latest measurement in response to a request; it has no push stream,
so acquisition still polls on its own worker. Duplicate responses never create additional CSV rows or update
smoothing. The acquisition worker captures `perf_counter_ns()` immediately after receiving a decoded status,
and queues that immutable measurement for a separate CSV writer. There is no recorder polling loop or
logger-observation timestamp. Tasks read the latest state through a short memory lock without waiting for
serial I/O or disk writes.

Only received measurements with a camera timestamp create rows, including invalid measurements such as
blink/loss. Startup, UART timeouts, and repeated stale-status responses do not manufacture samples; those
conditions remain available through the live state and warnings. Out-of-order responses are rejected without
rewinding the camera timestamp used for deduplication. Missing frames leave gaps in camera
sequence/timestamps; polling a latest-value protocol cannot guarantee delivery of every camera frame.
The obsolete `eye_tracking.record_rate_hz` setting is rejected; remove it from existing configs.
The CSV columns are:

| Column | Meaning |
| --- | --- |
| `task_time_ns` | Local acquisition time in integer nanoseconds from the experiment origin, captured when the UART response is received. Same clock as events; never the writer/flush time or an age-adjusted estimate. |
| `camera_time_ns` | Original `sensor_timestamp_ns` from the UART status, retained exactly as an integer. This is the camera's clock and must not be subtracted directly from `task_time_ns`. |
| `x_screen_px`, `y_screen_px` | Calibrated, filtered position in participant-view pixels: actual screen center is `(0, 0)`, X points right and Y points up. Subject-scene fractions are multiplied by the participant-facing width and height. These match logged option/dot and touch positions regardless of native display rotation. Offscreen positions are retained without clamping. |
| `pupil_diameter_px` | Eye 0 pupil diameter in camera pixels, as supplied by the tracker. |
| `eye_valid`, `rejection_reason` | Eye validity (`1`/`0`) and reason such as `blink`, `lost`, `stale`, or `tracker_error`. Invalid samples write `nan` for both position coordinates and pupil diameter. |
| `screen_ready` | `1` once the task has supplied its screen geometry. During setup, `0` means screen coordinates are still `nan`; a valid pupil measurement can already be recorded. |
| `session_id`, `frame_sequence` | Tracker service and camera frame identifiers. There is no poll/sample index. |

Thus, after accurate calibration, looking at a stimulus positioned at `(x, y)` should record that same
participant-centered pixel position. Column names are unchanged. Older eye CSVs used native centered axes;
the existing `eye_recording_screen` message now identifies `coordinates=centered_subject_pixels`.
The existing main-thread `get_position()` API continues returning subject-scene
fractions. Applied calibration, UART/filter settings and screen geometry are recorded in
the block's message log. Calibration and geometry are captured when each measurement is queued. CSV storage
uses a fixed-size buffer and an 8192-measurement queue, flushes about once per second, and drains accepted
measurements before UART shutdown. Queue overflow or disk failure reports incomplete recording through a
warning without blocking acquisition or presentation. Freshness checks for live gaze still account for camera result age and UART round-trip time internally; those estimates do not replace acquisition timestamps.

CPU Affinity for Timing-Critical Tasks
--------------------------------------
The `active_foraging` and `play_video` tasks treat CPU core `0` as the timing-critical presentation core.

- The main `active_foraging` process, including stimulus presentation and touch-event detection, pins itself to CPU `0` before entering the trial loop.
- `play_video` measures the main display and starts the experimenter preview on worker cores. For each clip, its ffpyplayer `spawn` worker also starts on the worker-core pool and prepares either the whole clip or the first two bounded chunks before playback. Only the main presentation thread moves to CPU `0` for the exact, refresh-locked frame loop; it returns to worker cores between clips while the preparation worker remains off CPU `0`.
- Non-timing-critical child processes such as the background trial-generation worker and the experimenter preview process inherit the remaining CPU cores. This keeps the `play_video` experimenter preview off CPU `0` as well.
- This is necessary because `multiprocessing` children inherit the parent's CPU affinity by default. To prevent workers from inheriting CPU `0`, the parent process is first moved onto the non-zero worker-core pool, the child processes are spawned, and then the parent is pinned back to CPU `0`.
- For the intended timing behavior on Linux or Raspberry Pi, CPU `0` should also be isolated from normal OS scheduling at the kernel level, for example with `isolcpus`, `nohz_full`, `rcu_nocbs`, or an equivalent cpuset-based setup.
- Launch the task from a shell or service whose affinity mask still includes CPU `0` and the worker cores. If the launcher has already removed CPU `0` from the process affinity mask, the task cannot pin the main presentation process onto that core.
- Event, message, and behavior logs for `active_foraging` are buffered during the timing-critical portion of a trial and flushed only in the between-trial gap, so synchronous disk flushes do not run while the initiation cue, stimulus presentation, touch detection, and reward delivery are active.
- The root-menu system diagnostic uses the same CPU 0 placement for its refresh-rate and flip-lock measurements and reports affinity failure as a diagnostic error.

Active Foraging Hardware Signals
--------------------------------
When `active_foraging` runs with `raspi=true`, the hardware outputs are split across Raspberry Pi GPIO and the Pi-Plates DAQC2plate:

- `sync_bar.sync_pin`: Raspberry Pi BCM GPIO pin used for sync bar signals, default `18`. The output is updated in the PsychoPy flip callback for every sync bar inversion when the bar is enabled and GPIO is available.
- `daq.address` or top-level `daq_address`: DAQC2plate address for pump and buzzer output, default `0`.
- `pump_pin`: DAQC2 DOUT bit for pump reward delivery, in the range `0` through `7`.
- `buzz_pin`: DAQC2 DOUT bit for the timeout buzzer, in the range `0` through `7`.

Pump and buzzer writes use `piplates.DAQC2plate.setDOUTbit(addr, bit)` for logical on and `clrDOUTbit(addr, bit)` for logical off. DAQC2 DOUTs are open-drain outputs, so the terminal voltage is inverted for a pulled-up digital signal: setting a DOUT bit pulls the terminal near `0 V`, while clearing it turns the transistor off and lets the terminal return to `5 VDC`. The checked-in active-foraging configs use `pump_pin=0` and `buzz_pin=1` as DOUT defaults.

The launcher setup scripts use the same mapping by default: `task/pulse_pump.py` primes the pump on DAQC2 `DOUT0`, and `task/pulse_buzzer.py` tests the buzzer on DAQC2 `DOUT1`.

Active Foraging Timing
----------------------
The main visual timing parameters in `active_foraging` are interpreted by the presentation mode, not as abstract global delays. Any finite duration is accepted; it does not need to be an exact refresh interval. Each visual phase is planned for the nearest achievable refresh transition using the measured synchronized display rate, while the exact configured request is retained in the event log. `requested_task_time_ns` and `task_time_ns` expose flip-submission and realized-flip timing. Minimum semantic rules remain: `choice_time` must be positive, and when `sequential=true` or `is_memory=true`, `duration` must be positive. `pump_delay_time` remains a wall-clock delay before reward delivery.

- `duration`: stimulus display duration. When `sequential=true`, this is the on-screen time for each individual stimulus in the sequence. When `sequential=false` and `is_memory=true`, the full array remains visible for `duration`, then the task switches to dot-only choice for `choice_time`. When `sequential=false` and `is_memory=false`, `duration` must be exactly `0`; the full array appears on the first choice frame and remains visible for `choice_time` only.
- `dot_interval`: minimum time from a pre-stimulus dot cue to the corresponding image reveal. In simultaneous modes it applies to the initial array of dots.
- `isi`: time from an image's offset to the next dot cue during sequential Active Foraging. Match2Cue and AFC Trial Sequence continue to use their own `isi` settings.
- `choice_time`: response-window extension after the stimulus display phase defined by the active mode. In simultaneous non-memory mode the response window starts on the first frame of the full array and lasts `choice_time`, with the full array remaining visible throughout. In memory modes, the response window begins only after the stimulus display phase has finished and lasts `choice_time`, with only the remembered dot locations visible.
- `iti`: a separate inter-trial interval after the entire reward interval or timeout interval,
  immediately before the next initiation cue. Early pump completion does not start the ITI early,
  and a double reward does not consume any of the ITI. The old `ibi` config/CLI name remains accepted
  only as a deprecated compatibility alias.
- `pump_delay_time`: delay in seconds between a rewarded choice being made and the first pump pulse. It applies only on rewarded trials with at least one configured pump pulse, and defaults to `0.0`.
- `pump_pulse_time_seconds`: duration in seconds that the pump output remains on for each reward pulse.
- `inter_pump_interval`: delay in seconds between repeated pump pulses. When omitted, it defaults to `pump_pulse_time_seconds`, preserving the previous behavior.

Optional fixation gating uses these active-foraging settings:

```json
"wait_for_saccade_on_dot": true,
"require_saccade_to_all_options": true,
"fixation_window_radius": 150,
"fixation_criteria_s": 0.1,
"saccade_wait_timeout_s": 1.0
```

Automatic offset recalibration is optional and defaults to `false`:

```json
"eye_tracking": {
  "enabled": true,
  "automatic_recalibration": true
}
```

The top-level `automatic_recalibration` flag is also accepted. An explicit
`eye_tracking.automatic_recalibration` value takes precedence when both are set.

It requires enabled, calibrated eye tracking and takes effect at accepted pre-stimulus
dot fixations (`wait_for_saccade_on_dot` in active foraging). Other tasks using the shared
dot gate can use the same setting; tasks without that gate make no automatic corrections.
At the first accepted fixation on each displayed dot, the gate treats the target's
position as ground truth for the smoothed eye sample at or immediately before **50 ms
before acceptance**. It moves `x_offset` and `y_offset` **5% toward** the offsets that
would map that sample to the target. Gains, cross terms and quadratic terms stay unchanged.
Repeated polls or refixations on an already accepted dot do not apply more corrections;
a new dot presentation starts a fresh opportunity. Unaccepted fixation never updates the
calibration, even when gaze is stable outside the target window. Missing, stale, invalid or
pre-dot samples are ignored; fixations without sufficient history at the reference time are skipped.

In active foraging and RSVP, press **C** on either display while exactly one dot or option
target is visible to align the latest valid gaze to its center. This changes only the offsets,
applying the full correction rather than the automatic 5% step. It works with
`automatic_recalibration=false` and, in active foraging, without the fixation gate.
Eye tracking must be enabled. Multiple targets (including lingering dots), blank/grey screens,
stale or invalid gaze, and samples preceding the displayed scene are ignored. Editing a setting
consumes its own keystrokes. A manual correction does not itself accept fixation or deliver reward.

Corrected mappings are shared immediately with gaze reads, preview and subsequent CSV
samples. The extra history is bounded, and no fitting, serial calls or disk writes happen
during correction. After any corrections, normal completion or experimenter exit writes
one `calibration.json` in the block directory. The manager imports it for the next block
and the subject's saved calibration; standalone tasks can load it with
`eye_tracking.calibration_file`. Manual corrections use this same save/import path and are counted
separately in `manual_recalibration.update_count`. The flag itself is not inherited from a saved calibration.

`wait_for_saccade_on_dot` defaults to `false`. Enabling it requires `isi > 0` and
enabled, calibrated eye tracking. The radius is in subject-display pixels, and the
fixation criterion requires a continuous interval of valid gaze inside that circle.
The existing sample-based fixation detector runs with eye acquisition; the presentation
thread only reads its result. Missing, stale, and invalid samples cannot earn fixation.
An unavailable read while the acquisition lock is busy preserves the previous acceptance
and visibility. That acceptance still expires from its last verified camera sample;
unavailable reads neither renew freshness nor postpone saccade or choice deadlines.
Light grey window outlines appear only in the experimenter preview.
When fixation gating is enabled, the experimenter screen also has a **Fix radius**
button. Click it, or focus it with Tab and press Enter, to edit
`fixation_window_radius` in pixels. Confirmed edits take effect at the next trial
for both gaze detection and the grey outlines. The existing `live_setting` message
logs record the initial value, confirmations, and applied changes.
The preview checks that options can fit at the new separation before accepting a radius edit.

In sequential active foraging the gate needs at least two distinct camera observations.
After acceptance it keeps checking the target through the remaining dot interval and
the image. A confirmed loss aborts the attempt without reward, logs `fixation_broken`
and clears a visible image at the next possible refresh. During the existing gap before
the next dot or choice, a delayed observation can still invalidate the image if it
predates offset. Gaze is free to leave after offset. Check offline eye records for
late samples that arrived after the next cue.

In sequential mode, `require_saccade_to_all_options` defaults to `true`: every dot
requires gaze arrival before its saccade deadline and accepted fixation before revealing
its stimulus. With `false`, only the first dot is required. Later dots offer an optional
fixation window of `saccade_wait_timeout_s`; if fixation is not accepted by that deadline,
the concealed stimulus is skipped and the trial continues to the next dot or choice.
A brief gaze arrival does not extend this optional window. Skipped options remain dots
and can still be chosen after the first option has been revealed, including in non-memory
mode. Skips are recorded as `option_skipped` messages, without an aborting `saccade_timeout`
event. Every dot retains the configured minimum dot interval; skipped stimuli add no stimulus-duration
or inter-stimulus hold. This option applies only when sequential fixation gating is enabled;
it does not enable eye tracking or `wait_for_saccade_on_dot` by itself.
In non-sequential mode, each option appears only while that option is fixated, returning
to its dot when fixation is lost. With `is_memory=false`, `duration` must be `0.0` and
the choice window opens at the initial `options_dot` flip. The subject has exactly
`choice_time` to inspect and choose options; waiting for fixation never delays or extends
that deadline. The minimum dot interval still applies before a stimulus can be revealed.
With `is_memory=true`, the stimulus timer starts with the first revealed option after
the minimum dot interval, followed by dot-only choice.

Active Foraging accepts `dot_interval` and `isi` as seconds or nonempty lists
of seconds. The task draws one entry per list uniformly with replacement on each
attempt. The draw for `dot_interval` applies to every dot on that attempt. Use
`"dot_interval": "isi"` to share the ISI draw, as in the ephys config. Omitting
`dot_interval` also shares the draw for existing configs. All dot values must be
positive when gaze-gated reveals are enabled. The inter-offer gap can be zero.
Behavior rows record the requested seconds, scheduled seconds, and frame counts
for both phases in `dot_interval_s`, `scheduled_dot_interval_s`,
`dot_interval_frames`, `isi_s`, `scheduled_isi_s`, and `isi_frames`. Use the actual
flip timestamps for realized timing because a gaze wait can extend the dot interval.

`choice_delay` adds a delay in seconds between the final stimulus offset and the
choice period in sequential or memory modes. Use a single value or a nonempty
list of finite, nonnegative values. The task samples a list entry uniformly with
replacement on each attempt, independently of stimulus and placement draws.
For a 250 ms image at 60 Hz, delays of `0.2`, `0.3` and `0.4` give planned intervals
of 450, 550 and 650 ms from second image onset to the choice cue. The behavior row records the draw in
`choice_delay_s`. Measure realized delays from the flip timestamps.
Omitted, `null` and `0` all mean no delay and no extra display flip.
Positive delays use the nearest whole number of display frames.
For example, `0.066` is four frames (about 66.7 ms)
at 60 Hz. During the delay, option images are hidden, existing location dots remain,
and any required initiation-cue hold stays active. The choice tone and the full
`choice_time` window begin together on the subsequent choice flip. Touches timestamped
before that flip are ineligible, even when the input arrives during choice. The delay
onset is logged as `choice_delay_start`, alongside any option-offset events.
Simultaneous non-memory trials share one window for presentation and choice.
`--choice_delay 0.15 0.3 0.45` overrides the JSON value.

In every active-foraging mode, an option touch is eligible only after at least one option image has
actually flipped onto the subject display in that trial. Fixation acceptance alone does not unlock
choice. Early touches are consumed and logged as `choice_touch_rejected` messages with
`reason=no_option_revealed_at_touch`; held touches require release and a fresh press. Buffered presses
whose onset precedes the first image flip are also rejected, even if processed after that flip.
After the first reveal, any option can be selected, including one not yet revealed. This eligibility
rule does not restart or extend the choice window, and trials with no reveal cannot produce a choice.

`saccade_wait_timeout_s` is a positive number of seconds, or `null` to disable saccade
timeouts. It measures time from the most recent new-dot onset until valid gaze first
enters an option's fixation window; the fixation-duration criterion may finish later.
Required sequential dots get a fresh deadline for gaze arrival. Optional later dots
instead use that duration as a fixed window to complete fixation before skipping;
this mode requires a finite timeout (`null` is rejected). Simultaneous trials
have one deadline from the initial `options_dot` flip until gaze reaches any option.
Subsequent gaze loss does not restart that deadline. In non-memory mode, a timeout
equal to or longer than `choice_time` has no effect; a shorter timeout can end the trial
early if no dot is reached. A required saccade timeout clears the display, waits the normal
outcome interval without pump pulses (as for hold failure), then starts the full ITI.

Every completed non-timeout trial reserves a fixed reward interval from the actual post-choice gray-screen
flip. Its duration is derived from the largest pulse count in `reward_to_pulse_map`, across all
configured levels, rather than from the chosen option or the options sampled on that trial.
With the standard level-3 double reward, the duration is
`pump_delay_time + pump_pulse_time_seconds + inter_pump_interval + pump_pulse_time_seconds`.
A level-2 single reward waits the remaining `inter_pump_interval + pump_pulse_time_seconds`
after its pulse. Zero-pulse outcomes, including trials with no response, wait the entire reward
interval. If no pump pulses are configured at any level, the reward interval is zero.

Timeout trials instead use `timeout_duration_seconds`, with no reward interval or pump train
added, and then receive the full ITI. Timeout takes precedence if a level is mapped to both a
timeout and pump pulses. Pump timing values and the timeout must be finite and non-negative;
pulse counts must be non-negative integers.

For example, with delay `0.2 s`, pulse width `0.25 s`, gap `0.1 s`, and ITI `0.2 s`, all
non-timeout outcomes have a `0.8 s` reward interval followed by `0.2 s` ITI. A `1.5 s` timeout
instead gives `1.5 s` timeout followed by `0.2 s` ITI. Reward/timeout durations use monotonic
wall-clock deadlines; the ITI retains its existing nearest-refresh duration planning. Event
submission and log flushing occur within the ITI budget. Hardware or scheduling delays can
overrun an interval; overruns above `1 ms` are reported as `outcome_interval_overrun`, and neither
the final pump pulse nor the following ITI is shortened to hide them. Manual reward requests
during an automated outcome wait until that interval has finished.

Common `active_foraging` configurations:

- Config A: `sequential=false`, `is_memory=false`
  - `isi`: all choice-location dots are shown together before the stimuli.
  - `duration`: must be `0` when specified; omitted from saved block configs because this mode defaults to `0`.
  - `choice_time`: the full array appears on the first choice frame and remains selectable for this long.
  - Total selectable time: `choice_time`.

- Config A-memory: `sequential=false`, `is_memory=true`
  - `isi`: all choice-location dots are shown together before the stimuli, when greater than zero.
  - `duration`: the full array appears together for this long and choices are not accepted yet.
  - `choice_time`: after `duration` and any `choice_delay`, only memory dots remain visible and selectable for this long.

- Config B: `sequential=true`, `is_memory=true`
  - For each option in the trial: show that option's dot for `isi`, then show that stimulus for `duration`. After every stimulus except the last, hold the post-stimulus dot scene unchanged for `isi` before the next option's dot cue.
  - After each stimulus disappears, its location remains as a memory dot.
  - After the final stimulus and any `choice_delay`, the task enters a dot-only choice period for `choice_time`.
  - `iti` starts only after the resulting reward or timeout has finished.

Active Foraging Positioning
---------------------------
`placement_distribution` selects option placement for active foraging and match-to-cue. The default,
`"circle"`, preserves the existing circle placement and random sampling. `"uniform"` samples X and Y
uniformly over the allowed screen rectangle on each trial, rejecting overlaps with previously placed
stimuli. The rectangle accounts for `display_margin` and the full participant-facing image dimensions, so every
stimulus stays inside the allowed area. In uniform mode, `center_point` and `fixed_positions`
are inactive. A non-null `stim_range_radius` instead defines an exclusion disk around the initiation
cue: every option/dot center must be at least that many pixels from the cue center. `null` or zero
means no exclusion; negative or non-finite values are rejected. With initiation disabled, the reference
is screen center. A disk that covers the entire allowed rectangle raises a configuration error.
Sampling is uniform in area over the remaining region, subject to separation.

Gaze-gated active foraging requires center distances greater than both twice the
longest touch-box edge and the current fixation radius. For 180 px images and a
1.25× touch scale, this gives 450 px at the default 300 px fixation radius.
The 400 px initiation-cue exclusion remains separate. The task logs the applied
threshold in `min_center_distance_px`. Fixation windows can overlap at the edges,
but neither option center can satisfy the other gate. For two uniform options, a
spacing violation discards the entire pair. Every allowed pair has equal density
and neither point is pushed to an exclusion boundary. A location with more room
for a partner can occur more often in the marginal distribution.

In circle mode, `center_point` uses PsychoPy-style centered pixel coordinates in the participant's view: `[0, 0]` is screen center, positive X is right, and positive Y is up. `[-500, -500]` therefore means 500 pixels left and down from screen center. `null` also means `[0, 0]`. The task uses these coordinates directly for placement, touch/fixation tests and logging; the display
adapter alone maps them to the native framebuffer for rendering.
`screen_px` in `position_assigned` now uses the actual screen center as its origin, and the redundant
`psychopy_pos` entry is omitted. Circle placement never changes the coordinate origin.
`choice_touch_x`/`choice_touch_y`, and the existing `sampled`/`clamped` position diagnostics in the
other AFC tasks, use this same participant frame. The existing `resolved_main_scene_size` message
records native size, participant-facing size, OS output rotation and `stimulus_rotation_deg`.
In `stimulus_placement`, `center_bounds_px` is `(left, bottom, right, top)` in this frame, and
`valid_arcs_rad` uses counterclockwise angles from participant-right. The checked-in configuration
positions already use participant coordinates and retain their displayed locations; no runtime
conversion of configuration coordinates is performed.

`stim_range_radius` is the circle radius in pixels. When it is `null`, it defaults to half the distance from an interior `center_point` to the closest screen edge. Circle centers on or outside the screen edge require an explicit positive radius; circles may extend off-screen.

`display_margin` is the minimum clearance in participant-view pixels between **any part of the stimulus image** and each screen edge (default `0`). A single number applies to all four edges. A tuple, or JSON array, specifies `(left, right, top, bottom)` separately; for example, `"display_margin": [100, 150, 200, 50]`. Edge names always refer to the participant’s view, including on rotated displays. Every value must be finite and non-negative. In circle mode, active foraging intersects the circle with the rectangle inset by that margin plus half the participant-facing image dimensions before the first trial. Random positions are sampled directly and uniformly along the remaining arcs, so no off-screen proposals need to be rejected at trial time. Overlap rejection uses the actual touch hit boxes (1.25 times image size for touchscreen active
foraging and match-to-cue). Fixed layouts with intersecting hit boxes are rejected. Image edge
clearance still uses the full image footprint. Geometry is prepared outside the presentation loop. All AFC variants share the same overlap checks. Authored image sizes remain `[width, height]`; their native axis-aligned bounds swap after a 90- or 270-degree software turn. Placement uses the participant-facing dimensions of the actual framebuffer, so margins hold across display rotations. A circle with no usable arc raises a configuration error before trials begin.

For example, on the rig's `1600x2560` participant-facing screen, `center_point: [-500, -500]`, `stim_range_radius: 500`, `image_size: [150, 150]`, and `display_margin: 200` produce an arc toward the central region while excluding positions too near the left edge. A radius of approximately `707.1068` would make that circle pass through `[0, 0]` exactly. The initiation cue is separate and must still have an on-screen center or `null`.

When `self_initiation=true`, active foraging and match-to-cue require four self-initiation settings.
They may be omitted when self-initiation is disabled. `initiation_cue_center_position` is either
`null` for the screen center or `[x, y]` in the same participant-centered, Y-up coordinates as `center_point`.
`initiation_cue_style` is `"checker"` for the legacy Gaussian-masked checkerboard,
`"dotted_checker"` for that checkerboard with a centered black dot (diameter approximately 20% of cue width),
or `"blob"` for a Gaussian-faded cue in `init_dot_color`. All styles have the same dimensions and
Gaussian mask and darken when pressed; the dotted checker's center dot stays black.
`hold_cue_to_init_time_s` is the cue-hold duration required to initiate a trial.
`hold_before_choice=true` keeps the pressed cue visible and requires that hold through the pre-choice phases.
A current touch anywhere inside the cue counts, including a finger already down when the cue
appears or sliding into it from nearby. A buffered touch that began and ended between polls also counts
when its validated event time is at most 100 ms old and its position is inside the cue.
Required hold time starts when contact is observed with the cue visible. Further contact
evidence must span the requested duration; an isolated tap or a stationary cursor cannot
complete a required hold. A touch released during the pressed-feedback flip needs renewed
contact before initiation can qualify, including when the requested duration is zero.

Active foraging uses a fixed 300 × 300 pixel initiation cue and a centered
350 × 350 pixel hit box for both acquisition and holding: 25 pixels beyond each cue edge.
Other tasks retain the shared default hit box of 1.50 times the cue width and height. Missing
contact can recover within 200 ms without restarting the hold. Pre-choice transitions require
contact evidence from the last 100 ms and a position inside the hold region. Older evidence
pauses progression until renewed contact arrives; cursor position alone never refreshes it.
Buffered contacts use their event times rather than their later poll times for freshness and
hold timing. A buffered recovery within the 200 ms tolerance can preserve the hold even
when delivered late; progression still requires evidence from the last 100 ms.
For a touch that is still down, a validated press timestamp can establish
that it returned before the gap deadline even if the poll was delayed; current pressure
still provides the latest contact evidence. A late press or an already-expired hold cannot
be rescued. Initiation, pre-choice holding, and match-cue touch detection share each sampled
contact, so one consumer cannot discard evidence needed by another.

Off-cue touches use the same 200 ms hold-loss tolerance as missing input, regardless
of distance from the cue. Only on-cue contact can sustain the hold or allow progression.
Touches timestamped before choice onset cannot select an option in required-hold trials.
One input poll after the choice-closing flip captures buffered taps from the last visible
refresh. It accepts only validated timestamps inside the actual choice interval and adds
no wait or display flip.

The current input path exposes one mouse-style position, not individual touchscreen
contacts. Simultaneous on-cue and off-cue fingers cannot be distinguished reliably;
the hold tolerance covers brief changes in the reported pointer position.

A longer break aborts only the current trial and logs `initiation_cue_release` at the first
missing-touch observation. These tolerances apply to
the shared main-task presenter; touch-and-hold training retains its separate release behavior.
Active-foraging block settings
record `hold_max_break_s`, `hold_confirmation_window_s`, and `hold_hitbox_scale` for analysis.
The thresholds bound software tolerance; their effect on false positives and false negatives
still needs observation on the rig. In active foraging, the normal
outcome interval without pump pulses precedes the full inter-trial interval.
Active foraging has no fixation cross. Legacy `fixation_size` values are ignored.
Initiation cues, option dots and the experimenter gaze outlines remain available.

Active foraging and match-to-cue also accept `"choice_period_idicator_tone": true`
(default `false`; the spelling shown is the config key). This produces a 50 ms pulse
on `buzz_pin` (DAQC2 DOUT bit, default `1`) in the display flip callback that opens
the choice period. With `hold_before_choice=true`, it signals that the subject may
release the cue. It also works without cue holding, across sequential, simultaneous,
memory, and non-memory modes, including gaze-gated choice onset.
The offset runs independently so the pulse does not block responses or extend the
choice window. A timeout or task exit cancels a remaining pulse; its timer cannot
truncate the timeout buzzer. Edges use the existing `buzzer_on` / `buzzer_off` events,
with a requested ON duration of `0.050` seconds. As with other task outputs, physical
sound requires `raspi=true` and available DAQC2 hardware; otherwise only events are logged.
The option is currently enabled only in
`config_files/csc2/yuri_headfix_train_seq_mem_hold_saccade_20261111.json` and
`config_files/csc2/yuri_headfix_train_seq_mem_hold_20261109.json`.

- In circle mode, `fixed_positions=true`: locations retain their evenly spaced native-framebuffer layout around the circle. The spacing angle is `2*pi / num_afc`, and the first location is offset by half that spacing from the point directly below the circle center in native coordinates. A fixed location whose full image crosses `display_margin` raises a configuration error rather than moving or dropping an option.
- In circle mode, `fixed_positions=false`: locations are random points on the circle, with rejected draws when stimulus bounding boxes would overlap.
- Active foraging accepts `--placement_distribution circle` or `--placement_distribution uniform` to override JSON placement.
- Custom `center_point`, `stim_range_radius`, and `display_margin` values can be provided in JSON or as `--center_point X Y --stim_range_radius R --display_margin M`. The margin flag also accepts four values: `--display_margin LEFT RIGHT TOP BOTTOM`.

Active Foraging Subject Maps
----------------------------
`active_foraging` requires a JSON config and an exact, case-sensitive `subject` value. Both `freq_space_tsv` and
`reward_space_tsv` must be objects mapping subject names to paths; scalar path values and command-line path
overrides are not supported. The task resolves both maps before opening a window. If `subject` is unset, absent
from either map, or resolves to an empty/non-string path, the task exits with an error.

```json
{
  "subject": "Yuri",
  "freq_space_tsv": {
    "Yuri": "./task/resources/csc2/freq_space_TY.csv",
    "Buzz": "./task/resources/csc2/freq_space_SB.csv"
  },
  "reward_space_tsv": {
    "Yuri": "./task/resources/csc2/reward_space_TY.csv",
    "Buzz": "./task/resources/csc2/reward_space_SB.csv"
  }
}
```

When the experiment manager launches the task, its generated block config supplies the selected full subject name,
so the subject keys in these maps must match the names in the launch config's `subjects` object.

Active Foraging Reference Options
--------------------------------
The December ephys config (`config_files/csc2/af_ephys_20261218.json`) uses an 8% probability per trial attempt
and 58 reference shape–color pairs. Each environment has a high-ending and a low-ending line on each axis.
Six lines use 6–7 consecutive pairs and both shape-high lines use 9. Every endpoint is inside a complete
5 × 5 neighborhood at its target reward level. Across environments, the absolute Pearson correlation along
each line is at most 0.190 after Gaussian smoothing with σ = 0.75 bins on both circular axes.
[Reference CSV](task/resources/csc2/reference.csv) · [Expanded-grid reference CSV](task/resources/csc2/expanded_reference.csv)

```json
{
  "reference": {
    "enabled": true,
    "ref_prob": 0.08,
    "definition": "./task/resources/csc2/reference.csv",
    "luminance_levels": [8]
  }
}
```

- Each attempt independently replaces option 1 with probability `reference.ref_prob` (0 to 1). The number
  shown varies by block. Disabled or missing `reference.enabled`, or a probability of zero, preserves the original
  frequency map and option placement.
- The launcher reshuffles the CSV each cycle. Each definition has its own history and position in
  `state.json` under `active_foraging_reference`. Shape and color indices are zero-based.
- Reference option centers are sampled from a screen-aligned grid with spacing of at most 200 participant-view
  pixels. The grid respects image margins, the uniform-mode initiation-cue exclusion, and the space required
  for the other options. A center must be more than 400 px from every visible presentation of that shape–color
  pair in its current position cycle. When the grid is exhausted for that pair, the next visible presentation
  starts a fresh cycle. The launcher saves each pair's current cycle in `position_history` at block close,
  keyed by `"shape_index,color_index"` with `[x, y]` centers. Each `reference_option` message includes `screen_px`.
- `reference.luminance_levels` optionally limits reference options to a non-empty list of zero-based palette
  indices. Within each complete permutation, counts across distinct levels differ by at most one for
  the full list and for each reference set. Across as many consecutive permutations as there are levels,
  every reference row appears once at each level. The schedule resumes across blocks with the reference
  cursor and assumes the allowed levels stay the same. The task preloads the allowed image variants.
  When the list is omitted, references inherit the ordinary levels and any configured luminance weights.
  With unequal weights, each complete permutation allocates each level within one presentation of
  its weighted target. Each `reference_option` receipt records the luminance and permutation position.
- Top-level `use_luminance_levels` limits ordinary active-foraging options to the listed zero-based palette
  indices. For example, `"use_luminance_levels": [5]` selects the middle luminance of the 11-level CSC2
  palettes. Omit the field to use the full palette. An explicit `reference.luminance_levels` takes
  precedence for references.
- `luminance_level_dist` assigns one probability to each luminance level in palette order. The probabilities
  must sum to 1 within rounding tolerance. If `use_luminance_levels` is set, the task renormalizes the
  probabilities over those levels. Omit `luminance_level_dist` for uniform sampling.
- Only a visible reference advances the sequence, even if no choice follows. If fixation or hold fails before
  onset, the next attempt gets a fresh draw. The unseen row stays next in the sequence.
- When all options appear, references occupy an expected `ref_prob / num_afc` of option slots (4% here).
  The correction accounts for sampling without replacement and duplicate swaps. Pairs already at or above
  their target from references alone receive zero ordinary weight. Other targets scale proportionally.
- At setup, `active_foraging_reference.frequency_correction` caches weights and expected frequencies at
  index `shape_index * n_colors + color_index`. Changes to either input file, grid dimensions, `num_afc` or
  `ref_prob` trigger recalculation. The correction operates on base pairs and can be reused when luminance
  settings or block length change.
- In the block's `config.json`, `reference_info` records the starting shuffle, position and weights. At block end
  it records the displayed rows in order as `ref_set` and their count as `num_shown`. Rewards and logs follow
  the displayed stimuli. Look for `reference_option` in the message log and `is_catch_trial` and
  `reference_set_id` in the behavior log.

Active Foraging Color TSV
-------------------------
`active_foraging` expects `colors_tsv` to be a tab-delimited file with four columns: `id`, `r`, `g`, `b` (column name case is flexible, for example `ID R G B` also works).

- Include a header row.
- The first data row is treated as the background gray and is not used as a selectable stimulus color.
- Every later row is one displayable color definition with a unique integer ID and integer RGB values.
- Row order matters. After the background row, list all `n_colors` base colors for luminance index 0,
  then all `n_colors` base colors for index 1, and continue in that order.
- The number of non-background color rows must equal `n_colors * n_lum_levels`.

Example:

```tsv
id	r	g	b
0	168	169	166
1	143	115	120
2	142	116	114
3	141	117	108
```

Match2Cue Task
--------------

Run the bundled native-SVG test configuration with:

```bash
python task/match2cue.py \
  --config test_configs/match2cue_test.json \
  --main_screen 1 \
  --experimenter_screen 0
```

Replace the screen selectors with the local display indices or RandR output names. The interface supplies them
automatically when launching the task as an experiment block.

Each trial runs `onset cue -> match cue/tap -> optional match-cue reward -> delay -> options -> choice -> optional
choice reward -> inter-trial interval`. The `match_cue_duration` and `delay_time` fields control the two added
visual phases. Option presentation uses the same `sequential`, `is_memory`, `fixed_positions`, `duration`, `isi`,
`choice_time`, `placement_distribution`, `center_point`, `stim_range_radius`, `display_margin`, and `num_afc`
semantics as active foraging.

The cue is sampled uniformly from the complete configured shape/color/luminance stimulus space. One exact copy
is guaranteed among the options; every other option is an independent random draw with replacement from that
same space. Therefore the cue may occur more than once. Selecting an exact match is correct. With the default
`tie_mode="random"`, a selected match is rewarded with probability `1 / matching_option_count`, preserving the
legacy behavior. With `tie_mode="all"`, every matching option is rewarded if selected. An incorrect choice is
never rewarded.

`correct_num_pulse` is the positive number of pump pulses delivered for a rewarded choice and defaults to `1`.
`pump_delay_time` is applied once before that pulse train. `inter_pump_interval` is the delay between consecutive
pulses; when omitted, it defaults to `pump_pulse_time_seconds`. The pulse interval is not added after the final
pulse. `reward_match_cue_prob` is an independent probability from `0` to `1`, defaulting to `0`, that a fresh tap
on the displayed matching stimulus earns one pump pulse. The tap is accepted only while the matching stimulus is
visible; a held initiation press does not count. Reward delivery occurs after match-cue offset so the
configured `match_cue_duration` remains frame-accurate. Match-cue and manual rewards always use one pulse and are
not multiplied by `correct_num_pulse`.

The config has no frequency-space, reward-space, reward-level, timeout, or buzzer settings. Its `subject` field is
still required and is displayed and logged, but it does not alter task behavior.

Set `n_colors` to `0` to use SVG artwork exactly as authored rather than recoloring it. In this mode the color TSV
must contain exactly one data row—the background gray—and `n_lum_levels` should be `0`. With positive
`n_colors`, the task uses the same background-first palette layout as active foraging and requires exactly
`n_colors * n_lum_levels` non-background rows. `n_shapes` must match the number of rows in `shapes_tsv` in either
mode.

The match-to-cue event log adds `match_cue_on`, `match_cue_touch`, and `delay_start`. Both tasks log
`initiation_cue_release` when a required hold is broken for more than 100 ms. The behavior log records cue
and option feature indices, `matching_option_count`, `tie_mode`, `choice_correct`, `match_cue_tapped`,
`match_cue_reward_probability`, `match_cue_reward_delivered`, `reward_probability`, `reward_delivered`, and
`choice_reward_pulse_count`, in addition to the shared choice/touch timing fields. The existing
`reward_probability` and `reward_delivered` fields continue to describe the option-choice reward. The
experimenter preview shows the configured subject, current/total trial, and cumulative counts for correct choices,
incorrect choices, and individual reward pulses delivered. Correct and reward-pulse counts can differ because of
match-cue rewards, multi-pulse choice rewards, and random tie handling.

Configuration via JSON (required for tasks)
-----------------------------------------
All tasks in this repository must support loading a JSON configuration file as an alternative to specifying parameters via command-line arguments. The config file should allow you to set experiment-level parameters such as:

- `config_name` (string): stable, broad analysis-family identifier following the convention above; it is not a per-run or per-variant label
- `images_dir` (string): path to image resources
- `output_dir` (string): path where logs and metadata will be saved
- `n` (int): number of completed trials for AFC tasks (`active_foraging`, `match2cue`, `afc_csc1`,
  `afc_trial_sequence`). Completion requires a successfully registered choice, including incorrect
  or unrewarded choices. Cue-release aborts, gaze timeouts and unanswered response windows remain
  logged under unique, increasing `trial_num` values but do not consume `n`, in every configuration.
  The experimenter display shows both the attempt number and `Completed: completed / n`.
  Other tasks retain their existing trial semantics; `play_video` uses `num_clips` instead.
- `duration` (number): stimulus presentation duration in seconds. For `active_foraging` and `match2cue`, this must be positive when `sequential=true` or `is_memory=true`; when both are false, it must be `0` or omitted.
- `isi` (number; Active Foraging also accepts a list): inter-stimulus interval in Active Foraging and task-specific timing in other tasks
- `dot_interval` (Active Foraging only): pre-stimulus dot cue duration in seconds, a list of possible durations, or `"isi"` to share the gap duration
- `iti` (number): inter-trial interval in seconds for trial-based tasks
- `bg` (array of 3 ints): background RGB values in 0-255
- `seed` (int, optional): random seed
- `fullscreen` (bool, optional)
- `win_size` (array of 2 ints, optional)
- `fixation_size` (int, optional, ignored by active foraging)
- `image_size` (array of 2 ints, optional)
- `placement_distribution` (`"circle"` or `"uniform"`, optional): active-foraging and match-to-cue option placement; default `"circle"` preserves existing behavior
- `center_point` (array of 2 ints or null, optional): AFC-style stimulus circle center in participant-centered pixels (X right, Y up; null means `[0, 0]`)
- `stim_range_radius` (number or null, optional): circle radius in circle mode, or minimum option-center
  distance from the initiation cue in uniform mode, in pixels
- `display_margin` (non-negative number or four-number array, optional): active-foraging and match-to-cue minimum full-image clearance in participant-view pixels; a scalar applies to every edge, or use `[left, right, top, bottom]` (default `0`)
- `sync_bar.sync_pin` (int or null, optional): BCM GPIO pin for display-synchronized sync bar signals, default `18`; null keeps visual synchronization without GPIO
- `sync_bar` (object, optional): shared display synchronization options described below
- `daq.address` or `daq_address` (int, optional): DAQC2plate address for task hardware outputs
- `pump_pin` and `buzz_pin` (int, optional): DAQC2 DOUT bits, not Raspberry Pi GPIO pins

PsychoPy experiment tasks accept the following optional `sync_bar` block. Omitting it leaves the bar disabled. Maintenance tools such as the RGB adjuster, system diagnostic, and pump/buzzer utilities do not display a sync bar:

```json
"sync_bar": {
  "enabled": false,
  "sync_pin": 18,
  "height": 20,
  "interval_mean_seconds": 1.0,
  "interval_variance_seconds": 0.2
}
```

The same `sync_bar` object can be set at the top level of an experiment launch config.
When present, it replaces each block's entire `sync_bar` configuration, including values
injected from experiment state and any legacy top-level `sync_pin`. Omitted fields use
the defaults above (including BCM pin `18`); `enabled: false`
disables the bar for every block. The resolved settings are saved in every block's logged
`config.json`. Without a launcher-level object, blocks retain their own settings.
`sync_pin` belongs inside `sync_bar` in both task and experiment configs. For older task
configs, a top-level `sync_pin` is still used when the nested pin is absent. A nested
`sync_pin` takes precedence, including an explicit `null`. Tasks with a `--sync_pin`
command-line option apply that explicit override to the nested setting.
`config_files/interface/rpi_launch_config.json` enables the experiment-level bar,
including its static version on the idle mask, using BCM GPIO 16 (physical header pin 36).
Choose a sync pin that is free on the rig. In particular, Pi-Plates reserves BCM GPIO 23
(physical pin 16), so it cannot also serve as the sync output when using the DAQC2plate.
Pi-Plates also uses BCM GPIO 7, 9, 10, 11, 22, and 25; GPIO 18 may be used by optional
features, and GPIO 24 is reserved. GPIO signals on physical pins 27–40 are unused by
Pi-Plates; other attached devices or enabled interfaces may still use them. See the
[Pi-Plates pin assignments](https://pi-plates.com/getting_started/) and the
[Raspberry Pi header map](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html).

The enabled bar contains five alternating black and white rectangles at the top of the
subject's view, accounting for software rotation. The experimenter preview shows a
small sync status indicator (including a static codeword status, described below). Each rectangle is
`subject_screen_width // 5` pixels wide; `height` is in pixels.

With the bar enabled, every block uses this framing protocol (replacing the older four slow pulses):

| Packet | Fields, transmitted left to right | Duration at 15 bits/s |
| --- | --- | --- |
| Start | `111001010110010010` (18-bit start marker), experiment number (8 bits), block number (8 bits) | 34/15 s ≈ 2.267 s |
| End | `110110101001100010` (18-bit end marker), year minus 2000 (7 bits), month (4 bits), day (5 bits) | 34/15 s ≈ 2.267 s |

All numeric fields are unsigned, **most-significant bit first**, with leading zeros. The marker
hex values are `0x39592` and `0x36A62`; transmit exactly 18 bits, not a padded 24-bit word.
`1` is phase 1 (white/black/white/black/white) and GPIO HIGH; `0` is phase 0
(black/white/black/white/black) and GPIO LOW. A bit is a held level for 1/15 second;
repeated identical bits hold that level without extra edges. Screen and GPIO changes share the
same display-flip callback. Each bit occupies an integer number of display refreshes rounded
up to at least 1/15 second (four refreshes at 60 Hz); other refresh rates or missed refreshes
can lengthen a packet. There are no faster catch-up pulses and the final bit gets its full hold.

The start marker occurs once per **block**, not once per behavioral trial. Stimulus presentation
waits for the entire start packet. Immediately before the first bit, enabled eye acquisition is
gated as described above. Enabled experiment video must supply actual encoded picture data,
including fresh output after task/window setup; a spawned process, a file header, or a startup
sleep does not count as readiness. Failed video readiness aborts the launch. Recording can include
setup time; the marker identifies the beginning of the encoded block.

When task presentation ends (including an orderly user exit), the task window becomes a blank
background mask and sends the end/date packet before stopping eye acquisition, closing event
logs, or releasing the display/GPIO. The date is the **experiment's local start date**, matching
its folder name, even across midnight. After the last data bit is held, a synchronized flip
returns the bar and GPIO to phase 0. Experiment video remains running through this footer.
The launcher keeps the block busy through footer completion and cleanup; loops and rapid
selections cannot launch another block early. An incomplete header or footer stops the loop and blocks
further manual launches in that experiment; end the experiment before starting a new one.
Forced termination/power loss can leave a packet incomplete and is not a valid end marker.

Managed experiment and block numbers must fit 1–255; overflow is rejected rather than wrapped.
Standalone tasks use experiment/block `0/0` and their local session start date. Years must fall
within 2000–2127. `sync_protocol.json` records the marker definitions, encoded identity/date,
and whether the header and footer completed. Event-log lifecycle codes 121–124 (`sync_start_begin`,
`sync_start_end`, `sync_end_begin`, `sync_end_end`) distinguish first displayed bits and completed
final holds. Ordinary visual/GPIO transition events continue throughout both packets, only on
actual changes. `block_end` remains the final log row and occurs after the footer.

These 18-bit markers are intended for this **structured stream**, not arbitrary binary noise.
Their shifted boundaries have been checked against every possible 16-bit payload, including
slow normal-train transitions, adjacent packets, and the return to idle. Normal intervals must
be at least three encoded-bit periods (at least 200 ms); incompatible settings are rejected.
The enabled launch config's minimum is 500 ms. Decode complete markers with their bit timing
and then exactly 16 payload bits; damaged timing/markers should be rejected, not guessed.
The payload has no checksum or error correction. Physical display/video/GPIO timing still
requires validation on the recording rig.

Active foraging and RSVP can opt into scene-aligned synchronization with the top-level
`"sync_override": true` setting in their task config. The bar must also be enabled by the
task or launcher. Missing or false `sync_override` keeps the standard randomized train.

- **Active foraging** inverts the bar on each major displayed trial transition, including
  initiation cue, dots, offer reveals and clears, go cue, and the outcome clear. When two
  events share a display swap, such as the last offer offset and delay onset, they share
  one inversion. Random sync resumes after the trial display clears and runs
  through the inter-trial interval. Trial markers leave the random timer intact.
  A standalone sync swap is deferred near the next cue so it cannot use the
  display time reserved for that cue. The cue still emits its own marker.
- **RSVP** inverts the current bar phase on each actual stimulus onset and clear,
  including interruptions. The phase holds through the timed grey gaps. The random
  train runs while waiting to acquire or reacquire fixation and during timeouts.
  When images resume, the first onset inverts whatever phase the idle train left.
  Use the logged event label to identify an onset or clear. Either can be a rising
  or falling edge.

Task markers ride the existing display swaps without a sync-only swap or a framebuffer
copy. The same swaps set GPIO when configured. Task frame-flip rows share the exact
display timestamp, `sync_transition_num`, and `sync_phase` of the corresponding
`sync_bar_flip`. The `sync_task_transition` message also records the transition number and the task label. The bar edge
timestamps and phases retain their existing TSV fields. A visible bar change at image
onset is also a visual event, so shield the patch from the participant if needed.

Opted-in blocks record `"transition_mode": "task_events"` in `sync_protocol.json` and
hold a neutral guard around the packet boundaries. The 34-bit packets, payloads,
and symbol holds follow the same format. When decoding these blocks, anchor the
alignment to matching complete packets before matching the task train. In a regular
RSVP stream, equally spaced onsets and offsets alone can match at several clock
offsets. See the [offline decoder guide](analysis/csc2_ephys_20261221_003/offline_sync_override.md).

The experimenter preview shows **Sending codeword…** for each packet instead of mirroring
its fast individual bits; normal `sync ON` / `sync OFF` indication resumes afterward.
Visual-only configurations send identical screen packets. A disabled bar adds no packets or
sync delay; the eye-acquisition confirmation still applies when eye tracking is enabled.

Every subsequent scheduled flip inverts all five rectangles. Each interval is sampled uniformly from
`interval_mean_seconds ± interval_variance_seconds`; both settings use seconds, so the
defaults produce intervals from 800 ms to 1200 ms. There is no separate minimum-duration
setting; the configured lower bound must meet the framing constraint above. Sync events retain separate requested and observed display times on the experiment
clock. When hardware is available, `sync_bar.sync_pin` toggles HIGH/LOW once in the display flip
callback for each bar inversion, producing one electrical edge per inversion.
This applies to eye-tracker calibration as well as the other experiment tasks, independently
of `raspi` (which controls reward hardware). On Raspberry Pi, an enabled bar with a configured
pin requires successful GPIO initialization. On Pi 5, the task opens the RP1 header controller
by its label because its GPIO chip number can vary. GPIO setup and write errors stop the task.
Other computers retain visual-only
fallback when GPIO is unavailable, and an explicit `"sync_pin": null` opts out of GPIO on any host.

Due inversions share ordinary video or trial frame flips. During static scenes the bar can
swap independently, preserving both the visible scene and the prepared next scene on the
GPU. Task deadlines reserve the preceding refresh; nearby sync-only swaps defer to the task
flip. The GPIO edge is deferred with the bar and sent in that actual flip's callback;
reaching the original requested time never sends an edge on its own.
Input is sampled before optional sync swaps, and buffered touch timestamps and pending
input-reset callbacks are preserved. The experimenter preview mirrors the subject's phase
asynchronously; it does not drive the GPIO clock. Use `"sync_pin": null` inside `sync_bar`
for visual-only sync.

Tasks must validate the config when loaded and raise a helpful error if required keys are missing or types are invalid. Command-line arguments should override values in the config file when both are provided.

Example JSON config (`example_config.json`):

```json
{
  "config_name": "random_image_sequence",
  "images_dir": "./sample_images",
  "output_dir": "./logs",
  "n": 10,
  "duration": 0.5,
  "isi": 0.2,
  "bg": [128, 128, 128],
  "seed": 42,
  "fullscreen": false,
  "image_size": [512, 512]
}
```

Usage with config file:

```bash
python task/random_image_sequence.py --config example_config.json
```

Or override a config value from CLI:

```bash
python task/random_image_sequence.py --config example_config.json --n 20 --duration 0.4
```

### RSVP fixation task

Launch `python task/rsvp.py --config config_files/csc2/ephys_rsvp_fixation.json`, or use
**CSC2 → RSVP** in the Raspberry Pi launcher. RSVP requires
`fixed_positions=true`; `center_point` is the stimulus/fixation position in
participant-view pixels.

With `eye_tracking.enabled=false`, fixation is treated as continuously accepted.
Rapid presentation starts immediately after the normal block setup and optional
context symbol, without an acquisition dot or fixation dwell. The initial reward
and repeating reward schedule still apply. A touch still blanks the display and
inhibits rewards for its timeout; presentation resumes automatically afterward
once contact is released. In this mode no eye tracker or calibration is required,
and inactive fixation criteria, radius and broken-fixation timeout are ignored.
The settings message identifies disabled eye tracking; no measured fixation or
acquisition-dot events are emitted.

RSVP uses the same shape/color sampler, SVG renderer and TSV ordering as active
foraging. The December ephys config uses 250 ms of image and 250 ms of grey.
An uninterrupted 500-image stream takes 250 seconds including the last gap.
See the [timing review](analysis/csc2_ephys_20261218/README.md) for the differences
in gaze, timing and reward between the two contexts.

**Replaying active foraging stimuli.** With `add_re_present_stimuli=true` in the
active config (or launcher state), the experiment manager adds one zero-based
`[shape, color, lum]` entry per actual image onset to
`active_foraging_re_presentation_set` in `state.json` at block close. Repeats
retain their frequency. Shortened presentations count as shown, while skipped
options and items waiting in the preload buffer do not. No state file is written
in the display loop.

The manager copies the pending list into the RSVP block config. Each newly
prepared trial draws a random remaining entry without replacement with probability
`re_presentation_prob` (0.5 for ephys, default 0). Replay uses the recorded luminance index.
Fresh draws sample shape–color pairs uniformly with replacement. Luminance follows
`luminance_level_dist` when supplied and is uniform otherwise. `use_luminance_levels`
limits these draws to the listed zero-based palette indices. An absent, empty or depleted
pool triggers a warning in `message_log.tsv` and fresh sampling continues.
With 240 available entries in a 500-image block, replay can account for at most
48% of completed images. Unused entries carry forward.

The behavior fields `is_re_presentation` and `re_presentation_index` identify
the source and zero-based position in the saved pool. Interrupted replays return
to the end of the queue. Only completed replays are removed from experiment state
at block close. The block config records counts in `re_presentation_info`.
For newly recorded pools, the launcher checks that the ordered palette, grid
and shape table match before adding or replaying saved options. Older pools
recorded without palette information are checked by index bounds. Use matching
rendering settings across tasks.
The first color TSV row supplies the background grey and is excluded from the
stimulus palette. `seed` makes the sequence reproducible.

With eye tracking enabled, a dot at `center_point` cues acquisition. After continuous
gaze within `fixation_window_radius` for `fixation_criteria_s`, fixation registers, one pump
pulse is requested immediately, and the dot disappears. The task alternates a
stimulus for `duration` seconds and grey for `iti` seconds. The small fixation
cross remains underneath the dot/stimulus and is visible during grey intervals.
The acquisition dwell is checked once per fixation bout. Accepted fixation and
its reward schedule continue across stimulus, grey and trial boundaries; a new
dot is needed only after an interruption and its timeout.
Both visual durations must be positive; each occupies at least one refresh.
Visual durations use the shared refresh-locked scheduler; requested and actual
onset/offset times and missed-transition measurements are logged.

With `automatic_recalibration=true`, RSVP makes one offset correction when
fixation is accepted on the acquisition dot. It uses the shared 50 ms lookback
and 5% correction toward the target, retaining gains and polynomial terms.
Unaccepted fixation never triggers recalibration. The ongoing stimulus–grey
sequence adds no corrections; a fresh acquisition after an interruption permits
another correction. Updated mappings reach the gaze preview and eye log, and
are saved in the block's `calibration.json` on exit, as in active foraging.

Press **C** while the acquisition dot or stimulus is visible for a full manual offset correction,
using the same saving behavior. The shortcut also works with automatic recalibration disabled;
grey intervals and timeouts have no recalibration target.

During sustained fixation, subsequent rewards are scheduled every
`fixation_reward_interval + uniform(-fixation_reward_jitter, fixation_reward_jitter)`
seconds. Jitter defaults to zero; without an interval, only acquisition is
rewarded. Each reward uses `pump_pulse_time_seconds` and optional
`pump_delay_time`. Hardware writes and pulse offsets run off the presentation
thread. Pump delay plus pulse width must be shorter than the minimum reward
interval.

The experimenter screen uses the shared **Pump**, **Fix interval**, and
**Fix radius** buttons. The interval control is available when
`fixation_reward_interval` is configured; the radius control and fixation-window
circle appear when eye tracking is enabled. The circle follows the applied
radius at `center_point` throughout acquisition, stimulus and grey scenes.
Confirmed edits apply between presentations and pump pulses, or while waiting
for fixation. Changing the interval starts a full new jittered wait without an
extra reward. A radius edit starts a fresh dwell during acquisition; an already
accepted fixation continues if fresh gaze remains inside the new window.
Edits cannot make pump delay plus pulse width overlap the minimum reward interval.
Press **R** or click the experimenter **Reward** button for an immediate manual
juice pulse using the current pump duration. Manual rewards can be given without
fixation, including during a timeout, and are recorded in the message and pump
event logs. Requests during an existing pulse are ignored; automatic rewards
wait until that pulse finishes. Editing a setting consumes its own keystrokes.

Breaking fixation blanks the stimulus on the next achievable refresh and
cancels rewards. `broken_fixation_timeout` (default zero) must expire before the
dot reappears and a fresh full fixation can register. A touch, including a short
buffered tap, similarly blanks the screen and uses `timeout_duration_seconds`.
Further touches extend that timeout, and a held touch prevents reacquisition.
The cross remains visible during these blank intervals. Missing/stale gaze or
gaze outside the window breaks an acquired fixation; a brief loss cannot be
erased by looking back before the next presentation poll.

RSVP tolerates tracker-marked blinks for `fixation_blink_tolerance_s` (default
0.3 seconds; zero disables the allowance) after fixation has been acquired.
A fresh pupil nondetection can precede the tracker's blink flag by one camera
sample. While awaiting the next distinct sample, RSVP holds new stimuli and
rewards. A confirming blink starts at the first missing sample. An unconfirmed
loss breaks fixation at the first missing sample and is recorded as such if an
exposure ends while confirmation is still pending.
A stimulus already on screen finishes at its scheduled offset. Any tracker-marked
blink overlapping the image makes that attempt incomplete (`outcome=blink`,
`completed=0`). Its prepared texture returns to the end of the queue without
an extra flip, new render or timeout. A blink confined to grey leaves the preceding
image valid. The task checks delayed gaze reports within the existing grey interval,
reserving two refreshes for the next draw. If the next
stimulus is due while blinking, grey remains on screen until fresh gaze returns
inside the fixation window. Presentation then resumes with full stimulus and
ITI durations, without a new acquisition dwell or acquisition reward. Automatic
rewards and pending pump pulses are suppressed during the blink; an overdue
reward can resume once gaze is confirmed. Repeated blink samples do not restart
the allowance. A longer blink, stale samples, other tracking failures, or
gaze returning outside the window triggers the usual fixation-loss timeout.
Initial acquisition still requires a continuous valid dwell. Other tasks retain
their existing fixation and reward behavior.

`n` counts completed, uninterrupted presentations. Every actual stimulus onset
increments `trial_num`, including interrupted presentations. `behavior_log.tsv`
records total attempts via `trial_num`, cumulative `completed_trials`, outcome,
shape/color/luminance identity and position. Exact presentation times belong in
the event log.
The preview shows attempts and completed progress separately. At each redraw it
uses the newest available scene, dropping missed stimulus/grey updates so it
does not accumulate a backlog of past trials. All initial
stimuli and GPU textures are prepared before the block cue; replacements for
interrupted attempts are prepared during timeouts, keeping preparation out of
the rapid presentation sequence. Preloading memory therefore scales with `n`.

RSVP follows the active-foraging log split and naming conventions:

- `event_log.tsv`: `option_1_dot` (1001), `option_1_on` (1101), and
  `option_1_off` (1201) use the shared option-event templates. On/off events
  carry flip submission and realized timestamps, with requested stimulus
  duration on the onset. `inter_trial_interval` (5) starts at scheduled offset,
  including for a tolerated blink. A stimulus cut short by a break or touch shares its offset flip
  with `timeout_interval` (4), without a spurious ITI or extra blank flip.
  Fixation acceptance/loss, screen touches, pump edges, block context and
  synchronization events retain their shared names. Acquisition cues, accepted
  fixations and acquisition rewards have a blank `trial_num`: a new numbered
  trial starts only when a stimulus appears. A numbered trial owns its ITI.
- `message_log.tsv`: `session_start`, resolved screen geometry, one
  `rsvp_settings` JSON record, `timing_quantization_global` and `task_ready`
  describe the effective block setup before presentation. Settings include TSV
  sources, sampling/seed, render parameters, fixation rules, reward schedule,
  timeouts and timing constants. Each actual presentation gets `trial_loaded`
  (indices and TSV IDs) and `position_assigned` before its onset, followed by
  `main_display_timing`. Timeout diagnostics and final trial counts also live
  here. Shared `live_setting` records retain initial values, confirmations and
  applications with their timestamps. Messages are buffered during rapid presentation.
- `behavior_log.tsv`: one row per actual presentation, including interrupted
  attempts. `shape_0`, `color_0`, and `lum_0` have the same zero-based meanings as
  active foraging: shape index, base-color index and luminance-level index in
  TSV order. `shape_id_0` and `color_id_0` retain the actual TSV IDs; the color ID
  identifies the selected color/luminance row. `option_0_x/y` are participant
  pixels. `pump_pulse_time`, `fixation_window_radius` and
  `fixation_reward_interval` snapshot the settings used for that presentation;
  inactive settings are blank. `completed`, `completed_trials`, `outcome` and the shared
  `main_display_*` timing summaries describe the attempt. `exposure_duration_s`
  and `exposure_timing_error_s` report the realized image duration and its signed
  difference from the frame-quantized target, including aborted clears.
  `fixation_offset_status` distinguishes a gaze sample through the offset from an
  unresolved boundary, an overlapping blink, a fixation break, an unconfirmed
  pupil loss, or disabled tracking. The sample timestamp is the host's tracker
  estimate. If no loss or interruption was observed, completion and replay
  counts keep their existing meaning when offset coverage is unresolved.
  During a long bout, the task checkpoints buffered rows when enough grey time
  remains and checks for eye recorder failures while waiting for write time.
- Network streaming uses the same protocol as active foraging: block identity,
  subject, task/config names and clock metadata first, followed by exact
  `event_log` and `behavior_log` rows. Trial identity is transmitted in the
  behavior row at presentation end. Diagnostic messages stay local. Enqueuing
  does not wait for a receiver or for a disk flush.

### Block context symbols

Visual task configs accept optional `block_context_symbol` text (for example,
`"A"` or `"B"`). It appears as large centered text for one second after acquisition
setup/the synchronization start marker and before trials. The symbol respects
the participant display rotation and logs `block_context_on` and
`block_context_off`. An omitted, null or empty symbol adds no display interval.
This applies to RSVP, active foraging and the other visual task entry points.
The experimenter screen mirrors the symbol in its participant-scene area and
clears it at the end of the prelude, including in the calibration preview.
Preview updates remain asynchronous; the participant display and event log
retain the refresh-locked one-second timing.
