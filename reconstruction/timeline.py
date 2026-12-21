"""Recover participant scenes from recorded flips, never requested deadlines.

The timeline begins at the first visual event. It ends at the final timestamp
in the event/message logs (or the end of a final declared static interval).
Coordinates are the subject's centered, right/up pixel coordinates.
"""
from __future__ import annotations

import ast
import copy
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re


@dataclass(frozen=True)
class SceneEvent:
    task_time_ns: int
    scene: dict
    events: tuple[str, ...] = ()
    estimated: bool = False


@dataclass
class BlockTimeline:
    block_dir: Path
    task: str
    config: dict
    scene_size: tuple[int, int]
    scenes: list[SceneEvent]
    start_task_time_ns: int
    end_task_time_ns: int
    warnings: list[str]


def _read_tsv(path):
    if not path.is_file():
        return []
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def _timestamp(row):
    value = row.get('task_time_ns')
    if value not in (None, ''):
        return int(value)
    value = row.get('time_since_session_start')
    if value not in (None, ''):
        return int(Decimal(value) * 1_000_000_000)
    raise ValueError('Log row has neither task_time_ns nor time_since_session_start')


def _pair(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{name} must contain two coordinates')
    result = tuple(map(float, value))
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f'{name} must contain finite coordinates')
    return result


def load_block(path, *, config_path=None, scene_size=None):
    """Load a supported block and build atomic scenes at logged task times.

    ``config_path`` is an explicit fallback for old standalone session folders
    without config.json. ``scene_size`` overrides missing logged geometry only.
    Resource paths are left for the renderer to resolve against the block/repo.
    """
    block_dir = Path(path).expanduser().resolve()
    if not block_dir.is_dir():
        raise ValueError(f'Block directory does not exist: {block_dir}')
    events = _read_tsv(block_dir / 'event_log.tsv')
    messages = _read_tsv(block_dir / 'message_log.tsv')
    behaviors = _read_tsv(block_dir / 'behavior_log.tsv')
    if not events:
        raise ValueError(f'No events in {block_dir / "event_log.tsv"}')
    warnings = []
    config_file = Path(config_path) if config_path else block_dir / 'config.json'
    if not config_file.is_file():
        raise ValueError('The block has no config.json; supply --config with its original task configuration')
    config = json.loads(config_file.read_text())
    if not isinstance(config, dict):
        raise ValueError('Block configuration must be a JSON object')
    config = copy.deepcopy(config)
    if config_path:
        warnings.append('Configuration was supplied explicitly; its correspondence to the recorded block is not verified.')

    task = None
    settings = {}
    dimensions = None
    metadata, positions, skipped = {}, {}, {}
    for row in messages:
        message = row.get('message', '')
        found = re.search(r'\bsession_start task=(\w+)', message)
        if found:
            task = found.group(1)
        for supported in ('rsvp', 'active_foraging'):
            if message.startswith(supported + '_settings '):
                task = supported
                settings = json.loads(message.split(' ', 1)[1])
        found = re.search(r'resolved_main_scene_size .*?subject_size=([\d.]+)x([\d.]+)', message)
        if found:
            dimensions = tuple(round(float(v)) for v in found.groups())
        found = re.search(r'trial_loaded trial_num=(\d+) trial_option_meta=(\[.*?\])(?=\s+\w+=|$)', message)
        if found:
            metadata[int(found.group(1))] = ast.literal_eval(found.group(2))
        found = re.search(r'position_assigned trial_num=(\d+) option_num=(\d+) screen_px=(\([^\n]+?\)|\[[^\n]+?\])$', message)
        if found:
            literal = re.sub(r'np\.float\d+\(([-+\deE.]+)\)', r'\1', found.group(3))
            positions[(int(found.group(1)), int(found.group(2)))] = _pair(ast.literal_eval(literal), 'logged position')
        found = re.search(r'option_skipped trial_num=(\d+) option_index=(\d+)', message)
        if found:
            skipped.setdefault(int(found.group(1)), set()).add(int(found.group(2)))
    if task is None:
        launch = str(config.get('launch_path', config.get('task', config.get('task_name', ''))))
        for supported in ('active_foraging', 'rsvp'):
            if supported in launch or f'_{supported}_' in block_dir.name:
                task = supported
                break
    if task not in ('active_foraging', 'rsvp'):
        raise ValueError(f'Unsupported or unidentified task: {task!r}; expected active_foraging or rsvp')
    if scene_size is not None:
        dimensions = tuple(map(int, _pair(scene_size, 'scene_size')))
        warnings.append('Subject scene size was supplied explicitly rather than taken from the display log.')
    if dimensions is None:
        raise ValueError('Subject display dimensions are missing; supply --scene-size WIDTH HEIGHT')
    if min(dimensions) <= 0:
        raise ValueError('Subject display dimensions must be positive')
    # RSVP records resolved resource and display defaults. Prefer those to a
    # supplied legacy config, which may have since been edited.
    if task == 'rsvp':
        for key in ('shapes_tsv', 'colors_tsv', 'n_shapes', 'n_colors', 'n_lum_levels', 'image_size',
                    'stroke_width', 'stroke_color', 'stroke_linejoin', 'stroke_linecap'):
            if key in settings.get('stimuli', {}):
                config[key] = settings['stimuli'][key]
        for key in ('center_point', 'fixation_size', 'dot_size', 'init_dot_color', 'block_context_symbol'):
            if key in settings.get('presentation', {}):
                config[key] = settings['presentation'][key]
    if 'image_size' not in config:
        raise ValueError('Cannot reconstruct stimuli without recorded image_size')
    image_size = _pair(config['image_size'], 'image_size')
    rows_by_trial = {}
    for row in behaviors:
        if not row.get('trial_num'):
            continue
        trial = int(row['trial_num'])
        rows_by_trial[trial] = row
        indices = sorted(int(match.group(1)) for key in row
                         if (match := re.fullmatch(r'shape_(\d+)', key)))
        values = []
        for index in indices:
            if row.get(f'shape_{index}') in (None, ''):
                continue
            values.append(tuple(int(float(row.get(f'{name}_{index}') or 0)) for name in ('shape', 'color', 'lum')))
            x, y = row.get(f'option_{index}_x'), row.get(f'option_{index}_y')
            if x not in (None, '') and y not in (None, ''):
                positions[(trial, index + 1)] = _pair((x, y), 'behavior position')
        if values:
            metadata[trial] = values

    def options(trial):
        if trial not in metadata:
            raise ValueError(f'Missing stimulus identities for trial {trial}; need behavior rows or trial_loaded messages')
        result = []
        for index, triple in enumerate(metadata[trial], 1):
            position = positions.get((trial, index))
            if position is None and task == 'rsvp':
                position = _pair(config.get('center_point', (0, 0)), 'center_point')
            if position is None:
                raise ValueError(f'Missing recorded position for trial {trial}, option {index}')
            item = dict(shape_index=int(triple[0]), color_index=int(triple[1] or 0), lum_index=int(triple[2] or 0),
                        position=position, size=image_size)
            row = rows_by_trial.get(trial, {})
            for field in ('shape_id', 'color_id'):
                value = row.get(f'{field}_{index - 1}')
                if value not in (None, ''):
                    item[field] = int(value)
            result.append(item)
        return result

    presentation = settings.get('presentation', {})
    sequential = presentation.get('sequential', config.get('sequential', True))
    memory = presentation.get('is_memory', config.get('is_memory', True))
    gaze = settings.get('gate', {}).get('wait_for_saccade_on_dot', config.get('wait_for_saccade_on_dot', False))
    hold = settings.get('hold', {}).get('hold_before_choice', config.get('hold_before_choice', False))
    cross_size = config.get('fixation_size', 20) if task == 'rsvp' else config.get('fixation_size')
    if task == 'active_foraging':
        # Current blocks record zero. Older blocks used a 32 px default.
        cross_size = presentation.get('fixation_size', 32 if cross_size is None else cross_size)
    center = _pair(config.get('center_point', (0, 0)) or (0, 0), 'center_point') if task == 'rsvp' else (0, 0)
    dot_color = config.get('dot_color', (50, 50, 50) if task == 'rsvp' else (155, 155, 155))
    init_color = config.get('init_dot_color') or dot_color
    dot_radius = float(config.get('dot_size', 40 if task == 'rsvp' else 10)) / 2
    cue_size = settings.get('implementation', {}).get('initiation_cue_size_px')
    if cue_size is None:
        # Before fixed cue dimensions were introduced (and logged), the task
        # sized the cue from the original window's shorter pixel dimension.
        cue_size = min(dimensions) * .125
        if task == 'active_foraging' and any(row.get('event') == 'onset_cue_on' for row in events):
            warnings.append('No resolved initiation cue size was logged; using the historical task rule, 12.5% of the original display shorter dimension.')
    cue = dict(position=config.get('initiation_cue_center_position') or (0, 0),
               size=cue_size,
               style=config.get('initiation_cue_style', 'checker'), color=init_color, pressed=False)
    sync_config = config.get('sync_bar') or {}
    sync = dict(phase=0, height=sync_config.get('height', 20)) if sync_config.get('enabled', False) else None
    scene = dict(stimuli=[], dots=[], cross=None, initiation=None, context=None, sync=sync,
                 cross_on_top=task == 'active_foraging')
    if settings.get('stimuli', {}).get('background_rgb') is not None:
        scene['background'] = settings['stimuli']['background_rgb']

    def cross(color=None):
        if color is None:
            color = (0, 0, 0) if task == 'rsvp' else (255, 255, 255)
        return dict(position=center, size=cross_size, color=color) if cross_size and float(cross_size) > 0 else None

    def blank(with_cross=True):
        scene.update(stimuli=[], dots=[], cross=cross() if with_cross else None, initiation=None, context=None)

    def dot(item, color):
        return dict(position=item['position'], radius=dot_radius, color=color)

    # No independent drawing occurs at interaction timestamps except legacy
    # initiation feedback whose actual flips were historically omitted.
    exact_pressed = any(row.get('event') == 'onset_cue_pressed' for row in events)
    if task == 'active_foraging' and not exact_pressed and any(row.get('event') == 'cue_touch' for row in events):
        warnings.append('Legacy initiation pressed-feedback flips were not logged; cue_touch timestamps estimate that visual change. Release-reset flips may also be absent.')
    if any(row.get('event') == 'block_context_on' for row in events):
        warnings.append('Context-symbol font rasterization is reconstructed and may differ from the original operating-system font rendering.')
    if any('task_time_ns' not in row for row in events):
        warnings.append('Legacy seconds-based log timestamps were converted to integer task nanoseconds.')
    sorted_events = sorted(enumerate(events), key=lambda pair: (_timestamp(pair[1]), pair[0]))
    scenes = []
    trial_current = None
    trial_options = []
    dots_by_index = {}
    last_stimulus_index = None
    choice_active = False
    groups = {}
    for _, row in sorted_events:
        groups.setdefault(_timestamp(row), []).append(row)
    for stamp, group in groups.items():
        visual_names = []
        estimated = False
        for row in group:
            name = row.get('event', '')
            trial = int(row['trial_num']) if row.get('trial_num') else None
            option_match = re.fullmatch(r'option_(\d+)_(dot|on|off)', name)
            known = name in {'onset_cue_on', 'onset_cue_pressed', 'onset_cue_reset', 'options_dot', 'options_on',
                             'inter_stimulus_interval', 'choice_delay_start', 'choice_start',
                             'grey_inter_trial_interval', 'gray_inter_trial_interval', 'reward_interval',
                             'timeout_interval', 'block_context_on', 'block_context_off', 'sync_bar_flip', 'sync_end_begin'}
            legacy_press = task == 'active_foraging' and name == 'cue_touch' and not exact_pressed
            if not (known or option_match or legacy_press):
                if row.get('event_type') == 'frame_flip':
                    raise ValueError(f'Unsupported visual event {name!r}; refusing to invent its scene')
                continue
            if name == 'sync_bar_flip':
                if row.get('sync_phase') not in ('0', '1'):
                    raise ValueError('sync_bar_flip lacks a recorded sync_phase')
                scene['sync'] = dict(phase=int(row['sync_phase']), height=sync_config.get('height', 20))
                visual_names.append(name)
                continue
            if name == 'block_context_on':
                symbol = config.get('block_context_symbol')
                if not symbol:
                    raise ValueError('block_context_on is logged but block_context_symbol is missing')
                blank(False)
                scene['context'] = dict(symbol=symbol, height=min(dimensions) * .25, color=(255, 255, 255))
            elif name in ('block_context_off', 'sync_end_begin'):
                blank(False)
            else:
                if trial is not None and trial != trial_current:
                    trial_current = trial
                    trial_options = []
                    dots_by_index = {}
                    last_stimulus_index = None
                    choice_active = False
                if name in ('grey_inter_trial_interval', 'gray_inter_trial_interval', 'reward_interval', 'timeout_interval'):
                    blank()
                    dots_by_index = {}
                elif name in ('onset_cue_on', 'onset_cue_reset', 'onset_cue_pressed') or legacy_press:
                    blank()
                    scene['initiation'] = dict(cue, pressed=name == 'onset_cue_pressed' or legacy_press)
                    estimated = estimated or legacy_press
                elif task == 'rsvp':
                    blank()
                    if name == 'option_1_dot':
                        scene['dots'] = [dict(position=center, radius=dot_radius, color=init_color)]
                    elif name == 'option_1_on':
                        scene['stimuli'] = options(trial)[:1]
                    elif name != 'option_1_off':
                        raise ValueError(f'Unsupported RSVP scene event: {name}')
                else:
                    if not trial_options:
                        trial_options = options(trial)
                    # Skipping changes the cue object's color without a flip.
                    # It becomes visible at the next content redraw, including
                    # choice delay. The skipped dot remains a choice target.
                    for index, record in dots_by_index.items():
                        if index in skipped.get(trial, set()) and name != f'option_{index}_dot':
                            record['color'] = dot_color
                    scene['context'] = None
                    scene['cross'] = cross((0, 0, 0) if choice_active else (255, 255, 255))
                    scene['initiation'] = dict(cue, pressed=True) if hold and not choice_active else None
                    if name == 'options_dot':
                        dots_by_index = {i: dot(item, init_color) for i, item in enumerate(trial_options, 1)}
                        scene['stimuli'] = []
                    elif name == 'options_on':
                        scene['stimuli'] = trial_options.copy()
                    elif option_match:
                        index, kind = int(option_match.group(1)), option_match.group(2)
                        if not 1 <= index <= len(trial_options):
                            raise ValueError(f'Invalid option {index} for trial {trial}')
                        if kind == 'dot':
                            if sequential:
                                if memory:
                                    for existing in dots_by_index.values():
                                        existing['color'] = dot_color
                                else:
                                    dots_by_index = {i: record for i, record in dots_by_index.items()
                                                     if i in skipped.get(trial, set())}
                            dots_by_index[index] = dot(trial_options[index - 1], init_color)
                            scene['stimuli'] = []
                        elif kind == 'on':
                            if sequential and memory and last_stimulus_index is not None and last_stimulus_index != index:
                                # With zero ISI the prior option's memory dot
                                # first becomes visible on the next stimulus.
                                dots_by_index[last_stimulus_index] = dot(trial_options[last_stimulus_index - 1], dot_color)
                            scene['stimuli'] = [trial_options[index - 1]]
                            last_stimulus_index = index
                        else:
                            scene['stimuli'] = [item for item in scene['stimuli'] if item != trial_options[index - 1]]
                    elif name in ('inter_stimulus_interval', 'choice_delay_start'):
                        scene['stimuli'] = []
                        if name == 'choice_delay_start' and sequential and not memory:
                            dots_by_index = {i: record for i, record in dots_by_index.items()
                                             if i in skipped.get(trial, set())}
                        if memory:
                            if sequential and last_stimulus_index:
                                dots_by_index[last_stimulus_index] = dot(trial_options[last_stimulus_index - 1], dot_color)
                            elif not sequential:
                                dots_by_index = {i: dot(item, dot_color) for i, item in enumerate(trial_options, 1)}
                    elif name == 'choice_start':
                        choice_active = True
                        scene['cross'] = cross((0, 0, 0))
                        scene['initiation'] = None
                        if memory:
                            scene['stimuli'] = []
                            dots_by_index = {i: dot(item, dot_color) for i, item in enumerate(trial_options, 1)}
                        elif not (gaze and not sequential):
                            scene['stimuli'] = [item for i, item in enumerate(trial_options, 1)
                                                if i not in skipped.get(trial, set())]
                            if sequential:
                                dots_by_index = {i: record for i, record in dots_by_index.items()
                                                 if i in skipped.get(trial, set())}
                    scene['dots'] = list(dots_by_index.values())
            visual_names.append(name)
        if visual_names:
            scenes.append(SceneEvent(stamp, copy.deepcopy(scene), tuple(visual_names), estimated))
    if not scenes:
        raise ValueError('Block contains no supported visual events')
    times = [_timestamp(row) for row in events]
    for row in messages:
        try:
            times.append(_timestamp(row))
        except (ValueError, InvalidOperation):
            pass
    end = max(times)
    # Static final ITIs are lifecycle markers rather than a new flip.
    recorded_end = any(row.get('event') == 'block_end' for row in events) or any(
        row.get('message', '').startswith('session_end ') for row in messages)
    if not recorded_end:
        warnings.append('No block/session end timestamp was logged; the end is inferred from the last log record and any final declared ITI.')
        for row in events:
            if row.get('event') == 'inter_trial_interval' and row.get('requested_duration'):
                end = max(end, _timestamp(row) + int(Decimal(row['requested_duration']) * 1_000_000_000))
    return BlockTimeline(block_dir, task, config, dimensions, scenes, scenes[0].task_time_ns,
                         max(end, scenes[-1].task_time_ns + 1), list(dict.fromkeys(warnings)))
