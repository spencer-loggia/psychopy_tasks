"""Headless reconstruction of participant-view scenes from logged identities.

No experimenter overlays are drawn. Coordinates are oriented subject pixels,
centered at (0, 0), with positive Y pointing up.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import Mapping

from PIL import Image, ImageDraw, ImageFont

from bin.initiation import build_initiation_cue_image
from bin.stimulus_files import load_color_palette
from bin.svg_rendering import rasterize_svg, rasterize_svg_with_color


class SceneRenderer:
    def __init__(self, config: Mapping, *, scene_size, block_dir, resource_root=None):
        self.config = dict(config)
        self.size = tuple(int(v) for v in scene_size)
        if len(self.size) != 2 or min(self.size) <= 0:
            raise ValueError('scene_size must contain two positive dimensions')
        self.block_dir = Path(block_dir).resolve()
        self.resource_root = Path(resource_root).resolve() if resource_root else None
        self.repository_root = Path(__file__).resolve().parents[1]
        self.resource_paths: set[Path] = set()
        self.warnings: list[str] = []
        self.shapes: dict[int, Path] = {}
        self.colors: dict[int, tuple] = {}
        self.background = config.get('background_rgb')
        if config.get('colors_tsv'):
            palette = load_color_palette(self.resolve_resource(config['colors_tsv']))
            if not palette:
                raise ValueError('The color palette is empty')
            self.background = next(iter(palette.values()))
            self.colors = dict(list(palette.items())[1:])
        if self.background is None:
            raise ValueError('Reconstruction needs colors_tsv or a logged background_rgb')
        self.background = tuple(self.background)
        self.n_colors = int(config.get('n_colors', len(self.colors)))
        if config.get('shapes_tsv'):
            path = self.resolve_resource(config['shapes_tsv'])
            with path.open(encoding='utf-8', newline='') as stream:
                reader = csv.DictReader(stream, delimiter='\t')
                if not reader.fieldnames or len(reader.fieldnames) < 2:
                    raise ValueError('Shape TSV must have ID and PATH columns')
                for row in reader:
                    sid = int(row.get('ID', row.get('id', row[reader.fieldnames[0]])))
                    source = row.get('PATH', row.get('path', row[reader.fieldnames[1]]))
                    if sid in self.shapes:
                        raise ValueError(f'Duplicate shape ID: {sid}')
                    self.shapes[sid] = self.resolve_resource(source, anchor=path.parent)
        self._shape_ids = list(self.shapes)
        self._color_ids = list(self.colors)
        self._font_source = self._find_font()

    def resolve_resource(self, value, *, anchor=None):
        """Resolve original or relocated resources without depending on cwd."""
        source = Path(value).expanduser()
        roots = [self.block_dir, self.block_dir.parent]
        if self.resource_root is not None:
            roots.insert(0, self.resource_root)
        if anchor is not None:
            roots.insert(0, Path(anchor))
        roots.append(self.repository_root)
        candidates = [source] if source.is_absolute() else []
        candidates.extend(root / source for root in roots if not source.is_absolute())
        # Logs often retain absolute Raspberry Pi paths after copying a block.
        for marker in ('task', 'config_files', 'sample_images'):
            if marker in source.parts:
                relative = Path(*source.parts[source.parts.index(marker):])
                candidates.extend(root / relative for root in roots)
        candidates.extend(root / source.name for root in roots)
        for candidate in candidates:
            if candidate.is_file():
                resolved = candidate.resolve()
                self.resource_paths.add(resolved)
                return resolved
        raise FileNotFoundError(
            f'Cannot find reconstruction resource {value!r}; provide --resource-root '
            'pointing to the original task repository or copied resources.'
        )

    def _identity(self, item):
        sid = item.get('shape_id')
        if sid is None:
            try:
                index = int(item['shape_index'])
                if index < 0:
                    raise IndexError
                sid = self._shape_ids[index]
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise ValueError(f'Cannot resolve logged shape identity: {item}') from exc
        cid = item.get('color_id')
        if self.n_colors > 0 and cid is None:
            try:
                color, lum = int(item['color_index']), int(item['lum_index'])
                if not 0 <= color < self.n_colors or lum < 0:
                    raise IndexError
                cid = self._color_ids[lum * self.n_colors + color]
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise ValueError(f'Cannot resolve logged color identity: {item}') from exc
        return int(sid), None if cid is None else int(cid)

    @lru_cache(maxsize=256)
    def _stimulus(self, sid, cid, size, orientation):
        if sid not in self.shapes:
            raise ValueError(f'Logged shape ID {sid} is missing from shapes_tsv')
        if cid is None:
            image = rasterize_svg(self.shapes[sid], size, self.background)
        else:
            if cid not in self.colors:
                raise ValueError(f'Logged color ID {cid} is missing from colors_tsv')
            image = rasterize_svg_with_color(
                self.shapes[sid], size, self.colors[cid], self.background,
                stroke_rgb_255=self.config.get('stroke_color'),
                stroke_width_px=self.config.get('stroke_width'),
                stroke_linejoin=self.config.get('stroke_linejoin'),
                stroke_linecap=self.config.get('stroke_linecap'),
            )
        if orientation:
            image = image.rotate(-orientation, resample=Image.Resampling.BICUBIC, expand=True)
        return image

    def _paste(self, canvas, image, position):
        x, y = map(float, position)
        left = round(self.size[0] / 2 + x - image.width / 2)
        top = round(self.size[1] / 2 - y - image.height / 2)
        canvas.paste(image, (left, top), image if image.mode == 'RGBA' else None)

    @staticmethod
    def _find_font():
        candidates = (
            '/System/Library/Fonts/Supplemental/Arial.ttf',
            '/usr/share/fonts/truetype/msttcorefonts/Arial.ttf',
            '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',
            '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
            'C:/Windows/Fonts/arial.ttf',
        )
        return next((Path(path) for path in candidates if Path(path).is_file()), None)

    @lru_cache(maxsize=32)
    def _text_image(self, text, height, color):
        scale = 4
        if self._font_source is None:
            font = ImageFont.load_default(size=max(1, round(height * scale)))
        else:
            self.resource_paths.add(self._font_source)
            font = ImageFont.truetype(str(self._font_source), max(1, round(height * scale)))
        warning = ('Text uses local font rasterization; the original PsychoPy/OpenGL '
                   'font metrics and antialiasing were not recorded and may differ slightly.')
        if warning not in self.warnings:
            self.warnings.append(warning)
        left, top, right, bottom = font.getbbox(text)
        image = Image.new('RGBA', (max(1, right - left), max(1, bottom - top)))
        ImageDraw.Draw(image).text((-left, -top), text, font=font, fill=tuple(color))
        return image.resize((max(1, round(image.width / scale)), max(1, round(image.height / scale))),
                            Image.Resampling.LANCZOS)

    def _cross(self, canvas, cross):
        if cross and cross.get('size', 0) > 0:
            image = self._text_image('+', float(cross['size']), tuple(cross.get('color', (0, 0, 0))))
            self._paste(canvas, image, cross.get('position', (0, 0)))

    @lru_cache(maxsize=32)
    def _dot(self, radius, color):
        scale = 4
        diameter = max(1, round(radius * 2))
        image = Image.new('RGBA', (diameter * scale, diameter * scale))
        ImageDraw.Draw(image).ellipse((0, 0, image.width - 1, image.height - 1), fill=color)
        return image.resize((diameter, diameter), Image.Resampling.LANCZOS)

    @lru_cache(maxsize=16)
    def _initiation(self, size, style, color, pressed):
        return build_initiation_cue_image(size, bg_rgb_255=self.background,
                                          style=style, cue_color=color, pressed=pressed)

    def render(self, scene: Mapping) -> Image.Image:
        """Render one scene at native subject-view resolution as an RGB image."""
        canvas = Image.new('RGB', self.size, tuple(scene.get('background', self.background)))
        cross = scene.get('cross')
        if not scene.get('cross_on_top', False):
            self._cross(canvas, cross)
        for dot in scene.get('dots', ()):
            self._paste(canvas, self._dot(float(dot['radius']), tuple(dot['color'])), dot['position'])
        for item in scene.get('stimuli', ()):
            sid, cid = self._identity(item)
            size = tuple(round(float(v)) for v in item.get('size', self.config.get('image_size', ())))
            if len(size) != 2 or min(size) <= 0:
                raise ValueError('A logged/configured stimulus image_size is required')
            image = self._stimulus(sid, cid, size, float(item.get('ori', 0)))
            self._paste(canvas, image, item['position'])
        cue = scene.get('initiation')
        if cue:
            size = cue.get('size', max(4, int(min(self.size) * 0.125)))
            if isinstance(size, (list, tuple)):
                size = size[0]
            image = self._initiation(round(size), cue.get('style', 'checker'),
                                     tuple(cue.get('color', (128, 128, 128))), bool(cue.get('pressed')))
            self._paste(canvas, image, cue.get('position', (0, 0)))
        if scene.get('cross_on_top', False):
            self._cross(canvas, cross)
        context = scene.get('context')
        if context:
            image = self._text_image(context['symbol'], context.get('height', min(self.size) / 4),
                                     tuple(context.get('color', (255, 255, 255))))
            self._paste(canvas, image, context.get('position', (0, 0)))
        sync = scene.get('sync')
        if sync:
            cell_width = self.size[0] // 5
            height = int(sync.get('height', 20))
            draw = ImageDraw.Draw(canvas)
            for index in range(5):
                level = 255 * ((index + int(sync['phase'])) % 2)
                draw.rectangle((index * cell_width, 0, (index + 1) * cell_width - 1, height - 1),
                               fill=(level,) * 3)
        return canvas
