"""Offline scene rendering keeps task assets, identities and subject geometry."""
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from bin.initiation import build_initiation_cue_image
from bin.svg_rendering import rasterize_svg, rasterize_svg_with_color
from reconstruction.rendering import SceneRenderer


class ReconstructionRenderingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        assets = self.root / 'task/resources/example'
        assets.mkdir(parents=True)
        self.svg = assets / 'square.svg'
        self.svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">'
                            '<rect width="20" height="20" fill="#0000ff"/></svg>')
        (assets / 'shapes.tsv').write_text('ID\tPATH\n17\t/home/pi/project/task/resources/example/square.svg\n')
        (assets / 'colors.tsv').write_text('ID\tR\tG\tB\n0\t128\t128\t128\n15\t255\t0\t0\n32\t0\t255\t0\n')
        self.config = dict(shapes_tsv='/home/pi/project/task/resources/example/shapes.tsv',
                           colors_tsv='/home/pi/project/task/resources/example/colors.tsv',
                           image_size=[20, 20], n_colors=1, n_lum_levels=2, stroke_width=0)

    def renderer(self, config=None, size=(100, 80)):
        return SceneRenderer(config or self.config, scene_size=size, block_dir=self.root / 'block',
                             resource_root=self.root)

    def test_relocated_assets_and_palette_order_reproduce_logged_identity(self):
        renderer = self.renderer()
        image = renderer.render({'stimuli': [dict(shape_index=0, color_index=0, lum_index=1,
                                                   position=(20, 10), size=(20, 20))]})
        self.assertEqual(image.mode, 'RGB')
        self.assertEqual(image.size, (100, 80))
        self.assertEqual(image.getpixel((70, 30)), (0, 255, 0))
        self.assertEqual(image.getpixel((30, 50)), (128, 128, 128))
        self.assertIn(self.svg.resolve(), renderer.resource_paths)

    def test_explicit_ids_and_native_svg_do_not_resample_stimuli(self):
        renderer = self.renderer()
        scene = {'stimuli': [dict(shape_id=17, color_id=15, position=(0, 0), size=(20, 20))]}
        image = renderer.render(scene)
        reference = rasterize_svg_with_color(self.svg, (20, 20), (255, 0, 0), (128, 128, 128),
                                             stroke_width_px=0)
        self.assertEqual(image.crop((40, 30, 60, 50)).tobytes(), reference.convert('RGB').tobytes())
        native = self.renderer({**self.config, 'n_colors': 0})
        result = native.render({'stimuli': [dict(shape_index=0, position=(0, 0), size=(20, 20))]})
        self.assertEqual(result.crop((40, 30, 60, 50)).tobytes(),
                         rasterize_svg(self.svg, (20, 20), (128, 128, 128)).convert('RGB').tobytes())

    def test_dots_and_sync_bar_use_subject_coordinates_and_top_edge(self):
        renderer = self.renderer(size=(101, 80))
        image = renderer.render({'dots': [dict(position=(-20, -10), radius=5, color=(255, 255, 255))],
                                 'sync': dict(phase=1, height=4)})
        self.assertEqual(image.getpixel((30, 50)), (255, 255, 255))
        self.assertEqual([image.getpixel((10 + i * 20, 1))[0] for i in range(5)], [255, 0, 255, 0, 255])
        self.assertEqual(image.getpixel((100, 1)), (128, 128, 128))
        self.assertEqual(image.getpixel((0, 79)), (128, 128, 128))

    def test_initiation_uses_shared_pressed_cue_pixels(self):
        renderer = self.renderer()
        image = renderer.render({'initiation': dict(position=(0, 0), size=20, color=(200, 100, 50),
                                                    style='blob', pressed=True)})
        expected = Image.new('RGB', (100, 80), (128, 128, 128))
        cue = build_initiation_cue_image(20, bg_rgb_255=(128, 128, 128), cue_color=(200, 100, 50),
                                         style='blob', pressed=True)
        expected.paste(cue, (40, 30), cue)
        self.assertEqual(image.tobytes(), expected.tobytes())

    def test_missing_identity_or_assets_fail_instead_of_substituting(self):
        renderer = self.renderer()
        with self.assertRaisesRegex(ValueError, 'shape identity'):
            renderer.render({'stimuli': [dict(shape_index=-1, position=(0, 0))]})
        with self.assertRaisesRegex(ValueError, 'color identity'):
            renderer.render({'stimuli': [dict(shape_index=0, color_index=1, lum_index=0, position=(0, 0))]})
        with self.assertRaises(FileNotFoundError):
            self.renderer({**self.config, 'shapes_tsv': 'missing.tsv'})

    def test_text_reports_local_font_limitations(self):
        renderer = self.renderer()
        image = renderer.render({'context': dict(symbol='B', height=20)})
        self.assertNotEqual(image.tobytes(), Image.new('RGB', image.size, (128, 128, 128)).tobytes())
        self.assertTrue(any('font' in warning for warning in renderer.warnings))


if __name__ == '__main__':
    unittest.main()
