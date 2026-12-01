"""Long-run image resource accounting without a graphics device."""

import ctypes
import gc
import sys
import types
import unittest
import weakref
from unittest.mock import patch

from PIL import Image

from bin.image_stim import make_image_stim
from bin.screen import _build_preview_image_stim
from bin.video_playback import make_rgb_video_stim
from tests.test_active_foraging_fixation import load_presenter
from tests.test_active_foraging_timing import FakeClock


class ImageResourceTests(unittest.TestCase):
    def setUp(self):
        self.current = None
        self.resources = {}
        self.deleted = []

        def delete(kind, value):
            key = (self.current, kind, value)
            self.assertIn(key, self.resources, "wrong context or repeated resource deletion")
            del self.resources[key]
            self.deleted.append(key)

        def delete_pointer(kind, count, pointer):
            self.assertEqual(count, 1)
            delete(kind, ctypes.cast(pointer, ctypes.POINTER(ctypes.c_uint))[0])

        self.gl = types.SimpleNamespace(
            GLuint=ctypes.c_uint,
            glDeleteLists=lambda value, count: delete("list", value),
            glDeleteBuffers=lambda count, pointer: delete_pointer("buffer", count, pointer),
            glDeleteTextures=lambda count, pointer: delete_pointer("texture", count, pointer),
        )
        self.patcher = patch.dict(sys.modules, {"pyglet": types.SimpleNamespace(gl=self.gl)})
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

        owner = self

        class ImageStim:
            """Allocate the handles used by the pinned PsychoPy ImageStim.

            Its destructor calls clearTextures, which omits display lists and
            the lower-case _pixbuffID. The managed subclass must fix that path.
            """
            def __init__(self, win, **kwargs):
                self.win = win
                self.__dict__.update(kwargs)
                win._setCurrent()
                self._texID = ctypes.c_uint(owner.allocate(win, "texture"))
                self._maskID = ctypes.c_uint(owner.allocate(win, "texture"))
                self._pixbuffID = ctypes.c_uint(owner.allocate(win, "buffer"))
                if win.USE_LEGACY_GL:
                    self._listID = owner.allocate(win, "list")

            def clearTextures(self):
                for name in ("_texID", "_maskID"):
                    handle = self.__dict__.pop(name, None)
                    if handle is not None:
                        owner.gl.glDeleteTextures(1, ctypes.byref(handle))

            def __del__(self):
                self.clearTextures()

        self.visual = types.SimpleNamespace(ImageStim=ImageStim)

    def window(self, *, legacy=True):
        class Window:
            pass
        win = Window()
        win.USE_LEGACY_GL = legacy
        win._setCurrent = lambda: setattr(self, "current", win)
        return win

    def allocate(self, win, kind):
        # Recycle freed IDs, like a driver. Duplicate deletion is dangerous
        # because the same number may now belong to a different stimulus.
        value = 1
        while (win, kind, value) in self.resources:
            value += 1
        self.resources[win, kind, value] = True
        return value

    def test_legacy_destructor_reproduces_per_image_leak(self):
        win = self.window()
        for _ in range(100):
            stim = self.visual.ImageStim(win)
            del stim
        self.assertEqual(len(self.resources), 200)
        self.assertEqual({kind for _, kind, _ in self.resources}, {"list", "buffer"})

    def test_ten_thousand_images_leave_no_live_resources(self):
        for legacy in (True, False):
            with self.subTest(legacy=legacy):
                win = self.window(legacy=legacy)
                for _ in range(10_000):
                    stim = make_image_stim(win, visual_module=self.visual)
                    reference = weakref.ref(stim)
                    del stim
                    self.assertIsNone(reference())
                    self.assertFalse(self.resources)

    def test_explicit_cleanup_and_gc_preserve_recycled_handles_and_contexts(self):
        first, second = self.window(), self.window()
        old = make_image_stim(first, visual_module=self.visual)
        old.clearTextures()
        replacement = make_image_stim(first, visual_module=self.visual)
        other = make_image_stim(second, visual_module=self.visual)
        live_resources = dict(self.resources)
        old.clearTextures()
        del old
        self.assertEqual(self.resources, live_resources)
        del replacement  # second's context is current; cleanup must select first.
        self.assertEqual({win for win, _, _ in self.resources}, {second})
        del other
        self.assertFalse(self.resources)

    def test_buffer_aliases_and_partial_construction_are_safe(self):
        win = self.window()
        stim = make_image_stim(win, visual_module=self.visual)
        stim._pixBuffID = stim._pixbuffID
        stim.clearTextures()
        self.assertFalse(self.resources)
        stim.clearTextures()
        partial = object.__new__(type(stim))
        partial.clearTextures()

    def test_cleanup_after_window_close_does_not_touch_another_context(self):
        closed, live = self.window(), self.window()
        old = make_image_stim(closed, visual_module=self.visual)
        closed._closed = True
        self.resources.clear()  # The driver destroys the closed context.
        other = make_image_stim(live, visual_module=self.visual)
        resources = dict(self.resources)
        del old
        self.assertEqual(self.resources, resources)
        self.assertIs(self.current, live)
        del other
        self.assertFalse(self.resources)

    def test_task_preview_and_video_factories_use_managed_images(self):
        utils, psychopy = load_presenter(FakeClock())
        utils.visual.ImageStim = self.visual.ImageStim
        win = self.window()
        opaque = Image.new("RGBA", (8, 4), (100, 80, 60, 255))
        transparent = Image.new("RGBA", (8, 4), (100, 80, 60, 128))
        with patch.dict(sys.modules, {"psychopy": psychopy}):
            for _ in range(100):
                images = [
                    utils.make_image_stim_from_array(win, opaque),
                    utils.make_image_stim_from_array(win, transparent),
                    utils.make_image_stim_from_array(win, "sin"),
                    _build_preview_image_stim(
                        win, {"image": transparent}, pos=(10, 20), size=(8, 4), ori=90,
                    ),
                    make_rgb_video_stim(win, (8, 4), visual_module=self.visual),
                ]
                self.assertTrue(all(image.autoLog is False for image in images))
                self.assertEqual(images[0].image.mode, "RGB")
                self.assertAlmostEqual(float(images[1].mask[0, 0]), 128 / 255 * 2 - 1, places=6)
                self.assertTrue(all(type(image).__name__ == "ImageStim" for image in images))
                self.assertEqual(images[3].pos, (10, 20))
                self.assertEqual(images[3].ori, 90)
                self.assertTrue(images[4].flipVert)
                del images
                self.assertFalse(self.resources)

    def test_cyclic_stimuli_release_resources_when_collected(self):
        win = self.window()
        stim = make_image_stim(win, visual_module=self.visual)
        stim.layout = types.SimpleNamespace(stim=stim)
        reference = weakref.ref(stim)
        del stim
        gc.collect()
        self.assertIsNone(reference())
        self.assertFalse(self.resources)
