"""Image stimuli with complete, repeatable OpenGL resource cleanup."""

from __future__ import annotations

import ctypes
from functools import lru_cache


class _ImageResourceCleanup:
    def clearTextures(self):
        """Release image resources in their owning context, once per handle.

        PsychoPy 2025.1.1's ImageStim destructor does not delete _listID,
        and TextureMixin.clearTextures checks _pixBuffID while ImageStim
        allocates _pixbuffID. Per-trial and preview images therefore leak
        GPU resources even after Python collects the stimuli. Override the
        cleanup called by that destructor, including explicit video cleanup.
        """
        kinds = {
            "_listID": "list", "_pixbuffID": "buffer", "_pixBuffID": "buffer",
            "_texID": "texture", "_maskID": "texture",
        }
        resources = {name: self.__dict__[name] for name in kinds if name in self.__dict__}
        if not resources:
            return
        if getattr(self.win, "_closed", False):
            # Closing the context releases its resources. Never delete those
            # numeric IDs in some other window during late garbage collection.
            for name in resources:
                self.__dict__.pop(name, None)
            return

        from pyglet import gl

        self.win._setCurrent()
        deleted = set()
        for name, handle in resources.items():
            value = int(getattr(handle, "value", handle))
            kind = kinds[name]
            if value and (kind, value) not in deleted:
                if kind == "list":
                    gl.glDeleteLists(value, 1)
                else:
                    delete = gl.glDeleteBuffers if kind == "buffer" else gl.glDeleteTextures
                    delete(1, ctypes.byref(gl.GLuint(value)))
                deleted.add((kind, value))
            # A later explicit cleanup or __del__ must not delete a recycled ID.
            self.__dict__.pop(name, None)


@lru_cache(maxsize=8)
def _image_stim_class(base_class):
    # Importing the display/config helpers must remain possible without
    # PsychoPy or an OpenGL context (including in spawned non-display workers).
    # TextureMixin selects ImageStim's unsigned-byte alpha upload by class
    # name, so preserve it as well as the inherited rendering implementation.
    class ImageStim(_ImageResourceCleanup, base_class):
        pass

    return ImageStim


def make_image_stim(win, *, visual_module=None, **kwargs):
    """Construct a normal ImageStim whose destructor releases every GL handle."""
    if visual_module is None:
        from psychopy import visual as visual_module
    kwargs.setdefault("autoLog", False)
    return _image_stim_class(visual_module.ImageStim)(win, **kwargs)
