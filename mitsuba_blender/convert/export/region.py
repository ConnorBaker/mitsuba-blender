"""Blender render regions in full-film, top-down pixel coordinates."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RenderRegion:
    width: int
    height: int
    x: int
    y: int
    crop_width: int
    crop_height: int

    @classmethod
    def from_render(cls, render):
        # BKE_render_resolution uses integer arithmetic. Multiplying by a
        # rounded percentage first can turn a multiple of 100 into n - 1.
        width = render.resolution_x * render.resolution_percentage // 100
        height = render.resolution_y * render.resolution_percentage // 100
        if width <= 0 or height <= 0:
            raise ValueError(f'Empty render size {width} x {height} after scaling.')
        if not render.use_border:
            return cls(width, height, 0, 0, width, height)

        # Blender's pipeline multiplies two floats before truncating each
        # end independently. With Python doubles, e.g. 0.7f * 100 floors
        # to 69. In Blender the product rounds to 70 first.
        left = int(np.float32(render.border_min_x * width))
        right = int(np.float32(render.border_max_x * width))
        bottom = int(np.float32(render.border_min_y * height))
        top = int(np.float32(render.border_max_y * height))
        if not (0 <= left < right <= width and 0 <= bottom < top <= height):
            raise ValueError(
                f'Empty or invalid render border x=[{left}, {right}), '
                f'y=[{bottom}, {top}) on {width} x {height} film.')
        return cls(width, height, left, height - top, right - left, top - bottom)

    def film_settings(self, pad=False):
        settings = {'width': self.width, 'height': self.height}
        if self.crop_width != self.width or self.crop_height != self.height:
            settings.update(crop_offset_x=self.x, crop_offset_y=self.y,
                            crop_width=self.crop_width, crop_height=self.crop_height)
            if pad:
                settings['pad_crop'] = True
        return settings


def border_value(pixel, size):
    """Encode a pixel boundary so Blender's float32 multiply truncates back to it."""
    fraction = np.float32(pixel / size)
    if int(np.float32(float(fraction) * size)) < pixel:
        fraction = np.nextafter(fraction, np.float32(1.0))
    return float(fraction)
