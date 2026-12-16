"""Export-side uniform coefficients for Blender's Hosek–Wilkie Sky Texture."""

from math import atan2, comb
from pathlib import Path

import numpy as np

from ... import ConversionError


def working_matrix():
    from ..cycles_luminance import cycles_xyz_to_rgb

    try:
        values = cycles_xyz_to_rgb()
    except (ValueError, ImportError) as exc:
        raise ConversionError(f'Cannot derive Blender sky working colors: {exc}') from exc
    return values


def parameters(sun_direction, turbidity, albedo):
    """Cook Blender's BSD-licensed XYZ tables at export, in solar-elevation space."""
    if not 1. <= turbidity <= 10. or not 0. <= albedo <= 1.:
        raise ConversionError('Hosek–Wilkie Sky Texture parameters fall outside the fitted table.')
    x, y, z = np.asarray(sun_direction, dtype=np.float32)
    if not np.isfinite([x, y, z]).all() or not -1. <= z <= 1.:
        raise ConversionError('The Hosek–Wilkie Sky Texture has an invalid sun direction.')
    half_pi = np.float32(np.pi / 2.)
    theta = np.clip(np.arccos(z), np.float32(0.), half_pi)
    phi = np.float32(atan2(x, y))
    elevation = float(np.float32(half_pi - theta))
    e = (elevation / (np.pi / 2.)) ** (1. / 3.)
    basis = np.array([comb(5, i) * e**i * (1. - e)**(5 - i) for i in range(6)])
    table = np.load(Path(__file__).with_name('hosek_xyz.npy'), allow_pickle=False)
    floor = int(turbidity)
    fraction = turbidity - floor
    lo, hi = table[:, :, floor - 1], table[:, :, min(floor, 9)]
    slice_ = (1. - fraction) * lo + fraction * hi
    curved = np.einsum('caiq,i->caq', slice_, basis)
    coefficients = curved[:, 0] * (1. - albedo) + curved[:, 1] * albedo
    return float(theta), float(phi), coefficients.astype(np.float32)


def encode(values):
    # Nine distribution coefficients and one radiance per XYZ channel.
    return ' '.join(format(float(value), '.9g') for value in np.asarray(values).ravel())
