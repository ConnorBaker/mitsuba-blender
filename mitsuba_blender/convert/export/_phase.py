"""Constant Cycles volume phase inputs, including fitted droplet scattering."""

import math

from .. import ConversionError


def _clamp_g(g):
    return min(.999, max(-.999, g))


def _hg(g):
    g = _clamp_g(g)
    return {'type': 'hg', 'g': g} if abs(g) >= 1.e-3 else {'type': 'isotropic'}


def _draine(g, alpha):
    g = _clamp_g(g)
    if alpha < 0.:
        raise ConversionError('Draine Alpha must be nonnegative.')
    # Cycles volume_util.h uses these limits for the standalone closure
    # and for the second lobe of the Mie approximation.
    if abs(g) < 1.e-3 and alpha > .999:
        return {'type': 'rayleigh'}
    if alpha < 1.e-3:
        return _hg(g)
    return {'type': 'draine', 'g': g, 'alpha': alpha}


def droplet(diameter):
    """Jendersie and d'Eon (2023), supplemental equations 7–22.

    https://research.nvidia.com/labs/rtr/approximate-mie/
    Blender's diameter is in micrometers. This is a fitted model for water
    droplets, with no spectral or polarization-dependent droplet physics.
    """
    d = max(0., diameter)
    # The Cycles threshold is 0.1f, the same value as a Blender float socket.
    if d <= 0.10000000149011612:
        hg = 13.8 * d**2
        g = 1.1456 * d * math.sin(9.29044 * d)
        alpha = 250.
        weight = .252977 - 312.983 * d**4.3
    elif d < 1.5:
        x = math.log(d)
        hg = .862 - .143 * x**2
        t = (x - .238604) * (x + 1.00667) / (.507522 - .15677 * x)
        g = .379685 * math.cos(1.19692 * math.cos(t) + 1.37932 * x + .0625835) + .344213
        alpha = 250.
        weight = .146209 * math.cos(3.38707 * x + 2.11193) + .316072 + .0778917 * x
    elif d < 5.:
        x = math.log(d)
        hg = .0604931 * math.log(x) + .940256
        g = .500411 - .081287 / (-2. * x + math.tan(x) + 1.27551)
        alpha = 7.30354 * x + 6.31675
        weight = .026914 * (x - math.cos(5.68947 * (math.log(x) - .0292149))) + .3764
    else:
        hg = math.exp(-.0990567 / (d - 1.67154))
        g = math.exp(-2.20679 / (d + 3.91029) - .428934)
        alpha = math.exp(3.62489 - 8.29288 / (d + 5.52825))
        weight = math.exp(-.599085 / (d - .641583) - .665888)
    return {'type': 'blendphase', 'weight': weight, 'phase1': _hg(hg),
            'phase2': _draine(g, alpha)}


def translate(phase, read):
    if phase == 'RAYLEIGH':
        return {'type': 'rayleigh'}
    if phase == 'HENYEY_GREENSTEIN':
        return _hg(read('Anisotropy'))
    if phase == 'DRAINE':
        return _draine(read('Anisotropy'), read('Alpha'))
    if phase == 'MIE':
        return droplet(read('Diameter'))
    if phase == 'FOURNIER_FORAND':
        n = max(1.001, read('IOR'))
        b = min(.499, abs(read('Backscatter')))
        if n > 2. or b == 0.:
            raise ConversionError('Fournier-Forand needs IOR at most 2 and nonzero Backscatter.')
        return {'type': 'fournier_forand', 'ior': n, 'backscatter': b}
    raise ConversionError(f'Unsupported volume phase function {phase!r}.')
