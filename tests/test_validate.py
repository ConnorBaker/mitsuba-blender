"""`validate.py` -- the physical-plausibility pass over a finished scene dict.

Pure Python: no Blender, no Mitsuba, no render. The fixtures below are the SHAPES the
exporter really produces, copied from a dump of Blender's 4.1 splash scene, because a
validator tested against invented dicts passes on structures it will never meet.

Three of them are the ones that matter:

  * the plain `rgb` radiance, which is how the negative mirrored area lamp appeared
    (`-2.058756`, from `area = size*scale.x * size*scale.y` with `scale.x < 0`);
  * the `blender_light_attenuation` WRAPPER, which nests the real `radiance` one level down,
    so a checker that only looks at the immediate value misses every spread-limited lamp;
  * an image-texture chain carrying a UV mapping of `-1`, which is ORDINARY and must not be
    flagged. An earlier draft of the checker flagged it, which is why there is a test.
"""

import importlib.util
import os

# Loaded BY PATH rather than by package import. The addon's subpackage is literally named
# `io`, so putting its directory on `sys.path` would shadow the standard library's `io` for
# the whole test session -- a trap worth avoiding rather than working around. `validate` has
# no intra-package imports, so a direct load is exact.
_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     '..', 'mitsuba-blender', 'io', 'exporter', 'validate.py')
_spec = importlib.util.spec_from_file_location('_mb_validate', _PATH)
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)


class _Log:
    """Stands in for `export_ctx.log`, recording instead of raising."""

    def __init__(self):
        self.calls = []

    def __call__(self, message, level='INFO', key=None):
        self.calls.append((level, key, message))

    def keys(self):
        return sorted(k for lvl, k, _ in self.calls if lvl == 'WARN')


def _run(scene):
    log = _Log()
    n = V.validate_scene_dict(scene, log)
    return n, log


def test01_a_negative_rgb_radiance_is_caught():
    """The actual bug: a mirrored area lamp exported at -2.058756."""
    scene = {'elm__391': {'type': 'rectangle',
                          'emitter': {'type': 'area',
                                      'radiance': {'type': 'rgb',
                                                   'value': [-2.058756] * 3}}}}
    n, log = _run(scene)
    assert n >= 1, "a plainly negative radiance was not reported"
    assert 'negative_radiance' in log.keys(), log.calls
    assert '-2.05876' in log.calls[0][2] or '-2.05876' in str(log.calls), log.calls


def test02_a_negative_radiance_inside_a_wrapper_is_caught():
    """Spread-limited lamps nest the real radiance under `blender_light_attenuation`."""
    scene = {'elm__389': {'type': 'rectangle',
                          'emitter': {'type': 'area',
                                      'radiance': {'type': 'blender_light_attenuation',
                                                   'mode': 'AREA_SPREAD',
                                                   'tan_half_spread': 22.9037,
                                                   'normalize_spread': 0.046780,
                                                   'radiance': {'type': 'rgb',
                                                                'value': [-1.5, -1.5, -1.5]}}}}}
    n, log = _run(scene)
    assert 'negative_radiance' in log.keys(), (
        "a negative radiance one level inside the spread wrapper was missed; every "
        "spread-limited lamp in a scene would slip past. calls=%r" % (log.calls,))


def test03_an_ordinary_negative_uv_is_not_flagged():
    """A UV mapping offset of -1 is not a defect. This is the false positive to avoid."""
    scene = {'elm__372': {'type': 'rectangle',
                          'emitter': {'type': 'area',
                                      'radiance': {
                                          'type': 'math', 'mode': 'MULTIPLY',
                                          'input_1': 10.0,
                                          'input_0': {'type': 'bitmap',
                                                      'filename': 'x.png',
                                                      'raw': True,
                                                      'uv': {'type': 'rgb',
                                                             'value': [-1.0, -1.0, -1.0]}}}}}}
    n, log = _run(scene)
    assert 'negative_radiance' not in log.keys(), (
        "a negative UV mapping value was reported as negative radiance; that is an "
        "ordinary texture transform and flagging it trains the reader to accept the loss "
        "key, which then hides real negative lamps. calls=%r" % (log.calls,))


def test04_a_negative_arithmetic_constant_is_caught():
    """A MULTIPLY by a negative constant does produce negative radiance."""
    scene = {'elm__374': {'type': 'rectangle',
                          'emitter': {'type': 'area',
                                      'radiance': {'type': 'math', 'mode': 'MULTIPLY',
                                                   'input_1': -10.0,
                                                   'input_0': {'type': 'bitmap',
                                                               'filename': 'x.png'}}}}}
    n, log = _run(scene)
    assert 'negative_radiance' in log.keys(), log.calls


def test05_nonfinite_values_are_caught():
    scene = {'elm__1': {'type': 'rectangle',
                        'emitter': {'type': 'area',
                                    'radiance': {'type': 'rgb',
                                                 'value': [float('nan'), 1.0, 1.0]}}}}
    n, log = _run(scene)
    assert 'nonfinite_value' in log.keys(), log.calls


def test06_bad_ior_and_roughness_are_caught():
    scene = {'mat-A': {'type': 'roughdielectric', 'int_ior': 0.0, 'alpha': -0.1}}
    n, log = _run(scene)
    ks = log.keys()
    assert 'nonpositive_ior' in ks, log.calls
    assert 'negative_roughness' in ks, log.calls


def test07_a_clean_scene_reports_nothing():
    """VACUITY: a validator that fires on everything is not a validator.

    This mirrors the real export's ordinary content -- positive lamps, a spread wrapper, a
    textured emitter with a negative UV, a sane dielectric, and a `to_world` full of
    negative matrix entries, which are completely normal.
    """
    scene = {
        'elm__386': {'type': 'rectangle',
                     'to_world': [-1.0, 0.0, 0.0, -3.2, 0.0, -1.0, 0.0, 1.5,
                                  0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                     'emitter': {'type': 'area',
                                 'radiance': {'type': 'rgb', 'value': [119.366] * 3}}},
        'elm__389': {'type': 'rectangle',
                     'emitter': {'type': 'area',
                                 'radiance': {'type': 'blender_light_attenuation',
                                              'mode': 'AREA_SPREAD',
                                              'tan_half_spread': 22.9037,
                                              'normalize_spread': 0.046780,
                                              'radiance': {'type': 'rgb',
                                                           'value': [2.0587] * 3}}}},
        'mat-Glass': {'type': 'dielectric', 'int_ior': 1.45, 'ext_ior': 1.0},
        'mat-Rough': {'type': 'roughconductor', 'alpha': 0.3},
    }
    n, log = _run(scene)
    assert n == 0, "clean scene produced %d violation(s): %r" % (n, log.calls)
    assert log.keys() == [], log.calls
