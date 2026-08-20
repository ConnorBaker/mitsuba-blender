"""Contract tests on the EXPORTED DICT itself -- no render, no reference image.

The render-comparison tests in this directory are the ground truth and are irreplaceable, but
they are slow, they need a GPU, and a wrong number in the exported dict reaches them only as a
slightly-off image that a tolerance may swallow. Several defects found on this exporter were
of exactly that shape: correct-looking output, wrong scene.

Everything below would have caught a real bug at essentially zero cost:

  * the integrator's depth mapping. Cycles' counters EXCLUDE the first scattering event and
    Mitsuba's INCLUDE it, so `max_depth = max_bounces + 2` and each per-lobe budget is its
    Cycles value + 1. Exporting them 1:1 rendered every scene one bounce short -- invisible
    in a converged scene, 33% low at `max_bounces = 1` in a closed box. A previous pass fixed
    HALF of it (`max_depth` only), which measures identically to no fix at all, because
    whichever counter is left short becomes the binding one.

  * a lamp's ray visibility. A Blender AREA light carries `visible_camera = False` out of the
    box, so Cycles does not draw lamps to the camera; the exporter dropped the switch and
    Mitsuba drew every lamp at full emitter radiance. In a furnace box that was a 4.07x error
    in the mean while the MEDIAN was within 4%, which is precisely the kind of defect an
    image-difference tolerance is bad at seeing and a dict assertion is good at.

  * a switch that CANNOT be expressed must be refused rather than dropped. A delta emitter has
    no surface to hang ray visibility on, so `visible_diffuse = False` on a point lamp changes
    which surfaces it lights and has no Mitsuba equivalent. Dropping it silently would render
    a scene Blender would not.
"""

import importlib

import mitsuba as mi
# The exporter builds `mi.ScalarTransform4f` for every lamp's `to_world`, and Mitsuba refuses
# to expose any type before a variant is chosen ("cannot import name 'ScalarTransform4f'").
# `scalar_rgb` is what the other tests in this directory select, and nothing here renders.
mi.set_variant("scalar_rgb")

import bpy
import pytest


class _NullProgress:
    """`scene_to_dict` drives a progress bar; nothing here needs one."""

    def progress_update(self, value):
        pass


def _module(name):
    # The addon package is literally named `mitsuba-blender`, so it is not importable with
    # the `import` statement and every test in this directory reaches it this way.
    return importlib.import_module(name)


def _empty_scene(**cycles):
    """A scene with nothing in it, Cycles selected, and the given bounce settings applied."""
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    for key, value in cycles.items():
        assert hasattr(scene.cycles, key), f"Blender {bpy.app.version_string} has no cycles.{key}"
        setattr(scene.cycles, key, value)
    return scene


def _to_dict():
    exporter = _module("mitsuba-blender.io.exporter")
    converter = exporter.SceneConverter()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get(), _NullProgress())
    return converter.export_ctx.scene_data


def _plugins(scene_data, predicate):
    return [v for v in scene_data.values() if isinstance(v, dict) and predicate(v)]


def _the_integrator(scene_data):
    found = _plugins(scene_data, lambda p: p.get('type') == 'path')
    assert len(found) == 1, f"expected exactly one path integrator, got {len(found)}"
    return found[0]


def _add_lamp(kind, **data_attrs):
    light = bpy.data.lights.new('L', type=kind)
    for key, value in data_attrs.items():
        assert hasattr(light, key), f"Blender {bpy.app.version_string} has no light.{key}"
        setattr(light, key, value)
    obj = bpy.data.objects.new('L', light)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def test01_integrator_depths_follow_cycles_bounce_semantics():
    """`max_depth` is `max_bounces + 2`; every per-lobe budget is its Cycles value + 1.

    The two halves are asserted together on purpose. They are independently load-bearing --
    patching either one alone leaves the other binding and measures as no change -- so a test
    that checked only `max_depth` would have passed against the half-fix that shipped.
    """
    _empty_scene(max_bounces=3, diffuse_bounces=2, glossy_bounces=1,
                 transmission_bounces=0, transparent_max_bounces=5)
    integrator = _the_integrator(_to_dict())

    assert integrator['max_depth'] == 5, "max_depth must be max_bounces + 2"
    assert integrator['diffuse_max_depth'] == 3
    assert integrator['glossy_max_depth'] == 2
    assert integrator['transmission_max_depth'] == 1
    # Deliberately 1:1 -- Cycles budgets null crossings on their own counter and Mitsuba's
    # `transparent_max_depth` counts the same events.
    assert integrator['transparent_max_depth'] == 5


def test02_max_bounces_zero_still_renders_direct_lighting():
    """Cycles' `max_bounces = 0` already includes direct lighting; Mitsuba needs 2 for that.

    This is the boundary the +2 exists for. `max_depth = 1` renders only directly visible
    emitters and returns an exactly black image for a scene whose lamp is out of frame.
    """
    _empty_scene(max_bounces=0, diffuse_bounces=0, glossy_bounces=0,
                 transmission_bounces=0, transparent_max_bounces=0)
    integrator = _the_integrator(_to_dict())
    assert integrator['max_depth'] == 2
    # `path.cpp` compares the per-lobe counters AFTER incrementing, so 0 and 1 both permit
    # exactly one bounce -- which is what makes the +1 safe at the bottom of the range.
    assert integrator['diffuse_max_depth'] == 1


def test03_an_area_lamp_is_not_drawn_to_the_camera():
    """Blender lamps default to `visible_camera = False`, and the export must carry that."""
    _empty_scene()
    lamp = _add_lamp('AREA', shape='SQUARE', size=1.0)
    assert lamp.visible_camera is False, \
        "Blender changed its default; this test's premise needs rechecking, not its assertion"

    lamps = _plugins(_to_dict(), lambda p: 'emitter' in p and p.get('type') == 'rectangle')
    assert len(lamps) == 1
    assert lamps[0].get('visible_camera') is False, \
        "the lamp would be drawn to the camera at full emitter radiance; Cycles draws nothing"


def test04_an_area_lamp_that_IS_camera_visible_stays_visible():
    """VACUITY CONTROL: the property above must track Blender rather than be hard-coded off.

    Without this, an exporter that unconditionally wrote `visible_camera: False` on every lamp
    would pass test03 while being just as wrong in the other direction.
    """
    _empty_scene()
    lamp = _add_lamp('AREA', shape='SQUARE', size=1.0)
    lamp.visible_camera = True

    lamps = _plugins(_to_dict(), lambda p: 'emitter' in p and p.get('type') == 'rectangle')
    assert len(lamps) == 1
    assert 'visible_camera' not in lamps[0], \
        "only non-default switches are emitted, so a camera-visible lamp carries no property"


def test05_a_delta_lamp_with_an_inexpressible_switch_is_refused():
    """`visible_diffuse = False` on a point lamp has no Mitsuba equivalent, so it must raise."""
    export_context = _module("mitsuba-blender.io.exporter.export_context")
    _empty_scene()
    lamp = _add_lamp('POINT', shadow_soft_size=0.0)
    lamp.visible_diffuse = False

    with pytest.raises(export_context.ExportLoss) as excinfo:
        _to_dict()
    assert 'visible_diffuse' in str(excinfo.value)


def test06_a_delta_lamp_with_only_the_default_switch_is_accepted():
    """VACUITY CONTROL for test05, and the reason it is not simply "delta lamps raise".

    `visible_camera` is off on EVERY Blender lamp, and a delta emitter has no surface for a
    camera ray to hit, so dropping that one is exact. If the refusal were written on "any
    cleared switch" it would reject every point lamp in every scene.
    """
    _empty_scene()
    _add_lamp('POINT', shadow_soft_size=0.0)

    emitters = _plugins(_to_dict(), lambda p: p.get('type') == 'point')
    assert len(emitters) == 1
    assert 'visible_camera' not in emitters[0]
