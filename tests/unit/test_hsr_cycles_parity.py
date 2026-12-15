"""Cycles-parity behaviour ported from the HSR fork branch.

Exercise the scene export path, including evaluated objects and the current
packed mesh format.

Provenance of the four, on the fork branch `hsr/blender52-mitsuba39`:
  f6a23d5  max_depth = max_bounces + 2
  9e5bd4a  collection-level hide_render
  4f4669f  the pixel filter (two halves) and portal lights
"""

import bpy
import pytest


def _converter(mi_addon, render=False):
    from bl_ext.user_default.mitsuba_blender.io.exporter import SceneConverter
    return SceneConverter(render=render)


def _export(mi_addon, tmp_path, render=False):
    converter = _converter(mi_addon, render)
    converter.export_ctx.directory = str(tmp_path)
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
    return converter.export_ctx.scene_data


def _entries(data):
    return [v for v in data.values() if isinstance(v, dict)]


def _of_type(data, t):
    return [v for v in _entries(data) if v.get('type') == t]


# --------------------------------------------------------------- f6a23d5

@pytest.mark.parametrize('bounces', [0, 1, 2, 3, 7])
def test_max_depth_is_cycles_max_bounces_plus_two(mi_addon, fresh_scene,
                                                  tmp_path, bounces):
    """Cycles' counters EXCLUDE the first scattering event, Mitsuba's INCLUDE
    it, so D = B + 2.

    WHAT THIS TEST DOES AND DOES NOT CERTIFY. It pins the MAPPING, which is
    all a dict-level test can reach. The 0.9998-0.9999 furnace agreement in
    f6a23d5 was measured at these same five values but with the per-lobe
    budgets ALSO emitted, and f6a23d5's own message insists the two halves are
    jointly load-bearing. `0cb0dbf` then removed the per-lobe half and
    re-argued in PROSE that `+2` stands alone in an all-diffuse furnace --
    without re-measuring. So `max_depth + 2` ALONE reproducing Cycles is
    currently unverified, and the furnace figures must not be carried over to
    this configuration. It is still strictly better than the 1:1 mapping
    upstream ships, which has no offset at all."""
    scene = fresh_scene
    scene.render.engine = 'CYCLES'
    scene.cycles.max_bounces = bounces

    data = _export(mi_addon, tmp_path)
    integrator = _of_type(data, 'path')
    assert len(integrator) == 1
    assert integrator[0]['max_depth'] == bounces + 2


def test_max_depth_falls_back_without_cycles(mi_addon, fresh_scene, tmp_path):
    """The `+ 2` must not be applied to the no-Cycles default, which is
    already a Mitsuba-side number."""
    bpy.ops.preferences.addon_disable(module='cycles')
    try:
        assert not hasattr(bpy.context.scene, 'cycles')
        data = _export(mi_addon, tmp_path)
    finally:
        bpy.ops.preferences.addon_enable(module='cycles')
    assert _of_type(data, 'path')[0]['max_depth'] == 12


# --------------------------------------------------------------- 9e5bd4a

def _cube_in_collection(name, hide_render):
    coll = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(coll)
    coll.hide_render = hide_render
    bpy.ops.mesh.primitive_cube_add(location=(10.0, 0.0, 0.0))
    ob = bpy.context.object
    for c in list(ob.users_collection):
        c.objects.unlink(ob)
    coll.objects.link(ob)
    return ob


def test_collection_hide_render_is_honoured(mi_addon, fresh_scene, tmp_path):
    """`hide_render` on the OBJECT is only half of Blender's render
    visibility; a COLLECTION carries its own, and the depsgraph walked by the
    exporter is the VIEWPORT one, which still contains those objects."""
    ob = _cube_in_collection('Hidden', hide_render=True)
    assert not ob.hide_render      # the object's own flag is clear

    data = _export(mi_addon, tmp_path)
    names = ' '.join(str(k) for k in data.keys())
    shapes = _of_type(data, 'packed')
    # only the factory Cube survives
    assert len(shapes) == 1, f'{len(shapes)} shapes exported: {names}'


def test_visible_collection_is_still_exported(mi_addon, fresh_scene, tmp_path):
    """The CONTROL for the test above: the same construction with
    `hide_render` clear must export BOTH cubes. Without this, a filter that
    dropped everything would pass."""
    _cube_in_collection('Shown', hide_render=False)

    data = _export(mi_addon, tmp_path)
    shapes = _of_type(data, 'packed')
    assert len(shapes) == 2


# --------------------------------------------------------------- 4f4669f

def _film(data):
    sensors = _of_type(data, 'perspective') + _of_type(data, 'thinlens')
    assert len(sensors) == 1
    return sensors[0]['film']


def test_cycles_gaussian_filter_width_is_rescaled(mi_addon, fresh_scene,
                                                  tmp_path):
    """Cycles rescales `filter_width` by 3 and samples over [0, width/2], so
    its Gaussian is exp(-8 v^2 / fw^2) and sigma = fw/4. Passing the width
    through as `stddev` is 4x too wide."""
    scene = fresh_scene
    scene.render.engine = 'CYCLES'
    scene.cycles.pixel_filter_type = 'GAUSSIAN'
    scene.cycles.filter_width = 1.5

    rfilter = _film(_export(mi_addon, tmp_path))['rfilter']
    assert rfilter['type'] == 'gaussian'
    assert rfilter['stddev'] == pytest.approx(1.5 / 4.0)


def test_cycles_blackman_harris_is_exported(mi_addon, fresh_scene, tmp_path):
    """BLACKMAN_HARRIS is Blender's DEFAULT and matched no branch at all, so
    no `rfilter` key was written and Mitsuba fell back to its own Gaussian."""
    scene = fresh_scene
    scene.render.engine = 'CYCLES'
    scene.cycles.pixel_filter_type = 'BLACKMAN_HARRIS'
    scene.cycles.filter_width = 1.5

    rfilter = _film(_export(mi_addon, tmp_path))['rfilter']
    assert rfilter['type'] == 'blackman_harris'
    assert rfilter['radius'] == pytest.approx(1.5)


def test_cycles_box_filter_unchanged(mi_addon, fresh_scene, tmp_path):
    scene = fresh_scene
    scene.render.engine = 'CYCLES'
    scene.cycles.pixel_filter_type = 'BOX'
    assert _film(_export(mi_addon, tmp_path))['rfilter'] == {'type': 'box'}


def test_portal_light_guides_sampling_without_emitting(mi_addon, fresh_scene, tmp_path):
    """A Cycles portal emits nothing. Exporting it as an `area` emitter
    invents a light the reference render does not have -- 8 of the 16 area
    lights in Blender's own 4.1 splash scene are portals."""
    bpy.ops.object.light_add(type='AREA', location=(0.0, 0.0, 5.0))
    light = bpy.context.object
    light.data.cycles.is_portal = True

    data = _export(mi_addon, tmp_path)
    areas = _of_type(data, 'area')
    assert areas == [], f'portal exported as {areas}'
    assert len(_of_type(data, 'portal')) == 1


def test_non_portal_area_light_is_exported(mi_addon, fresh_scene, tmp_path):
    """The CONTROL: the same lamp with `is_portal` clear must still export.
    Without it, a skip rule that dropped every area light would pass."""
    bpy.ops.object.light_add(type='AREA', location=(0.0, 0.0, 5.0))
    bpy.context.object.data.cycles.is_portal = False

    data = _export(mi_addon, tmp_path)
    dumped = repr(data)
    assert 'area' in dumped, dumped[:400]


def _constant_world(case, path, method, *, paired=True, converter=None):
    exporter, scene = case
    scene.world.cycles.sampling_method = method
    if converter is None:
        converter = exporter.SceneConverter(render=True, use_cycles_surface=paired,
                                             fail_on_scene_loss=True)
    converter.set_path(str(path))
    bpy.context.view_layer.update()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get(), ignore_background=False)
    return converter


@pytest.mark.parametrize('method', ['AUTOMATIC', 'MANUAL', 'NONE'])
@pytest.mark.parametrize('other_light', [False, True])
def test_constant_world_sampling(hsr_cuda_scene, tmp_path, method, other_light):
    """A zero scene proposal must leave the world visible to BSDF rays."""
    import drjit as dr
    import mitsuba as mi

    lamp = bpy.data.objects['Light']
    lamp.hide_render = not other_light
    lamp.data.shadow_soft_size = 0.
    xml = tmp_path / 'scene.xml'
    converter = _constant_world(hsr_cuda_scene, xml, method)
    converter.dict_to_xml(str(xml))
    for target in (converter.dict_to_scene(), mi.load_file(str(xml))):
        env = target.environment()
        assert env.sampling_weight() == 0.
        it = dr.zeros(mi.Interaction3f)
        it.p = mi.Point3f(0., 0., 0.)
        # Emitter-local sampling still works, but contributes no scene PDF.
        hit, _ = env.sample_direction(it, [.3, .6])
        assert dr.all(hit.pdf > 0.)
        dr.assert_allclose(target.pdf_emitter_direction(it, hit), 0.)
        assert dr.all(env.eval(dr.zeros(mi.SurfaceInteraction3f)) > 0., axis=None)
        ds, value = target.sample_emitter_direction(it, [.25, .5], False)
        if other_light:
            assert dr.all(ds.pdf > 0.)
            assert dr.all(ds.delta)
            assert dr.all(value > 0., axis=None)
        else:
            dr.assert_allclose(ds.pdf, 0.)
            dr.assert_allclose(value, 0.)


@pytest.mark.parametrize('method', ['AUTOMATIC', 'MANUAL', 'NONE'])
def test_constant_world_portal(hsr_cuda_scene, tmp_path, method):
    import drjit as dr
    import mitsuba as mi

    bpy.data.objects['Light'].hide_render = True
    bpy.ops.object.light_add(type='AREA', location=(0., 0., 5.))
    portal = bpy.context.object
    portal.data.cycles.is_portal = True
    path = tmp_path / 'portal.xml'
    converter = _constant_world(hsr_cuda_scene, path, method)
    data = converter.export_ctx.scene_data
    assert data.get('portal_weight', .5) == (1. if method == 'NONE' else .5)
    converter.dict_to_xml(str(path))
    for target in (converter.dict_to_scene(), mi.load_file(str(path))):
        assert len(target.portals()) == 1
        assert target.environment().sampling_weight() == 1.
        it = dr.zeros(mi.Interaction3f)
        it.p = mi.Point3f(0., 0., 0.)
        ds, _ = target.sample_emitter_direction(it, [.3, .6], False)
        assert dr.all(ds.pdf > 0.)
        dr.assert_allclose(target.pdf_emitter_direction(it, ds), ds.pdf)

    # Reuse must discard the previous portal and any explicit scene weight.
    portal.hide_render = True
    _constant_world(hsr_cuda_scene, path, method, converter=converter)
    assert 'portal_weight' not in converter.export_ctx.scene_data
    assert converter.dict_to_scene().environment().sampling_weight() == 0.


def test_unpaired_world_unchanged(hsr_cuda_scene, tmp_path):
    converter = _constant_world(hsr_cuda_scene, tmp_path / 'scene.xml', 'AUTOMATIC',
                                paired=False)
    assert converter.dict_to_scene().environment().sampling_weight() == 1.
