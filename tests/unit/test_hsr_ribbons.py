"""Particle hair geometry on a paired CUDA backend."""

from types import SimpleNamespace

import bpy
import numpy as np
import pytest

from test_hsr_render_features import _export, _nodes
from test_hsr_surfaces import _surface


def _hair(scene, children, *, scale=(-2, 2, 2)):
    obj = bpy.data.objects['Cube']
    obj.scale = scale
    psys = obj.modifiers.new('Hair', 'PARTICLE_SYSTEM').particle_system
    settings = psys.settings
    settings.type = 'HAIR'
    settings.count = 6
    settings.hair_length = .45
    settings.child_type = children
    settings.child_percent = settings.rendered_child_count = 3
    settings.use_close_tip = False
    settings.root_radius = .1
    settings.tip_radius = .02
    settings.radius_scale = .5
    settings.display_step = settings.render_step = 2
    scene.cycles_curves.shape = 'RIBBONS'
    scene.cycles_curves.subdivisions = 10
    bpy.context.view_layer.update()
    return settings


@pytest.mark.parametrize('children,expected', [('NONE', 6), ('SIMPLE', 18)])
@pytest.mark.parametrize('paired', [False, True])
def test_export_ribbons(hsr_cuda_scene, tmp_path, children, expected, paired):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    _hair(scene, children)
    converter = exporter.SceneConverter(render=False, fail_on_scene_loss=True,
                                        use_cycles_surface=paired, use_cycles_ribbons=True)
    _export(exporter, tmp_path, converter=converter)
    shape, = _nodes(converter, 'ribboncurve')
    assert shape['steps'] == 16
    assert not _nodes(converter, 'linearcurve')
    filename = str(tmp_path / shape['filename'])
    packed = mi.PackedFile.open(filename)
    entry = packed.entry(shape['index'])
    assert entry.read(4) == b'CURV' and entry.read_uint32() == 1
    assert entry.read_uint32() == expected and entry.read_uint32() == expected * 5
    offsets = np.frombuffer(entry.read_array(4 * (expected + 1)), dtype='<u4')
    points = np.frombuffer(entry.read_array(16 * expected * 5), dtype='<f4').reshape(-1, 4)
    np.testing.assert_array_equal(np.diff(offsets), 5)
    np.testing.assert_allclose(points[offsets[:-1], 3], .05, rtol=1e-5)
    np.testing.assert_allclose(points[offsets[1:] - 1, 3], .01, rtol=1e-5)
    geometry = mi.load_dict(dict(type='ribboncurve', filename=filename, index=shape['index'],
                                 steps=shape['steps']))
    assert geometry.bbox().valid() and geometry.primitive_count() == 4 * expected


@pytest.mark.parametrize('paired,kind', [(False, 'RIBBONS'), (True, 'RIBBONS'), (True, 'THICK')])
def test_linear_control(hsr_cuda_scene, tmp_path, paired, kind):
    exporter, scene = hsr_cuda_scene
    _hair(scene, 'NONE', scale=(1, 1, 1))
    scene.cycles_curves.shape = kind
    converter = exporter.SceneConverter(render=False, fail_on_scene_loss=True,
                                        use_cycles_surface=paired, use_cycles_ribbons=False)
    _export(exporter, tmp_path, converter=converter)
    assert len(_nodes(converter, 'linearcurve')) == 1 and not _nodes(converter, 'ribboncurve')


@pytest.mark.parametrize('show_emitter,show_paths', [(False, True), (True, False)])
def test_emitter_and_hair_visibility(hsr_cuda_scene, tmp_path, show_emitter, show_paths):
    exporter, scene = hsr_cuda_scene
    _hair(scene, 'NONE')
    obj = bpy.data.objects['Cube']
    obj.show_instancer_for_render = show_emitter
    obj.show_instancer_for_viewport = not show_emitter
    mod, = [m for m in obj.modifiers if m.type == 'PARTICLE_SYSTEM']
    mod.show_render = show_paths
    converter = exporter.SceneConverter(render=False, fail_on_scene_loss=True, use_cycles_surface=True,
                                        use_cycles_ribbons=True)
    _export(exporter, tmp_path, converter=converter)
    assert bool(_nodes(converter, 'packed')) == show_emitter
    assert bool(_nodes(converter, 'ribboncurve')) == show_paths


def test_mirrored_hair_instance(hsr_cuda_scene, tmp_path):
    """The particle cache is in the original placement even for collection copies."""
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    _hair(scene, 'NONE')
    obj = bpy.data.objects['Cube']
    obj.location = (1., 2., 3.)
    obj.rotation_euler = (.2, -.3, .1)
    obj.show_instancer_for_render = False
    collection = bpy.data.collections.new('Strand collection')
    scene.collection.children.link(collection)
    collection.objects.link(obj)
    for parent in tuple(obj.users_collection):
        if parent != collection:
            parent.objects.unlink(obj)
    copy = bpy.data.objects.new('Strand copy', None)
    copy.instance_type = 'COLLECTION'
    copy.instance_collection = collection
    copy.scale = (-3., 3., 3.)
    copy.location = (20., -3., 5.)
    copy.rotation_euler = (.2, -.1, .5)
    scene.collection.objects.link(copy)
    converter = exporter.SceneConverter(render=False, fail_on_scene_loss=True, use_cycles_surface=True,
                                        use_cycles_ribbons=True)
    converter.export_ctx.export_ids = True
    _export(exporter, tmp_path, converter=converter)
    assert not _nodes(converter, 'packed', 'instance', 'shapegroup')
    paths = []
    for shape in _nodes(converter, 'ribboncurve'):
        packed = mi.PackedFile.open(str(tmp_path / shape['filename']))
        entry = packed.entry(shape['index'])
        assert entry.read(4) == b'CURV' and entry.read_uint32() == 1
        n, m = entry.read_uint32(), entry.read_uint32()
        assert (n, m) == (6, 30)
        entry.read_array(4 * (n + 1))
        paths.append(np.frombuffer(entry.read_array(16 * m), dtype='<f4').reshape(-1, 4))
    base, placed = sorted(paths, key=lambda p: p[0, 3])
    axis = np.asarray(converter.export_ctx.axis_mat)
    transform = axis @ np.asarray(copy.matrix_world) @ np.linalg.inv(axis)
    expected = base[:, :3] @ transform[:3, :3].T + transform[:3, 3]
    np.testing.assert_allclose(placed[:, :3], expected, atol=1e-5)
    np.testing.assert_allclose(placed[:, 3], base[:, 3] * 3., atol=2e-7)


def test_generated_noise_uses_strand_roots(hsr_cuda_scene, tmp_path):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    material, shader = _surface(scene)
    noise = material.node_tree.nodes.new('ShaderNodeTexNoise')
    material.node_tree.links.new(noise.outputs['Fac'], shader.inputs['Roughness'])
    _hair(scene, 'NONE')
    converter = exporter.SceneConverter(render=False, fail_on_scene_loss=True, use_cycles_surface=True,
                                        use_cycles_ribbons=True)
    _export(exporter, tmp_path, converter=converter)
    shape, = _nodes(converter, 'ribboncurve')
    filename = str(tmp_path / shape['filename'])
    params = {k: shape[k] for k in ('type', 'index', 'to_object', 'generated_scale', 'generated_offset')}
    geometry = mi.load_dict(dict(filename=filename, **params))
    packed = mi.PackedFile.open(filename)
    entry = packed.entry(shape['index'])
    assert entry.read(4) == b'CURV' and entry.read_uint32() == 1
    n, p = entry.read_uint32(), entry.read_uint32()
    offsets = np.frombuffer(entry.read_array(4 * (n + 1)), dtype='<u4')
    points = np.frombuffer(entry.read_array(16 * p), dtype='<f4').reshape(-1, 4)
    roots = points[offsets[:-1], :3] / np.float32([-2., 2., 2.])
    expected = np.repeat(.5 + roots * .5, 4, axis=0)
    si = dr.zeros(mi.SurfaceInteraction3f, len(expected))
    si.prim_index = dr.arange(mi.UInt32, len(expected))
    coords = geometry.eval_attribute_3('vertex_hsr_generated', si)
    np.testing.assert_allclose(np.asarray(coords).T, expected, atol=3e-6)


@pytest.mark.parametrize('failure', ['nonuniform', 'viewport', 'viewport_children'])
def test_strict_ribbon_loss(hsr_cuda_scene, tmp_path, failure):
    exporter, scene = hsr_cuda_scene
    children = 'SIMPLE' if failure == 'viewport_children' else 'NONE'
    settings = _hair(scene, children, scale=(1, 1, 1))
    if failure == 'nonuniform':
        bpy.data.objects['Cube'].scale = (2, 1, 1)
        message = 'Nonuniform'
    else:
        # Neither render-only RNA property tags the viewport dependency graph.
        if failure == 'viewport':
            settings.render_step = 3
        else:
            settings.rendered_child_count = 4
        message = 'viewport path cache'
    converter = exporter.SceneConverter(render=False, fail_on_scene_loss=True, use_cycles_surface=True,
                                        use_cycles_ribbons=True)
    with pytest.raises(RuntimeError, match=message):
        _export(exporter, tmp_path, converter=converter)


@pytest.mark.parametrize('profile', [-1., -.5, 0., .5, 1.])
def test_radius_is_parameterized_by_length(hsr_cuda_scene, profile):
    from bl_ext.user_default.mitsuba_blender.convert.export.ribbons import _radii

    settings = SimpleNamespace(root_radius=1., tip_radius=0., shape=profile,
                               radius_scale=2., use_close_tip=True)
    xyz = np.float32([[[0, 0, 0], [1, 0, 0], [1, 3, 0]]])
    radius = _radii(xyz, settings, 1.)
    exponent = 1 + profile if profile < 0 else (1 / (1 - profile) if profile < 1 else np.inf)
    np.testing.assert_allclose(radius, [[1., .75 ** exponent, 0.]], atol=1e-6)
