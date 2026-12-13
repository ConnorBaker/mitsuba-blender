"""Replace evaluated geometry only with a complete static render snapshot."""

import bpy
import numpy as np
import pytest

from test_hsr_render_features import _export
from test_hsr_uv_layers import _uv_layers


def _frozen(data, dtype='<f4'):
    # mathutils.Matrix exposes column-major strides. The render bridge
    # returns twelve packed row-major entries and a homogeneous final row.
    result = np.array(data, dtype=dtype, order="C")
    result.flags.writeable = False
    return result


def _fixture(scene, choice='Paint.A'):
    # The evaluated object is a subdivided cube. A different topology makes
    # accidental use of its vertices or loops directly observable.
    tree, _ = _uv_layers(scene, choice)
    obj = bpy.data.objects['Cube']
    mod = obj.modifiers.new("Surface", 'SUBSURF')
    mod.use_adaptive_subdivision = True
    obj.scale.z = 2.
    obj.location.z = .25
    material = obj.material_slots[0].material
    material.displacement_method = 'DISPLACEMENT'
    node = tree.nodes.new('ShaderNodeDisplacement')
    node.inputs['Height'].default_value = 1.
    node.inputs['Scale'].default_value = .2
    tree.links.new(node.outputs['Displacement'], tree.get_output_node('CYCLES').inputs['Displacement'])
    bpy.context.view_layer.update()
    return obj, dict(
        name=obj.name_full, uid=obj.session_uid,
        material_uids=[material.session_uid],
        adaptive=True, displaced=True, matrix_world=_frozen(obj.matrix_world),
        positions=_frozen([[-1, -1, .5], [1, -1, .5], [1, 1, .5], [-1, 1, .5]]),
        loop_vert=_frozen([0, 1, 2, 0, 2, 3], '<i4'),
        prim_mats=_frozen([0, 0], '<i4'),
        normals=_frozen([[0, 0, 1]] * 6),
        uv_name='Paint.A', uvs=_frozen([[.75, .25]] * 6),
    )


def _convert(exporter, directory, data):
    cv = exporter.SceneConverter(render=True, fail_on_scene_loss=True,
                                 final_meshes=data)
    return _export(exporter, directory, converter=cv)


def test_final_mesh_surface_and_active_uv(hsr_cuda_scene, tmp_path):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    obj, mesh = _fixture(scene)
    called = []

    def provider(graph):
        called.append(graph.scene.name_full)
        return {obj.session_uid: mesh}

    converter = _convert(exporter, tmp_path, provider)
    assert called == [scene.name_full]
    assert not converter.export_ctx.accepted_losses
    loaded = converter.dict_to_scene()
    # The default Blender point light also contributes an emitter shape.
    shape, = [s for s in loaded.shapes() if s.emitter() is None]
    assert shape.primitive_count() == 2
    ray, _ = loaded.sensors()[0].sample_ray(0., .5, [.48, .5], [.5, .5])
    si = loaded.ray_intersect(ray)
    assert bool(si.is_valid()[0])
    # Already displaced, exactly one object transform. The evaluated cube
    # and a second application of its displacement both give different hits.
    assert si.p.z[0] == pytest.approx(1.25, abs=2.e-6)
    np.testing.assert_allclose(np.asarray(si.uv).ravel(), [.75, .25], atol=1.e-6)
    mapping = converter.scene_dict()["mat-Surface"]["base_color"]
    image = dict(mapping['input'])
    image['filename'] = str(tmp_path / image['filename'])
    field = mi.load_dict(dict(mapping, input=image))
    np.testing.assert_allclose(np.asarray(field.eval_3(si)).ravel(), [.2, .8, .1], atol=2.e-5)
    assert mi.variant() == 'cuda_ad_rgb'


def test_interpolate_local_normals_before_nonuniform_scale(hsr_cuda_scene, tmp_path):
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    obj, mesh = _fixture(scene)
    mesh['normals'] = _frozen([[0, 0, 1], [1, 0, 0], [0, 0, 1]] + [[0, 0, 1]] * 3)
    loaded = _convert(exporter, tmp_path, {obj.session_uid: mesh}).dict_to_scene()
    # Barycentric weights (.25, .5, .25). Baking the scale would give
    # 45 degrees instead of atan(2), a difference of 18.435 degrees.
    si = loaded.ray_intersect(mi.Ray3f([.5, -.5, 5], [0., 0., -1.]))
    assert bool(si.is_valid()[0])
    np.testing.assert_allclose(np.asarray(si.sh_frame.n).ravel(), np.array([2., 0., 1.]) / np.sqrt(5),
                               atol=5.e-5)


@pytest.mark.parametrize(('key', 'replacement', 'reason'), [
    ('positions', _frozen([[np.nan, 1, 1]] * 4), 'positions'),
    ('positions', np.zeros((4, 3), dtype='<f4'), 'positions'),
    ('normals', _frozen([[0, 0, 0]] * 6), 'Non-unit'),
    ('loop_vert', _frozen([0, 1, 2, 2, 1, 4], '<i4'), 'corner index'),
    ('prim_mats', _frozen([0, 2], '<i4'), 'material index'),
    ('matrix_world', _frozen(np.eye(4)), 'Transform'),
    ('material_uids', [0], 'slots changed'),
    ('uv_name', 'wrong', 'Active render UV'),
    ('uvs', _frozen([[.75, .25]] * 4), 'uvs'),
    ('adaptive', False, 'Adaptive subdivision'),
    ('displaced', False, 'Displacement changed'),
])
def test_invalid_snapshots_are_rejected(hsr_cuda_scene, tmp_path, key, replacement, reason):
    exporter, scene = hsr_cuda_scene
    obj, mesh = _fixture(scene)
    mesh[key] = replacement
    with pytest.raises(Exception, match=reason):
        _convert(exporter, tmp_path, {obj.session_uid: mesh})


@pytest.mark.parametrize(('method', 'reason'), [
    ('BUMP', 'Displacement changed'), ('BOTH', 'undisplaced_positions')])
def test_automatic_bump_requires_matching_geometry(hsr_cuda_scene, tmp_path, method, reason):
    exporter, scene = hsr_cuda_scene
    obj, mesh = _fixture(scene)
    obj.material_slots[0].material.displacement_method = method
    with pytest.raises(Exception, match=reason):
        _convert(exporter, tmp_path, {obj.session_uid: mesh})


@pytest.mark.parametrize('space', ['OBJECT', 'WORLD'])
@pytest.mark.parametrize('coordinate', ['UV', 'Generated'])
def test_both_uses_the_original_surface_for_bump(hsr_cuda_scene, tmp_path, space, coordinate):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    obj, mesh = _fixture(scene)
    mat = obj.material_slots[0].material
    mat.displacement_method = 'BOTH'
    tree = mat.node_tree
    coord = tree.nodes.new('ShaderNodeTexCoord')
    component = tree.nodes.new('ShaderNodeSeparateXYZ')
    disp = next(node for node in tree.nodes if node.type == 'DISPLACEMENT')
    disp.space = space
    tree.links.new(coord.outputs[coordinate], component.inputs[0])
    tree.links.new(component.outputs[0], disp.inputs['Height'])
    mesh['undisplaced_positions'] = _frozen([[-2, -1, 0], [2, -1, 0], [2, 1, 0], [-2, 1, 0]])
    mesh['undisplaced_normals'] = _frozen([[0, 0, 1]] * 6)
    mesh['generated'] = _frozen([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    mesh['uvs'] = _frozen(mesh['generated'][mesh['loop_vert'], :2])
    converter = _convert(exporter, tmp_path, {obj.session_uid: mesh})
    assert not converter.export_ctx.accepted_losses
    assert converter.export_ctx.bump_templates
    assert not converter.export_ctx.bump_templates.keys() & converter.scene_dict().keys()
    with converter.bound_scene() as loaded:
        si = loaded.ray_intersect(mi.Ray3f([.5, -.5, 5.], [0., 0., -1.]))
        assert bool(si.is_valid()[0]) and int(si.instance_index[0]) != 0
        assert si.p.z[0] == pytest.approx(1.25, abs=2.e-6)
        group, = [v for v in converter.scene_dict().values()
                  if isinstance(v, dict) and v.get('type') == 'shapegroup']
        shape, = [v for v in group.values() if isinstance(v, dict) and v.get('type') == 'packed']
        bsdf = converter.export_ctx.data_get(shape['bsdf']['id'])
        bump = bsdf['bump_reference']
        assert bump['undisplaced']
        field = mi.load_dict(dict(bump, uv_step=.125))
        normal = si.to_world(mi.Vector3f(2. * field.eval_3(si, True) - 1.))
        # dU/dX = 1/4 on the original surface. Z scales by 2 at placement.
        slope = .2 if space == 'OBJECT' else .1
        np.testing.assert_allclose(np.asarray(normal).ravel(),
                                   np.array([-slope, 0., 1.]) / np.hypot(1., slope), atol=1.e-4)


def test_base_differentials_respect_uv_seams_and_collapsed_triangles(hsr_cuda_scene, mi_addon):
    from importlib import import_module
    _base_chart = import_module(mi_addon + '.convert.export.final_mesh')._base_chart

    p = np.array([[[1, 0, 0], [3, 0, 0], [2, 1, 1]]] * 3, 'f4')
    uv = np.array([[[1, 0], [3, 0], [2, 1]],
                   [[1, 0], [2, 0], [2, -1]],
                   [[.5, .5]] * 3], 'f4')
    dx, dy = _base_chart(p, uv)
    np.testing.assert_allclose(dx, [[1, 0, 0], [2, 0, 0], [2, 0, 0]])
    np.testing.assert_allclose(dy, [[0, 1, 1], [1, -1, -1], [1, 1, 1]])
    na, nb = _base_chart(p, None)
    np.testing.assert_allclose(na, p[:, 1] - p[:, 0])
    np.testing.assert_allclose(nb, p[:, 2] - p[:, 0])


def test_non_render_layer_is_not_reconstructed_from_source(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    obj, mesh = _fixture(scene, 'Paint A')
    with pytest.raises(Exception, match='lacks requested UV layer'):
        _convert(exporter, tmp_path, {obj.session_uid: mesh})


@pytest.mark.parametrize(('reason', 'mutation'), [
    ('Unused final mesh', 'hidden'),
    ('static geometry', 'animated'),
    ('material overrides', 'override'),
])
def test_unsupported_contexts(hsr_cuda_scene, tmp_path, reason, mutation):
    exporter, scene = hsr_cuda_scene
    obj, mesh = _fixture(scene)
    if mutation == 'hidden':
        obj.hide_render = True
    elif mutation == 'animated':
        scene.render.use_motion_blur = True
    else:
        bpy.context.view_layer.material_override = obj.material_slots[0].material
    with pytest.raises(Exception, match=reason):
        _convert(exporter, tmp_path, {obj.session_uid: mesh})
