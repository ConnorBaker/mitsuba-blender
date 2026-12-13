"""Emission below a paired Principled layer, including sampled mesh lights."""

import bpy
import numpy as np
import pytest

from test_hsr_render_features import _export, _f12, _nodes
from test_hsr_surfaces import _surface


def _source(scene):
    import mitsuba as mi

    assert scene.mitsuba.variant == mi.variant() == 'cuda_ad_rgb'
    bpy.data.objects['Light'].hide_render = True
    scene.world = None
    mat, node = _surface(scene)
    for name, value in {
        'Base Color': (0., 0., 0., 1.),
        'Specular IOR Level': 0., 'Coat Weight': .5, 'Coat IOR': 1.5,
        'Coat Tint': (0., .2, 1., 1.), 'Coat Roughness': 0.,
        'Emission Strength': 2., 'Emission Color': (.2, .5, .8, 1.),
    }.items():
        node.inputs[name].default_value = value
    return mat, node


def test_layered_emission_f12(hsr_cuda_scene, tmp_path):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    _source(scene)
    scene.camera.data.type = 'ORTHO'
    scene.camera.data.ortho_scale = .5
    converter = _export(exporter, tmp_path)
    shape, = _nodes(converter, 'packed')
    field = shape['emitter']['radiance']
    assert field['type'] == 'blender_layered_emission'
    assert field['mesh_normal']['name'] == 'vertex_hsr_emit_normal'
    # At normal incidence, the uncovered half transmits unchanged and
    # the coated half transmits (1 - .04 Fresnel) times its two-pass tint.
    expected = np.array([.4, 1., 1.6]) * (.5 + .5 * .96 * np.array([0., .2, 1.]))
    image = np.asarray(mi.render(converter.dict_to_scene()))
    np.testing.assert_allclose(image[24, 32, :3], expected, atol=2.e-5)
    f12 = _f12(scene, tmp_path / 'layered.exr')
    np.testing.assert_allclose(f12[..., :3], image[..., :3], atol=2.e-5)


def test_shared_smooth_emission(hsr_cuda_scene, tmp_path):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, node = _source(scene)
    mat.cycles.use_bump_map_correction = False
    node.inputs['Sheen Weight'].default_value = .8
    obj = bpy.data.objects['Cube']
    mesh = obj.data = bpy.data.meshes.new('Smooth')
    mesh.from_pydata([(-1., -.5, 0.), (1., -.5, 0.), (0., 1., 0.)], [], [(0, 1, 2)])
    mesh.update()
    mesh.polygons[0].use_smooth = True
    normals = np.array([[.28, .08, 1.], [.4, -.1, 1.], [.35, .21, 1.]])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    mesh.normals_split_custom_set_from_vertices(normals.tolist())
    mesh.materials.append(mat)
    obj.location.x = -3.
    obj.scale = (2., 1., .65)
    copy = obj.copy()
    scene.collection.objects.link(copy)
    copy.location.x = 3.
    copy.scale = (-.7, 1.1, 1.8)
    assert obj.data == copy.data
    converter = _export(exporter, tmp_path)
    shapes = _nodes(converter, 'packed')
    assert len(shapes) == 2 and shapes[0]['index'] != shapes[1]['index']
    loaded = converter.dict_to_scene()
    radiances = []
    for item in (obj, copy):
        it = dr.zeros(mi.Interaction3f)
        it.p = mi.Point3f(item.location.x, 0., 3.)
        si = loaded.ray_intersect(mi.Ray3f(it.p, mi.Vector3f(0., 0., -1.)))
        assert dr.all(si.is_valid())
        # The origin is the centroid. Normalize each transformed corner
        # before barycentric interpolation. The mirrored shape keeps +Z.
        world = normals / np.asarray(item.scale)
        world /= np.linalg.norm(world, axis=1, keepdims=True)
        expected = world.mean(axis=0)
        expected /= np.linalg.norm(expected)
        dr.assert_allclose(si.sh_frame.n, expected.tolist(), atol=5.e-4)
        emitter = si.emitter(loaded)
        radiances.append(np.array(emitter.eval(si)))
        # Independent readings from rows 15 and 16 of Cycles' sheen
        # albedo table at roughness .5. The two world-space cosines fall
        # into different columns. Red sees the uncovered half of the coat.
        col, lo, hi = ((30, .021820, .018645) if item == obj
                       else (23, .058015, .050725))
        frac = 31. * expected[2] - col
        assert 0. <= frac <= 1.
        albedo = lo + frac * (hi - lo)
        np.testing.assert_allclose(radiances[-1][0], .2 * (1. - .8 * albedo), atol=3.e-5)
        samples = mi.Point2f(dr.linspace(mi.Float, .1, .9, 8),
                             dr.linspace(mi.Float, .15, .8, 8))
        ds, weight = emitter.sample_direction(it, samples)
        assert dr.all(ds.pdf > 0.)
        hit = loaded.ray_intersect(mi.Ray3f(it.p, ds.d))
        assert dr.all(hit.is_valid())
        direct = emitter.eval(hit)
        dr.assert_allclose(weight * ds.pdf, direct, atol=3.e-5)
        dr.assert_allclose(emitter.eval_direction(it, ds), direct, atol=3.e-5)
        # Revisit a light-traced point with a camera ray. The emitted ray
        # samples a triangle uniformly and either hemisphere with p=.5.
        area = 1.5 * abs(item.scale.x * item.scale.y)
        for u in (.25, .75):
            ray, weight = emitter.sample_ray(0., .5, [.42, .54], [u, .5])
            hit = loaded.ray_intersect(mi.Ray3f(ray.o + ray.d, -ray.d))
            assert dr.all(hit.is_valid())
            dr.assert_allclose(weight, emitter.eval(hit) * (2. * np.pi * area),
                               atol=3.e-5, rtol=3.e-5)
    assert np.max(np.abs(radiances[0] - radiances[1])) > .005


def test_inactive_and_mapped_emission(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    mat, node = _source(scene)
    tree = mat.node_tree
    mapped = tree.nodes.new('ShaderNodeNormalMap')
    mapped.inputs['Color'].default_value = (.7, .4, 1., 1.)
    tree.links.new(mapped.outputs['Normal'], node.inputs['Normal'])
    with pytest.raises(exporter.export_context.ExportLoss) as loss:
        _export(exporter, tmp_path / 'mapped')
    assert loss.value.key == 'principled_layered_emission'
    node.inputs['Emission Strength'].default_value = 0.
    converter = _export(exporter, tmp_path / 'inactive')
    shape, = _nodes(converter, 'packed')
    assert 'emitter' not in shape
    assert converter.dict_to_scene().shapes()
