"""Paired Blender Principled fields. These bypass native Principled."""

import numpy as np
import pytest

from test_hsr_principled_fields import _hit
from test_hsr_render_features import _export, _f12
from test_hsr_surfaces import _surface


def _mapped(scene):
    mat, shader = _surface(scene)
    tree = mat.node_tree
    geom = tree.nodes.new('ShaderNodeNewGeometry')
    separate = tree.nodes.new('ShaderNodeSeparateXYZ')
    tree.links.new(geom.outputs['Position'], separate.inputs['Vector'])
    x = separate.outputs['X']
    add = tree.nodes.new('ShaderNodeMath')
    add.operation = 'ADD'
    tree.links.new(x, add.inputs[0])
    add.inputs[1].default_value = 1.5
    tree.links.new(add.outputs[0], shader.inputs['IOR'])
    return tree, shader, x


@pytest.mark.parametrize('render', [True, False])
@pytest.mark.parametrize('transmission', [0., 1.])
def test_paired_ior_field(hsr_cuda_scene, tmp_path, render, transmission):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    tree, shader, x = _mapped(scene)
    shader.inputs['Transmission Weight'].default_value = transmission
    tree.links.new(x, shader.inputs['Specular IOR Level'])
    surface = _export(exporter, tmp_path, render=render).export_ctx.data_get('mat-Surface')
    assert surface['type'] == 'blender_principled'
    assert isinstance(surface['eta'], dict) and isinstance(surface['spec_ior_level'], dict)
    bsdf = mi.load_dict(surface)
    for position in (-2., -.5, 0., .25):
        a = bsdf.fetch_attributes(_hit(position), True)
        dr.assert_allclose(a.eta, max(1e-5, 1.5 + position), atol=1e-6)
        dr.assert_allclose(a.spec_ior_level, max(0., position), atol=1e-6)


def test_color_and_scalar_bounds(hsr_cuda_scene, tmp_path):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    tree, shader, x = _mapped(scene)
    for socket in ('Metallic', 'Transmission Weight', 'Coat Weight', 'Sheen Weight',
                   'Coat IOR', 'Diffuse Roughness', 'Sheen Roughness'):
        tree.links.new(x, shader.inputs[socket])
    shader.inputs['Base Color'].default_value = (4., .25, 2., 1.)
    surface = _export(exporter, tmp_path).export_ctx.data_get('mat-Surface')
    bsdf = mi.load_dict(surface)
    for position in (-.25, .75, 2.):
        a = bsdf.fetch_attributes(_hit(position), True)
        dr.assert_allclose(a.base_color, mi.Color3f(4., .25, 2.))
        dr.assert_allclose(a.metal_color, mi.Color3f(1., .25, 1.))
        dr.assert_allclose(a.glass_tint, mi.Color3f(1., .5, 1.))
        for value in (a.metallic, a.transmission, a.diffuse_roughness, a.sheen_roughness):
            dr.assert_allclose(value, min(1., max(0., position)))
        dr.assert_allclose(a.sheen, max(0., position))
        dr.assert_allclose(a.clearcoat, max(0., position))
        dr.assert_allclose(a.clearcoat_ior, max(1., position))


def test_legacy_guard(hsr_cuda_scene, tmp_path, monkeypatch):
    from mitsuba.python.ad.bsdfs.blender_principled import BlenderPrincipledBSDF
    exporter, scene = hsr_cuda_scene
    _mapped(scene)
    monkeypatch.delattr(BlenderPrincipledBSDF, 'supports_ior_fields')
    with pytest.raises(exporter.export_context.ExportLoss) as error:
        _export(exporter, tmp_path)
    assert error.value.key == 'material_fallback/Surface'
    assert 'spatially varying Principled IOR' in str(error.value)


def test_ior_f12(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    _, shader, _ = _mapped(scene)
    shader.inputs['Transmission Weight'].default_value = .25
    _export(exporter, tmp_path)
    result = _f12(scene, tmp_path / 'paired-ior.exr')
    assert np.isfinite(result).all() and result.max() > 0.
