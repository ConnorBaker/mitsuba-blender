"""Generic Principled uses the native model with spatial Fresnel controls."""

import importlib

import bpy
import numpy as np
import pytest

from test_hsr_render_features import _export, _f12
from test_hsr_surfaces import _surface


def _native(scene):
    material, shader = _surface(scene)
    scene.mitsuba.use_cycles_surface = False
    tree = material.node_tree
    position = tree.nodes.new('ShaderNodeNewGeometry')
    component = tree.nodes.new('ShaderNodeSeparateXYZ')
    tree.links.new(position.outputs['Position'], component.inputs['Vector'])
    return tree, shader, position.outputs['Position'], component.outputs['X']


def _hit(x):
    import drjit as dr
    import mitsuba as mi

    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(si.n)
    si.wi = mi.Vector3f(0, 0, 1)
    si.p = mi.Point3f(x, .35, .65)
    return si


@pytest.mark.parametrize('render', [True, False])
@pytest.mark.parametrize('level', ['value', 'vector', 'color'])
def test_spatial_ior_level(hsr_cuda_scene, tmp_path, render, level):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    tree, shader, position, x = _native(scene)
    source = x
    if level == 'vector':
        source = position
    if level == 'color':
        comb = tree.nodes.new('ShaderNodeCombineColor')
        comb.mode = 'RGB'
        tree.links.new(x, comb.inputs[0])
        comb.inputs[1].default_value = .2
        comb.inputs[2].default_value = .4
        source = comb.outputs[0]
    shader.inputs['IOR'].default_value = 1.45
    tree.links.new(source, shader.inputs['Specular IOR Level'])
    converter = _export(exporter, tmp_path, render=render)
    ctx = converter.export_ctx
    surface = ctx.data_get('mat-Surface')['bsdf']
    assert surface['type'] == 'principled'
    assert not ctx.accepted_losses
    bsdf = mi.load_dict(surface)
    field = mi.load_dict(surface['specular'])
    for value in (.15, .8):
        si = _hit(value)
        strength = value
        if level == 'vector':
            strength = (value + .35 + .65) / 3.
        if level == 'color':
            strength = mi.luminance(mi.Color3f(value, .2, .4))
        f0 = ((1.45 - 1.) / (1.45 + 1.))**2 * 2. * strength
        dr.assert_allclose(field.eval_1(si, True), f0 / .08, atol=2e-6)
        dr.assert_allclose(bsdf.eval_features(si).specular_reflectance, f0, atol=2e-6)
    with converter.bound_scene() as loaded:
        assert loaded.shapes()


@pytest.mark.parametrize('transmission', [0., 1.])
def test_spatial_ior(hsr_cuda_scene, tmp_path, transmission):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    tree, shader, _, x = _native(scene)
    add = tree.nodes.new('ShaderNodeMath')
    add.operation = 'ADD'
    tree.links.new(x, add.inputs[0])
    add.inputs[1].default_value = 1.
    tree.links.new(add.outputs[0], shader.inputs['IOR'])
    shader.inputs['Transmission Weight'].default_value = transmission
    converter = _export(exporter, tmp_path)
    surface = converter.export_ctx.data_get('mat-Surface')
    if not transmission:
        surface = surface['bsdf']
    assert ('eta' in surface) == bool(transmission)
    assert ('specular' in surface) != bool(transmission)
    bsdf = mi.load_dict(surface)
    for value in (.2, .8):
        expected = (value / (2. + value))**2
        dr.assert_allclose(bsdf.eval_features(_hit(value)).specular_reflectance,
                           expected, atol=2e-6)


def test_spatial_gloss_and_tint(hsr_cuda_scene, tmp_path):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    tree, shader, position, x = _native(scene)
    shader.inputs['Coat Weight'].default_value = .5
    tree.links.new(x, shader.inputs['Coat Roughness'])
    tree.links.new(position, shader.inputs['Specular Tint'])
    converter = _export(exporter, tmp_path)
    surface = converter.export_ctx.data_get('mat-Surface')['bsdf']
    for value in (.2, .8):
        si = _hit(value)
        dr.assert_allclose(mi.load_dict(surface['clearcoat_gloss']).eval_1(si, True),
                           1. - value, atol=2e-6)
        dr.assert_allclose(mi.load_dict(surface['spec_tint']).eval_1(si, True),
                           1. - min(value, .35), atol=2e-6)


def test_image_controls_f12(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    tree, shader, _, _ = _native(scene)
    image = bpy.data.images.new('Spatial level', width=8, height=8, alpha=True, float_buffer=True)
    image.colorspace_settings.interop_id = 'data'
    pixels = np.ones((8, 8, 4), np.float32)
    pixels[:, :4, :3] = .2
    image.pixels.foreach_set(pixels.ravel())
    node = tree.nodes.new('ShaderNodeTexImage')
    node.image = image
    tree.links.new(node.outputs['Color'], shader.inputs['Specular IOR Level'])
    converter = _export(exporter, tmp_path)
    surface = converter.export_ctx.data_get('mat-Surface')['bsdf']
    assert surface['specular']['in0']['expr'] == 'luminance(in[0])'
    assert len(list((tmp_path / 'textures').iterdir())) == 1
    result = _f12(scene, tmp_path / 'level.exr')
    assert np.isfinite(result).all() and result.max() > 0.


def test_legacy_plugin_is_guarded(hsr_cuda_scene, mi_addon, tmp_path, monkeypatch):
    exporter, scene = hsr_cuda_scene
    tree, shader, _, x = _native(scene)
    tree.links.new(x, shader.inputs['Specular IOR Level'])
    module = importlib.import_module(mi_addon + '.convert.export.materials.principled')
    monkeypatch.setattr(module, '_native_ior_fields', lambda variant: False)
    with pytest.raises(exporter.export_context.ExportLoss) as failure:
        _export(exporter, tmp_path)
    assert failure.value.key == 'scalar_texture_average'


def test_independent_transmission_and_reflection_are_guarded(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    tree, shader, _, x = _native(scene)
    shader.inputs['Transmission Weight'].default_value = .5
    tree.links.new(x, shader.inputs['Specular IOR Level'])
    with pytest.raises(exporter.export_context.ExportLoss) as failure:
        _export(exporter, tmp_path)
    assert failure.value.key == 'principled_specular_transmission'
