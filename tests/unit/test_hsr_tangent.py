"""Blender maps on the two sides of a thin surface."""

import importlib

import pytest

from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


def _hit(side):
    import drjit as dr
    import mitsuba as mi
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.n = mi.Normal3f(0., 0., 1.)
    si.sh_frame = mi.Frame3f(si.n)
    si.dp_du = mi.Vector3f(1., 0., 0.)
    si.dp_dv = mi.Vector3f(0., 1., 0.)
    si.wi = mi.Vector3f(0., 0., side)
    return si


@pytest.mark.parametrize('convention', ['OPENGL', 'DIRECTX'])
@pytest.mark.parametrize('fallback', [False, True])
def test_tangent_base_and_coat(hsr_cuda_scene, mi_addon, monkeypatch, tmp_path,
                              convention, fallback):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    normal = tree.nodes.new('ShaderNodeNormalMap')
    normal.convention = convention
    normal.inputs['Color'].default_value = (.5, .8, .9, 1.)
    shader.inputs['Coat Weight'].default_value = .5
    tree.links.new(normal.outputs['Normal'], shader.inputs['Normal'])
    tree.links.new(normal.outputs['Normal'], shader.inputs['Coat Normal'])
    if fallback:
        fields = importlib.import_module(mi_addon + '.convert.export.materials.fields')
        available = fields.available
        monkeypatch.setattr(fields, 'available',
                            lambda key: key != 'blender_tangent' and available(key))
    bsdf = _export(exporter, tmp_path).export_ctx.data_get('mat-Surface')
    for key in ('normalmap', 'clearcoat_normalmap'):
        assert bsdf[key]['type'] == ('math' if fallback else 'blender_tangent')
        value = mi.load_dict(bsdf[key])
        for side in (-1., 1.):
            encoded = value.eval_3(_hit(side), True)
            y = side * (.6 if convention == 'OPENGL' else -.6)
            dr.assert_allclose(2. * encoded - 1., mi.Vector3f(0., y, .8), atol=2e-6)


@pytest.mark.parametrize('kind', ['bump', 'add'])
def test_nested_tangent_correction(hsr_cuda_scene, tmp_path, kind):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    normal = tree.nodes.new('ShaderNodeNormalMap')
    normal.inputs['Color'].default_value = (.8, .5, .9, 1.)
    if kind == 'bump':
        node = tree.nodes.new('ShaderNodeBump')
        tree.links.new(normal.outputs['Normal'], node.inputs['Normal'])
        position = tree.nodes.new('ShaderNodeNewGeometry')
        tree.links.new(position.outputs['Position'], node.inputs['Height'])
        node.inputs['Strength'].default_value = 0.
    else:
        node = tree.nodes.new('ShaderNodeVectorMath')
        node.operation = 'ADD'
        geometry = tree.nodes.new('ShaderNodeNewGeometry')
        tree.links.new(geometry.outputs['Normal'], node.inputs[0])
        tree.links.new(normal.outputs['Normal'], node.inputs[1])
    tree.links.new(node.outputs[0], shader.inputs['Normal'])
    bsdf = _export(exporter, tmp_path).export_ctx.data_get('mat-Surface')
    field = mi.load_dict(bsdf['normalmap'])
    for side in (-1., 1.):
        actual = 2. * field.eval_3(_hit(side), True) - 1.
        z = 1.8 if kind == 'add' else .8
        dr.assert_allclose(actual, dr.normalize(mi.Vector3f(.6 * side, 0., z)), atol=3e-6)
