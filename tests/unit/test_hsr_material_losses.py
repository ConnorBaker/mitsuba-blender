"""Fail before a broken linked socket silently changes a comparison."""

import bpy
import pytest

from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


pytestmark = pytest.mark.usefixtures('unavailable_brick')


def _unsupported(scene):
    material, shader = _surface(scene)
    material.name = 'Broken, First'
    tree = material.node_tree
    node = tree.nodes.new('ShaderNodeTexBrick')
    tree.links.new(node.outputs['Color'], shader.inputs['Base Color'])
    return material, shader


@pytest.mark.parametrize('paired', [False, True])
@pytest.mark.parametrize('strict', [False, True])
def test_unresolved_input_requires_scoped_acceptance(hsr_cuda_scene, tmp_path,
                                                       monkeypatch, paired, strict):
    exporter, scene = hsr_cuda_scene
    mat, shader = _unsupported(scene)
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=True,
                                        use_cycles_surface=paired)
    ctx = converter.export_ctx
    ctx.strict = strict
    # Neither a wildcard nor an unrelated setting authorizes a shader loss.
    monkeypatch.setenv('MITSUBA_BLENDER_ALLOW_LOSS', 'all,*,material_fallback,world')
    with pytest.raises(exporter.export_context.ExportLoss) as failure:
        _export(exporter, tmp_path / 'guard', converter=converter)
    key = failure.value.key
    assert key.startswith(('material_fallback/' if strict else 'shader_input/') +
                          'Broken%2C%20First')
    assert 'TEX_BRICK' in str(failure.value)
    assert ctx.packed_file is None
    assert not ctx.accepted_losses

    monkeypatch.setenv('MITSUBA_BLENDER_ALLOW_LOSS', key)
    _export(exporter, tmp_path / 'accepted', converter=converter)
    assert ctx.accepted_losses == {key: 1}
    assert sum(f'[{key}]' in warning for warning in ctx.warnings) == 1
    bsdf = ctx.data_get('mat-' + mat.name)
    if strict:
        assert bsdf['bsdf']['reflectance']['value'] == [1, 0, .3]
    else:
        model = bsdf if paired else bsdf['bsdf']
        assert model['base_color']['value'] == pytest.approx(
            shader.inputs['Base Color'].default_value[:3])

    mat.name = 'Second'
    with pytest.raises(exporter.export_context.ExportLoss) as denied:
        _export(exporter, tmp_path / 'other', converter=converter)
    assert '/Second' in denied.value.key
    assert not ctx.accepted_losses


def test_normal_drop_is_independent_of_shader_fallback(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    texture = tree.nodes.new('ShaderNodeTexBrick')
    tree.links.new(texture.outputs['Color'], shader.inputs['Normal'])
    with pytest.raises(exporter.export_context.ExportLoss) as error:
        _export(exporter, tmp_path)
    assert error.value.key == 'normal_input'


def test_unlinked_and_inactive_branches_are_harmless(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    normal = tree.nodes.new('ShaderNodeNormalMap')
    tree.links.new(normal.outputs['Normal'], shader.inputs['Normal'])
    texture = tree.nodes.new('ShaderNodeTexBrick')
    tree.links.new(texture.outputs['Color'], shader.inputs['Coat Normal'])
    converter = _export(exporter, tmp_path)
    assert 'normalmap' not in converter.export_ctx.data_get('mat-Surface')
    assert not converter.export_ctx.warnings


def test_uniform_computed_color_on_scalar_socket(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    scene.mitsuba.use_cycles_surface = False
    tree = mat.node_tree
    bright = tree.nodes.new('ShaderNodeBrightContrast')
    bright.inputs['Color'].default_value = (.5, .5, .5, 1)
    tree.links.new(bright.outputs['Color'], shader.inputs['Specular IOR Level'])
    converter = _export(exporter, tmp_path)
    assert converter.export_ctx.data_get('mat-Surface')['bsdf']['specular'] == pytest.approx(.5)


def test_failing_override_needs_its_own_acceptance(hsr_cuda_scene, tmp_path, monkeypatch):
    exporter, scene = hsr_cuda_scene
    mat, _ = _unsupported(scene)
    bpy.context.view_layer.material_override = mat
    monkeypatch.setenv('MITSUBA_BLENDER_ALLOW_LOSS', 'material_fallback/Broken%2C%20First')
    with pytest.raises(exporter.export_context.ExportLoss) as failure:
        _export(exporter, tmp_path)
    assert failure.value.key == 'material_override_dropped'
