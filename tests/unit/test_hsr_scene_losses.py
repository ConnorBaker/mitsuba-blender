"""Guard HSR comparisons before exporting any plugins or mesh containers."""

import sys

import bpy
import pytest


@pytest.fixture
def setup(mi_addon, fresh_scene, monkeypatch):
    monkeypatch.delenv('MITSUBA_BLENDER_ALLOW_LOSS', raising=False)
    scene = fresh_scene
    scene.render.engine = 'CYCLES'
    scene.render.use_motion_blur = False
    scene.render.use_border = False
    scene.render.film_transparent = False
    scene.cycles.max_bounces = 4
    for name in ('diffuse_bounces', 'glossy_bounces', 'transmission_bounces'):
        setattr(scene.cycles, name, 4)
    return sys.modules[mi_addon].io.exporter, scene


def graph():
    bpy.context.view_layer.update()
    return bpy.context.evaluated_depsgraph_get()


@pytest.mark.parametrize('flag,key', [
    ('use_motion_blur', 'motion_blur_dropped'),
    ('use_border', 'render_border'),
    ('film_transparent', 'film_transparent'),
    ('material_override', 'material_override_dropped'),
    ('diffuse_bounces', 'per_lobe_bounces'),
    ('glossy_bounces', 'per_lobe_bounces'),
    ('transmission_bounces', 'per_lobe_bounces'),
])
@pytest.mark.parametrize('render', [True, False])
def test_preflight(setup, flag, key, render, tmp_path):
    exporter, scene = setup
    if flag == 'material_override':
        bpy.context.view_layer.material_override = bpy.data.materials.new('override')
    elif flag.endswith('bounces'):
        setattr(scene.cycles, flag, 3)
    else:
        setattr(scene.render, flag, True)
    converter = exporter.SceneConverter(render=render, fail_on_scene_loss=True)
    ctx = converter.export_ctx
    ctx.directory = str(tmp_path)
    ctx.strict = False
    with pytest.raises(exporter.export_context.ExportLoss) as error:
        converter.scene_to_dict(graph())
    assert error.value.key == key
    assert f'ALLOW_LOSS={key}' in str(error.value)
    assert not ctx.accepted_losses
    assert dict(ctx.scene_data) == {'type': 'scene'}
    assert list(tmp_path.iterdir()) == []


def test_allowing_one_change_does_not_allow_the_next(setup, monkeypatch):
    exporter, scene = setup
    scene.render.use_border = scene.render.film_transparent = True
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=True)
    monkeypatch.setenv('MITSUBA_BLENDER_ALLOW_LOSS', 'render_border , motion_blur_dropped')
    with pytest.raises(exporter.export_context.ExportLoss) as error:
        converter.scene_to_dict(graph())
    assert error.value.key == 'film_transparent'
    assert converter.export_ctx.accepted_losses == {'render_border': 1}
    assert '[render_border]' in converter.export_ctx.warnings[0]


def test_default_reports_before_conversion(setup, tmp_path):
    exporter, scene = setup
    scene.render.film_transparent = True
    converter = exporter.SceneConverter(render=True)
    converter.export_ctx.directory = str(tmp_path)
    converter.scene_to_dict(graph())
    converter.export_ctx.finalize_packed()
    assert '[film_transparent]' in converter.export_ctx.warnings[0]
    assert not converter.export_ctx.accepted_losses
    assert len(converter.export_ctx.scene_data) > 1


def test_nonbinding_budget_and_disabled_border(setup):
    exporter, scene = setup
    scene.render.use_crop_to_border = True
    scene.cycles.glossy_bounces = 6
    assert not list(exporter._scene_losses(graph()))
    scene.cycles.glossy_bounces = 2
    scene.render.engine = 'MITSUBA'
    assert not list(exporter._scene_losses(graph()))
