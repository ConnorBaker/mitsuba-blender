"""Guard HSR comparisons before exporting any plugins or mesh containers."""

import sys

import bpy
import pytest


@pytest.fixture
def setup(mi_addon, fresh_scene, monkeypatch):
    import mitsuba as mi
    mi.set_variant('cuda_ad_rgb')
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


@pytest.mark.parametrize('key', ['multiview', 'film_transparent_glass',
                                 'film_transparent'])
@pytest.mark.parametrize('render', [True, False])
def test_preflight(setup, key, render, tmp_path):
    exporter, scene = setup
    if key == 'multiview':
        scene.render.use_multiview = True
    elif key == 'film_transparent_glass':
        scene.render.film_transparent = scene.cycles.film_transparent_glass = True
    else:
        scene.render.engine = 'MITSUBA'
        scene.mitsuba.active_integrator = 'direct'
        scene.render.film_transparent = True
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
    scene.render.use_multiview = scene.render.film_transparent = True
    scene.cycles.film_transparent_glass = True
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=True)
    monkeypatch.setenv('MITSUBA_BLENDER_ALLOW_LOSS', 'multiview , motion_blur_dropped')
    with pytest.raises(exporter.export_context.ExportLoss) as error:
        converter.scene_to_dict(graph())
    assert error.value.key == 'film_transparent_glass'
    assert converter.export_ctx.accepted_losses == {'multiview': 1}
    assert '[multiview]' in converter.export_ctx.warnings[0]


def test_default_reports_before_conversion(setup, tmp_path):
    exporter, scene = setup
    scene.render.use_multiview = True
    converter = exporter.SceneConverter(render=True)
    converter.export_ctx.directory = str(tmp_path)
    converter.scene_to_dict(graph())
    converter.export_ctx.finalize_packed()
    assert '[multiview]' in converter.export_ctx.warnings[0]
    assert not converter.export_ctx.accepted_losses
    assert len(converter.export_ctx.scene_data) > 1


def test_empty_border_rejected_before_export(setup, tmp_path):
    exporter, scene = setup
    scene.render.use_border = True
    scene.render.border_min_x, scene.render.border_max_x = 0.4, 0.40001
    scene.render.resolution_x = 100
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=True)
    converter.export_ctx.directory = str(tmp_path)
    with pytest.raises(ValueError, match='border'):
        converter.scene_to_dict(graph())
    assert list(tmp_path.iterdir()) == []


def test_supported_settings_no_longer_warn(setup):
    exporter, scene = setup
    scene.render.use_crop_to_border = scene.render.use_border = True
    scene.render.use_motion_blur = scene.render.film_transparent = True
    scene.cycles.glossy_bounces = 2
    bpy.context.view_layer.material_override = bpy.data.materials.new('override')
    assert not list(exporter._scene_losses(graph()))
