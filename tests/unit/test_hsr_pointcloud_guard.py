"""Flag visible point clouds that the scene exporter cannot yet translate."""

import bpy
import pytest

from test_hsr_render_features import _export, _nodes


LOSS_KEY = 'pointcloud_omitted'
RAY_FLAGS = ('visible_camera', 'visible_diffuse', 'visible_glossy',
             'visible_transmission', 'visible_shadow', 'visible_volume_scatter', 'visible_raycast')


def _pointcloud(scene, kind, *, count=2):
    data = bpy.data.pointclouds.new('Cloud')
    data.resize(count)
    data.type = kind
    for index, point in enumerate(data.points):
        point.co = (4., 0., float(index))
        point.radius = 0.25
    obj = bpy.data.objects.new('Cloud', data)
    scene.collection.objects.link(obj)
    return obj


@pytest.mark.parametrize('kind', ['POINTS', 'GAUSSIAN_SPLAT'])
@pytest.mark.parametrize('render', [True, False])
def test_reject_visible_cloud_in_mesh_scene(hsr_cuda_scene, tmp_path, kind, render):
    exporter, scene = hsr_cuda_scene
    cloud = _pointcloud(scene, kind)
    parent = bpy.data.objects.new('Harmless parent', None)
    scene.collection.objects.link(parent)
    cloud.parent = parent

    converter = exporter.SceneConverter(render=render, fail_on_scene_loss=True)
    with pytest.raises(exporter.export_context.ExportLoss, match='Point cloud "Cloud"') as error:
        _export(exporter, tmp_path, converter=converter)
    assert error.value.key == LOSS_KEY
    assert not converter.export_ctx.accepted_losses
    assert not _nodes(converter, 'packed', 'ellipsoids', 'linearcurve')


@pytest.mark.parametrize('reason', ['object', 'collection', 'excluded', 'empty', 'all_rays'])
def test_do_not_refuse_hidden_or_empty_cloud(hsr_cuda_scene, tmp_path, reason):
    exporter, scene = hsr_cuda_scene
    cloud = _pointcloud(scene, 'POINTS', count=0 if reason == 'empty' else 2)
    if reason == 'object':
        cloud.hide_render = True
    elif reason in {'collection', 'excluded'}:
        collection = bpy.data.collections.new('Unrendered')
        scene.collection.children.link(collection)
        collection.objects.link(cloud)
        scene.collection.objects.unlink(cloud)
        if reason == 'collection':
            collection.hide_render = True
        else:
            bpy.context.view_layer.layer_collection.children[collection.name].exclude = True
    elif reason == 'all_rays':
        for flag in RAY_FLAGS:
            setattr(cloud, flag, False)

    converter = _export(exporter, tmp_path)
    assert len(_nodes(converter, 'packed')) == 1
    assert not converter.export_ctx.accepted_losses
    assert not any(LOSS_KEY in line for line in converter.export_ctx.warnings)


def test_shadow_only_cloud_still_contributes(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    cloud = _pointcloud(scene, 'POINTS')
    for flag in RAY_FLAGS:
        setattr(cloud, flag, flag == 'visible_shadow')

    with pytest.raises(exporter.export_context.ExportLoss) as error:
        _export(exporter, tmp_path)
    assert error.value.key == LOSS_KEY


@pytest.mark.parametrize('accept', [True, False])
def test_explicit_loss_or_relaxed_ui_retains_mesh(hsr_cuda_scene, tmp_path, monkeypatch, accept):
    exporter, scene = hsr_cuda_scene
    _pointcloud(scene, 'GAUSSIAN_SPLAT')
    if accept:
        monkeypatch.setenv('MITSUBA_BLENDER_ALLOW_LOSS', LOSS_KEY)
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=accept)
    _export(exporter, tmp_path, converter=converter)

    assert len(_nodes(converter, 'packed')) == 1
    assert converter.export_ctx.accepted_losses == ({LOSS_KEY: 1} if accept else {})
    assert any(f'[{LOSS_KEY}]' in line for line in converter.export_ctx.warnings)
