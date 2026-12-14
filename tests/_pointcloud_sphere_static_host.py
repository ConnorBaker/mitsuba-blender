"""Exercise strict point-cloud export against Blender RNA without loading geometry."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import bpy

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), os.environ['MI_SITE_PACKAGES']]
import mitsuba as mi
import numpy as np

from mitsuba_blender.convert.export import pointcloud
from mitsuba_blender.io.exporter import SceneConverter
from mitsuba_blender.io.exporter.export_context import ExportLoss


def convert(path, *, spheres=True):
    converter = SceneConverter(render=True, fail_on_scene_loss=True,
                               use_pointcloud_spheres=spheres, use_cycles_surface=False)
    converter.set_path(str(path / 'scene.xml'))
    bpy.context.view_layer.update()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
    return converter


def refuses(path, fragment, *, key='pointcloud_omitted', spheres=True):
    try:
        convert(path, spheres=spheres)
    except ExportLoss as error:
        assert error.key == key and fragment in str(error), str(error)
    else:
        raise AssertionError(fragment)


class MaterialSettings(bpy.types.PropertyGroup):
    materialx_file: bpy.props.StringProperty()


mi.set_variant('scalar_rgb')
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.render.use_motion_blur = False
bpy.data.objects.remove(scene.objects['Cube'], do_unlink=True)
bpy.data.objects.remove(scene.objects['Light'], do_unlink=True)
data = bpy.data.pointclouds.new('Explicit diffuse')
data.resize(2)
data.points[0].co = (2, 0, 0)
data.points[1].co = (4, 0, 0)
data.points[0].radius = .25
data.points[1].radius = .5
cloud = bpy.data.objects.new('Explicit diffuse', data)
scene.collection.objects.link(cloud)
cloud.location = (20., 0., 1.)
cloud.scale = (-2., 2., 2.)

diffuse = bpy.data.materials.new('Diffuse point material')
diffuse.use_nodes = True
tree = diffuse.node_tree
tree.nodes.clear()
surface = tree.nodes.new('ShaderNodeBsdfDiffuse')
surface.inputs['Color'].default_value = (.2, .4, .6, 1.)
output = tree.nodes.new('ShaderNodeOutputMaterial')
tree.links.new(surface.outputs['BSDF'], output.inputs['Surface'])

with TemporaryDirectory() as directory:
    path = Path(directory)
    refuses(path, 'static sphere exporter is disabled', spheres=False)
    refuses(path, 'requires the CUDA RGB')
    with patch.object(pointcloud, '_require_cuda_spheres'):
        refuses(path, 'default Principled')
        data.materials.append(diffuse)
        surface.inputs['Roughness'].default_value = .25
        refuses(path, 'smooth Diffuse')
        surface.inputs['Roughness'].default_value = 0.
        data.type = 'GAUSSIAN_SPLAT'
        refuses(path, 'Gaussian splats')
        data.type = 'POINTS'
        scene.render.use_motion_blur = True
        refuses(path, 'motion blur')
        scene.render.use_motion_blur = False
        cloud.location.x = 1e8
        refuses(path, 'radius is unresolved')
        cloud.location.x = 20.
        cloud.is_holdout = True
        refuses(path, 'mattes and indirect-only')
        cloud.is_holdout = False
        cloud.visible_camera = False
        refuses(path, 'all ray types')
        cloud.visible_camera = True

        bpy.utils.register_class(MaterialSettings)
        bpy.types.Material.mitsuba = bpy.props.PointerProperty(type=MaterialSettings)
        diffuse.mitsuba.materialx_file = 'outside.mtlx'
        refuses(path, 'MaterialX overrides')
        bpy.context.view_layer.material_override = diffuse
        data.materials.clear()
        refuses(path, 'MaterialX overrides')
        bpy.context.view_layer.material_override = None
        diffuse.mitsuba.materialx_file = ''
        data.materials.append(diffuse)

        cloud.hide_render = True
        omitted = convert(path)
        assert not omitted.export_ctx.accepted_losses
        assert not any(isinstance(item, dict) and item.get('type') == 'ellipsoids'
                       for item in omitted.export_ctx.scene_data.values())
        assert not (path / 'pointclouds').exists()
        cloud.hide_render = False
        converter = convert(path)
        ctx = converter.export_ctx
        entry, = (item for item in ctx.scene_data.values() if isinstance(item, dict) and item.get('type') == 'ellipsoids')
        assert not ctx.accepted_losses
        assert entry['extent'] == 1.
        bsdf = ctx.data_get(entry['bsdf']['id'])
        if bsdf['type'] == 'twosided':
            bsdf = bsdf['bsdf']
        assert bsdf['type'] == 'diffuse', bsdf
        np.testing.assert_allclose(bsdf['reflectance']['value'], [.2, .4, .6], atol=1e-6)
        payload = (path / entry['filename']).read_bytes().split(b'end_header\n', 1)[1]
        records = np.frombuffer(payload, dtype='<f4').reshape(2, 13)
        np.testing.assert_array_equal(records[:, :3], [[16., 0., 1.], [12., 0., 1.]])
        np.testing.assert_allclose(np.exp(records[:, 6:9]), [[.5, .5, .5], [1., 1., 1.]])
        np.testing.assert_array_equal(records[:, 9:], [[1., 0., 0., 0.], [1., 0., 0., 0.]])
        converter.dict_to_xml(str(path / 'scene.xml'))
        assert entry['filename'] in (path / 'scene.xml').read_text()

        # The evaluated occurrence contributes its placement transform.
        cloud_prototype = bpy.data.collections.new('Point prototype')
        cloud_prototype.objects.link(cloud)
        scene.collection.objects.unlink(cloud)
        instance = bpy.data.objects.new('Point placement', None)
        instance.instance_type = 'COLLECTION'
        instance.instance_collection = cloud_prototype
        instance.location.x = 100.
        scene.collection.objects.link(instance)
        placed = convert(path).export_ctx
        placed_entry, = (item for item in placed.scene_data.values()
                         if isinstance(item, dict) and item.get('type') == 'ellipsoids')
        payload = (path / placed_entry['filename']).read_bytes().split(b'end_header\n', 1)[1]
        centers = np.frombuffer(payload, dtype='<f4').reshape(2, 13)[:, :3]
        np.testing.assert_array_equal(centers, [[116., 0., 1.], [112., 0., 1.]])
        instance.visible_camera = False
        refuses(path, 'all ray types')
        instance.visible_camera = True

        # An evaluated light occurrence still reaches the strict emitter policy.
        prototype = bpy.data.collections.new('Emitter prototype')
        light = bpy.data.lights.new('Area emitter', 'AREA')
        light.energy = 20.
        source = bpy.data.objects.new('Area emitter', light)
        source.visible_camera = True
        prototype.objects.link(source)
        placement = bpy.data.objects.new('Camera-hidden placement', None)
        placement.instance_type = 'COLLECTION'
        placement.instance_collection = prototype
        scene.collection.objects.link(placement)
        placement.visible_camera = False
        refuses(path, 'hidden from camera rays', key='emitter_camera_visibility')
        del bpy.types.Material.mitsuba
        bpy.utils.unregister_class(MaterialSettings)

print('POINTCLOUD_STATIC_SPHERE_HOST_PASSED', flush=True)
