"""Texture Coordinate comparisons on evaluated Blender objects."""

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
import numpy as np
import pytest

from test_hsr_render_features import _export, _nodes
from test_hsr_surfaces import _surface
from test_hsr_placement import _field


def test_named_geometry_color_packed(hsr_cuda_scene, tmp_path):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    material, shader = _surface(scene)
    node = material.node_tree.nodes.new('ShaderNodeAttribute')
    node.attribute_name = 'wall.paint'
    material.node_tree.links.new(node.outputs['Color'], shader.inputs['Base Color'])
    mesh = bpy.data.meshes.new('Painted triangle')
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    mesh.materials.append(material)
    bpy.data.objects['Cube'].data = mesh
    plain = bpy.data.objects.new('Unpainted triangle', mesh.copy())
    scene.collection.objects.link(plain)
    plain.location.x = 2.

    rgba = np.array([[.1, .3, .6, .8], [.8, .2, .4, .7], [.25, .7, .2, .1]], dtype=np.float32)
    attribute = mesh.color_attributes.new(name='wall.paint', type='FLOAT_COLOR', domain='CORNER')
    attribute.data.foreach_set('color', rgba.ravel())

    converter = _export(exporter, tmp_path)
    key, = converter.export_ctx.named_color_attributes
    texture = mi.load_dict({'type': 'mesh_attribute', 'name': key})
    assert not converter.export_ctx.accepted_losses
    with converter.bound_scene() as loaded:
        for x, y in ((.2, .3), (.7, .1)):
            paint = loaded.ray_intersect(mi.Ray3f([x, y, 1.], [0., 0., -1.]))
            missing = loaded.ray_intersect(mi.Ray3f([2.+x, y, 1.], [0., 0., -1.]))
            assert bool(paint.is_valid()[0]) and bool(missing.is_valid()[0])
            expected = (1.-x-y)*rgba[0, :3] + x*rgba[1, :3] + y*rgba[2, :3]
            np.testing.assert_allclose(np.asarray(texture.eval_3(paint)).ravel(), expected, atol=1.e-7)
            np.testing.assert_array_equal(np.asarray(texture.eval_3(missing)).ravel(), [0., 0., 0.])


def _coordinate(scene, name):
    material, shader = _surface(scene)
    tree = material.node_tree
    coord = tree.nodes.new('ShaderNodeTexCoord')
    tree.links.new(coord.outputs[name], shader.inputs['Base Color'])
    return coord


@pytest.mark.parametrize('kind', ['PERSP', 'ORTHO'])
@pytest.mark.parametrize('fit', ['AUTO', 'HORIZONTAL', 'VERTICAL'])
@pytest.mark.parametrize('portrait', [True, False])
def test_window_matches_blender(hsr_cuda_scene, tmp_path, kind, fit, portrait):
    import drjit as dr
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    _coordinate(scene, 'Window')
    axis = Matrix.Rotation(.55, 4, 'X')
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=True)
    converter.export_ctx.axis_mat = axis
    render = scene.render
    render.resolution_percentage = 75
    render.resolution_x, render.resolution_y = (640, 960) if portrait else (960, 640)
    render.pixel_aspect_x, render.pixel_aspect_y = 1.125, 1.
    render.use_border = True
    render.use_crop_to_border = True
    render.border_min_x, render.border_max_y = .2, .8
    cam = scene.camera
    cam.data.type = kind
    cam.data.sensor_fit = fit
    cam.data.ortho_scale = 3.1
    cam.data.sensor_height = 25.
    cam.data.sensor_width = 37.
    cam.data.lens = 37.
    cam.data.shift_x, cam.data.shift_y = -.12, .25
    cam.location = (1., 2., 4.)
    cam.rotation_euler = (.2, -.5, .4)
    cam.scale = (2., 3., 4.)
    _export(exporter, tmp_path, converter=converter)
    field = mi.load_dict(_field(converter))
    assert not converter.export_ctx.accepted_losses
    with converter.bound_scene() as loaded:
        assert loaded.shapes()
        for point in ((.1, .2, -3.), (-.25, .46, -1.), (2., -.9, -2.), (-1., 2., 1.5)):
            p = cam.matrix_world.normalized() @ Vector(point)
            expected = world_to_camera_view(scene, cam, p)
            si = dr.zeros(mi.SurfaceInteraction3f)
            si.p = mi.Point3f(*tuple(axis @ p))
            actual = np.asarray(field.eval_3(si, True)).ravel()
            np.testing.assert_allclose(actual, (expected.x, expected.y, 0.), atol=3.e-6)


@pytest.mark.parametrize('channel', ['Normal', 'Reflection'])
def test_texco_normal_and_reflection(hsr_cuda_scene, tmp_path, channel):
    import drjit as dr
    import mitsuba as mi
    exporter, scene = hsr_cuda_scene
    coord = _coordinate(scene, channel)
    a = bpy.data.objects['Cube']
    a.scale = (1.25, .4, .7)
    a.rotation_euler = (.25, .5, 0.)
    if channel == 'Normal':
        b = a.copy()
        b.scale = (.75, 2., 1.)
        b.location.x = 3.
        scene.collection.objects.link(b)
        # The Object picker only applies to the Object socket.
        coord.object = b
    axis = Matrix.Rotation(.5, 4, 'X')
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=True)
    converter.export_ctx.axis_mat = axis
    _export(exporter, tmp_path, converter=converter)
    shapes = _nodes(converter, 'packed')
    assert len({s['bsdf']['id'] for s in shapes}) == len(shapes) == (2 if channel == 'Normal' else 1)
    with converter.bound_scene() as loaded:
        assert loaded.shapes()
        for shape in shapes:
            params = converter.export_ctx.data_get(shape['bsdf']['id'])['base_color']
            field = mi.load_dict(params)
            for side in (-1., 1.):
                # Geometric and smooth normals disagree on the incoming side.
                n = Vector((.8, 0., .6))
                incoming = Vector((.8, 0., -.6)) * side
                si = dr.zeros(mi.SurfaceInteraction3f)
                si.n = mi.Normal3f(0., 0., 1.)
                si.sh_frame = mi.Frame3f(mi.Normal3f(*n))
                si.wi = si.to_local(mi.Vector3f(*incoming))
                if channel == 'Normal':
                    ob = b if shape['to_world'].matrix[0, 3] > 1. else a
                    transform = (axis @ ob.matrix_world).to_3x3().transposed()
                    expected = (transform @ (-side * n)).normalized()
                else:
                    reflected = 2. * n.dot(incoming) * n - incoming
                    expected = axis.inverted().to_3x3() @ reflected
                actual = np.asarray(field.eval_3(si, True)).ravel()
                np.testing.assert_allclose(actual, tuple(expected), atol=2.e-6)


def test_window_rejects_ambiguous_projection(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    _coordinate(scene, 'Window')
    extra = scene.camera.copy()
    extra.location.x += 4.
    scene.collection.objects.link(extra)
    with pytest.raises(exporter.export_context.ExportLoss, match='one static placement'):
        _export(exporter, tmp_path, render=False)
    scene.camera.data.type = 'PANO'
    scene.camera.data.panorama_type = 'EQUIRECTANGULAR'
    with pytest.raises(exporter.export_context.ExportLoss, match='Window requires'):
        _export(exporter, tmp_path / 'panorama', render=True)
