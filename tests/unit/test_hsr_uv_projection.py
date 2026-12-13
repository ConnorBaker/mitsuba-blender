"""GPU checks for Box, Tube and Sphere image projections."""

import math

import bpy
from mathutils import Vector
import numpy as np
import pytest

from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


def _graph(exporter, scene, path, projection, blend=0.0):
    import mitsuba as mi

    mat, shader = _surface(scene)
    tree = mat.node_tree
    node = tree.nodes.new('ShaderNodeTexImage')
    node.projection = projection
    node.projection_blend = blend
    coords = tree.nodes.new('ShaderNodeTexCoord')
    tree.links.new(coords.outputs['Generated'], node.inputs['Vector'])
    tree.links.new(node.outputs['Color'], shader.inputs['Base Color'])

    image = bpy.data.images.new('Ramp', width=64, height=64, alpha=True, float_buffer=True)
    image.colorspace_settings.interop_id = 'data'
    pixels = np.ones((64, 64, 4), dtype='f4')
    pixels[:, :, 0] = (np.arange(64) + .5) / 64
    pixels[:, :, 1] = (np.arange(64)[:, None] + .5) / 64
    pixels[:, :, 2] = .25
    image.pixels.foreach_set(pixels.ravel())
    node.image = image
    obj = bpy.data.objects['Cube']
    obj.rotation_euler = (.43, -.5, .24)
    obj.scale = (2., 1., .8)
    obj.location.x = .25
    converter = _export(exporter, path)
    params = converter.scene_dict()['mat-Surface']['base_color']
    assert params['type'] == 'blender_projection'
    assert params['vector']['type'] == 'texture_coordinate'
    loaded = converter.dict_to_scene()
    filename = str(path / params['image']['filename'])
    field = mi.load_dict({**params, 'image': {**params['image'], 'filename': filename}})
    local = converter.export_ctx.axis_mat @ obj.matrix_world
    return field, loaded, local


@pytest.mark.parametrize('projection', ['BOX', 'TUBE', 'SPHERE'])
def test_projection_on_transformed_object(hsr_cuda_scene, tmp_path, projection):
    import mitsuba as mi

    field, loaded, local = _graph(*hsr_cuda_scene, tmp_path, projection)
    for axis in range(3):
        for sign in (1, -1):
            point = Vector((.25, -.5, .35))
            point[axis] = sign
            origin = point.copy()
            origin[axis] *= 2.
            direction = (local @ point - local @ origin).normalized()
            ray = mi.Ray3f(list(local @ origin), list(direction))
            si = loaded.ray_intersect(ray)
            assert bool(si.is_valid()[0])
            x, y, z = [(v + 1.) * .5 for v in point]
            if projection == 'BOX':
                u, v = ((y if sign > 0 else 1. - y, z),
                        (x if sign < 0 else 1. - x, z),
                        (y if sign < 0 else 1. - y, x))[axis]
            else:
                u = .5 - math.atan2(*point[:2]) / math.tau
                if projection == 'TUBE' and axis == 2:
                    # Bilinear filtering across the repeat seam.
                    v = .5
                elif projection == 'TUBE':
                    v = z
                else:
                    v = 1. - math.acos(point.z / point.length) / math.pi
            np.testing.assert_allclose(np.array(field.eval_3(si)).ravel(),
                                       [u, v, .25], atol=2.e-4)


@pytest.mark.parametrize('blend,normal,expected', [
    (0., [0., 1., 1.], [1., 0., 0.]),
    (.4, [8., 1., 1.], [1., 0., 0.]),
    (.5, [3., 2., .25], [.7, .3, 0.]),
    (.5, [2., 2., 2.], [1./3.] * 3),
    (1., [-1., 2., -3.], [1./6., 2./6., .5]),
])
def test_box_blend_consistent(hsr_cuda_scene, tmp_path, blend, normal, expected):
    import mitsuba as mi

    field, _, _ = _graph(*hsr_cuda_scene, tmp_path, 'BOX', blend)
    np.testing.assert_allclose(np.asarray(field._weights(mi.Vector3f(normal))).ravel(),
                               expected, atol=1.e-6)
