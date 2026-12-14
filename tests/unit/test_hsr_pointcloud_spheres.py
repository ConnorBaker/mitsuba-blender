"""Native ordinary point spheres through the CUDA ellipsoids shape."""

from pathlib import Path

import bpy
import numpy as np
import pytest

from test_hsr_pointcloud_guard import _pointcloud
from test_hsr_render_features import _export, _nodes


def _converter(exporter):
    return exporter.SceneConverter(render=True, fail_on_scene_loss=True,
                                   use_pointcloud_spheres=True)


def _matte():
    material = bpy.data.materials.new('Matte point')
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    diffuse = tree.nodes.new('ShaderNodeBsdfDiffuse')
    diffuse.inputs['Color'].default_value = (0.2, 0.4, 0.6, 1.)
    output = tree.nodes.new('ShaderNodeOutputMaterial')
    tree.links.new(diffuse.outputs['BSDF'], output.inputs['Surface'])
    return material


def test_static_point_spheres_and_xml(hsr_cuda_scene, tmp_path):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    cloud = _pointcloud(scene, 'POINTS')
    cloud.data.points[0].co = (2., 0., 0.)
    cloud.data.points[1].co = (4., 0., 0.)
    cloud.data.points[1].radius = 0.5
    cloud.location = (20., 0., 1.)
    cloud.scale = (-2., 2., 2.)
    cloud.data.materials.append(_matte())

    converter = _export(exporter, tmp_path, converter=_converter(exporter))
    entry, = _nodes(converter, 'ellipsoids')
    path = tmp_path / entry['filename']
    assert path.is_file()
    assert Path(entry['filename']).parts[0] == 'pointclouds'
    records = np.frombuffer(path.read_bytes().split(b'end_header\n', 1)[1],
                            dtype='<f4').reshape(2, 13)
    np.testing.assert_array_equal(records[:, :3], [[16., 0., 1.], [12., 0., 1.]])
    np.testing.assert_allclose(np.exp(records[:, 6:9]), [[.5, .5, .5], [1., 1., 1.]])
    np.testing.assert_array_equal(records[:, 9:], [[1., 0., 0., 0.], [1., 0., 0., 0.]])
    assert not converter.export_ctx.accepted_losses
    assert len(_nodes(converter, 'packed')) == 1

    def verify_render_scene(loaded):
        spheres, = [shape for shape in loaded.shapes() if shape.is_ellipsoids()]
        assert spheres.primitive_count() == 2
        for center_x, radius in [(16., .5), (12., 1.)]:
            for x_offset, normal_z in [(0., 1.), (.6, .8)]:
                x = center_x + radius * x_offset
                hit = loaded.ray_intersect(mi.Ray3f([x, 0., 5.], [0., 0., -1.]))
                assert dr.backend_v(type(hit.t)) == dr.JitBackend.CUDA
                assert hit.is_valid()[0]
                np.testing.assert_allclose(np.array(hit.p).ravel(),
                                           [x, 0., 1. + radius * normal_z], atol=2e-5)
                np.testing.assert_allclose(np.array(hit.n).ravel(),
                                           [x_offset, 0., normal_z], atol=2e-5)
                bsdf_value = hit.bsdf().eval(mi.BSDFContext(), hit, mi.Vector3f(0., 0., 1.))
                np.testing.assert_allclose(np.array(bsdf_value).ravel(),
                                           np.array([.2, .4, .6]) / np.pi, atol=2e-6)
        assert not loaded.ray_test(mi.Ray3f([14., 0., 5.], [0., 0., -1.]))[0]
        # Cycles point primitives report only the front root.
        assert not loaded.ray_test(mi.Ray3f([16., 0., 1.], [0., 0., -1.]))[0]

    with converter.bound_scene() as loaded:
        verify_render_scene(loaded)
    xml_path = tmp_path / 'scene.xml'
    converter.dict_to_xml(str(xml_path))
    assert entry['filename'] in xml_path.read_text()
    verify_render_scene(mi.load_file(str(xml_path)))


@pytest.mark.parametrize(('case', 'reason'), [
    ('gsplat', 'Gaussian splats'), ('scale', 'uniform scale'), ('motion', 'motion blur'),
    ('material', 'smooth Diffuse'), ('ray', 'all ray types'), ('tiny', 'precision range'),
    ('default', 'default Principled'), ('unresolved', 'radius is unresolved'),
    ('holdout', 'mattes and indirect-only'),
])
def test_reject_unsupported_point_semantics(hsr_cuda_scene, tmp_path, case, reason):
    exporter, scene = hsr_cuda_scene
    cloud = _pointcloud(scene, 'GAUSSIAN_SPLAT' if case == 'gsplat' else 'POINTS')
    if case not in {'default', 'material'}:
        cloud.data.materials.append(_matte())
    if case == 'scale':
        cloud.scale = (2., 1., 1.)
    elif case == 'motion':
        scene.render.use_motion_blur = True
    elif case == 'material':
        material = bpy.data.materials.new('Unsupported Principled')
        material.use_nodes = True
        cloud.data.materials.append(material)
    elif case == 'ray':
        cloud.visible_camera = False
    elif case == 'tiny':
        cloud.data.points[0].radius = 1e-7
    elif case == 'unresolved':
        cloud.location.x = 1e8
    elif case == 'holdout':
        cloud.is_holdout = True

    converter = _converter(exporter)
    with pytest.raises(exporter.export_context.ExportLoss, match=reason) as error:
        _export(exporter, tmp_path, converter=converter)
    assert error.value.key == 'pointcloud_omitted'
    assert not _nodes(converter, 'ellipsoids')
    assert not (tmp_path / 'pointclouds').exists()


def test_default_point_radius(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    data = _pointcloud(scene, 'POINTS').data
    data.attributes.remove(data.attributes['radius'])
    data.materials.append(_matte())
    converter = _export(exporter, tmp_path, converter=_converter(exporter))
    entry, = _nodes(converter, 'ellipsoids')
    path = tmp_path / entry['filename']
    records = np.frombuffer(path.read_bytes().split(b'end_header\n', 1)[1],
                            dtype='<f4').reshape(2, 13)
    np.testing.assert_allclose(np.exp(records[:, 6:9]), 0.01, atol=1e-7)


@pytest.mark.parametrize('material_override', [False, True])
def test_reject_external_material_before_openpbr_interior(hsr_cuda_scene, tmp_path,
                                                         material_override):
    exporter, scene = hsr_cuda_scene
    cloud = _pointcloud(scene, 'POINTS')
    material = _matte()
    mx_file = tmp_path / 'syrup.mtlx'
    mx_file.write_text("""<?xml version="1.0"?>
<materialx version="1.39">
  <open_pbr_surface name="syrup" type="surfaceshader">
    <input name="transmission_weight" type="float" value="1" />
    <input name="transmission_color" type="color3" value="0.83, 0.4, 0.04" />
    <input name="transmission_depth" type="float" value="2" />
  </open_pbr_surface>
  <surfacematerial name="solid" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="syrup" />
  </surfacematerial>
</materialx>
""")
    material.mitsuba.materialx_file = str(mx_file)
    material.mitsuba.materialx_units_per_meter = 100.
    if material_override:
        bpy.context.view_layer.material_override = material
    else:
        cloud.data.materials.append(material)

    converter = _converter(exporter)
    with pytest.raises(exporter.export_context.ExportLoss, match='MaterialX overrides') as error:
        _export(exporter, tmp_path, converter=converter)
    assert error.value.key == 'pointcloud_omitted'
    assert not _nodes(converter, 'ellipsoids', 'homogeneous')
    assert not converter.export_ctx.volume_materials
    assert not (tmp_path / 'pointclouds').exists()
