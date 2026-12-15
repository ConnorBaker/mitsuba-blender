"""Use the factory-loaded Blender scene to check MaterialX interiors."""

import bpy
import numpy as np
import pytest

from test_hsr_media import fog, _export, _one
from test_hsr_render_features import _f12


def _solid(fog, tmp_path, *, units=100., subsurface=False):
    import MaterialX as mx

    _, _, compat, cube = fog
    material = bpy.data.materials.new('Absorbing glass')
    compat.ensure_node_tree(material)
    cube.data.materials.append(material)
    doc = mx.createDocument()
    shader = doc.addNode('open_pbr_surface', 'Glass', 'surfaceshader')
    doc.addMaterialNode('Block', shader)
    if subsurface:
        shader.setInputValue('subsurface_weight', 1.)
        shader.setInputValue('subsurface_radius', 4.)
        shader.setInputValue('subsurface_radius_scale', mx.Color3(.25, .5, 1.))
        shader.setInputValue('subsurface_color', mx.Color3(0., 0., 0.))
    else:
        shader.setInputValue('transmission_weight', 1.)
        shader.setInputValue('transmission_depth', 2.)
        shader.setInputValue('transmission_color', mx.Color3(.25, .5, .8), 'color3')
    shader.setInputValue('specular_ior', 1.)
    shader.setInputValue('specular_roughness', 0.)
    path = tmp_path / 'solid.mtlx'
    mx.writeToXmlFile(doc, str(path))
    settings = material.mitsuba
    settings.materialx_file = str(path)
    settings.materialx_units_per_meter = units
    return material


@pytest.mark.parametrize('inside', [False, True])
def test_materialx_slab(fog, tmp_path, inside):
    import drjit as dr
    import mitsuba as mi

    _, scene, _, _ = fog
    _solid(fog, tmp_path)
    if inside:
        scene.camera.location.z = 0.
    scene.camera.data.mitsuba.samplers.independent.sample_count = 64
    converter = _export(fog, tmp_path)
    assert mi.variant() == 'cuda_ad_rgb' and dr.backend_v(mi.Float) == dr.JitBackend.CUDA
    assert _one(converter, 'open_pbr_surface')['transmission_color'] == 1.
    assert _one(converter, 'homogeneous')['albedo'] == 0.
    assert ('medium' in _one(converter, 'orthographic')) == inside
    assert 'interior' in _one(converter, 'packed')
    distance = 1. - scene.camera.data.clip_start if inside else 2.
    target = np.power([.25, .5, .8], distance / 2.)
    image = np.asarray(mi.render(converter.dict_to_scene(), spp=64, seed=641))
    np.testing.assert_allclose(image[..., :3].mean((0, 1)), target, atol=.022)
    if not inside:
        image = _f12(scene, tmp_path / 'slab.exr')
        np.testing.assert_allclose(image[..., :3].mean((0, 1)), target, atol=.022)


def test_materialx_activates_volume_integrator(fog, tmp_path):
    _solid(fog, tmp_path)
    converter = _export(fog, tmp_path, cycles=True)
    assert _one(converter, 'volpath')['cycles_lobe_limits']
    assert 'interior' in _one(converter, 'packed')


def test_subsurface_finite_slab(fog, tmp_path):
    """Black observed color gives a pure absorber at a matched boundary."""
    import mitsuba as mi

    exporter, scene, _, _ = fog
    material = _solid(fog, tmp_path, subsurface=True)
    with pytest.raises(exporter.export_context.ExportLoss, match='subsurface_model'):
        _export(fog, tmp_path / 'no-opt-in')
    material.mitsuba.use_openpbr_subsurface = True
    converter = _export(fog, tmp_path / 'subsurface')
    assert _one(converter, 'open_pbr_surface')['transmission_color'] == 1.
    assert _one(converter, 'homogeneous')['albedo'] == 0.
    assert scene.mitsuba.variant == mi.variant() == 'cuda_ad_rgb'
    direct = np.asarray(mi.render(converter.dict_to_scene(), spp=64, seed=414))
    # Two scene units of travel, mean free paths [1, 2, 4].
    np.testing.assert_allclose(direct[..., :3].mean((0, 1)), np.exp([-2., -1., -.5]), atol=.022)
    bpy.context.view_layer.use_volumes = False
    with pytest.raises(exporter.export_context.ExportLoss, match='materialx_volume_disabled'):
        _export(fog, tmp_path / 'no-volumes')


@pytest.mark.parametrize('case,reason', [
    ('missing_units', 'scene_units_per_meter'), ('open', 'closed'),
    ('overlap', 'overlap'), ('two_media', 'conflicts with the Blender Volume'),
    ('world', 'MaterialX interior and world volume'),
])
def test_materialx_boundary_requirements(fog, tmp_path, case, reason):
    import bmesh

    _, scene, compat, cube = fog
    material = _solid(fog, tmp_path, units=0. if case == 'missing_units' else 100.)
    if case == 'two_media':
        tree = material.node_tree
        absorption = tree.nodes.new('ShaderNodeVolumeAbsorption')
        tree.links.new(absorption.outputs[0], tree.nodes['Material Output'].inputs['Volume'])
    elif case == 'world':
        tree = compat.ensure_node_tree(scene.world)
        scatter = tree.nodes.new('ShaderNodeVolumeScatter')
        scatter.inputs['Density'].default_value = .125
        tree.links.new(scatter.outputs[0], tree.get_output_node('CYCLES').inputs['Volume'])
    elif case == 'overlap':
        other = cube.copy()
        scene.collection.objects.link(other)
        other.location.x += .5
    elif case == 'open':
        mesh = bmesh.new()
        mesh.from_mesh(cube.data)
        mesh.faces.ensure_lookup_table()
        mesh.faces.remove(mesh.faces[0])
        mesh.to_mesh(cube.data)
        mesh.free()
    with pytest.raises(Exception, match=reason):
        _export(fog, tmp_path, cycles=True)


@pytest.mark.parametrize('use_look', [False, True])
def test_spectral_slab_xml(fog, tmp_path, use_look):
    """Write in the Blender RGB variant. Trace the resulting XML at four wavelengths."""
    import drjit as dr
    import mitsuba as mi

    exporter, scene, _, _ = fog
    material = _solid(fog, tmp_path)
    if use_look:
        import MaterialX as mx

        settings = material.mitsuba
        doc = mx.createDocument()
        mx.readFromXmlFile(doc, settings.materialx_file)
        doc.addLook('Clear').addMaterialAssign('Volume', 'Block').setGeom('/Asset/Block')
        mx.writeToXmlFile(doc, settings.materialx_file)
        settings.materialx_geometry = '/Asset/Block'
        settings.materialx_look = 'Clear'
    scene.render.engine = 'MITSUBA'
    scene.mitsuba.use_cycles_path = False
    scene.mitsuba.active_integrator = 'volpath'
    converter = exporter.SceneConverter(render=True, fail_on_scene_loss=True,
                                        reconstruct_rgb_spectra=True)
    xml = tmp_path / 'spectral.xml'
    converter.set_path(str(xml))
    bpy.context.view_layer.update()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
    assert _one(converter, 'open_pbr_surface')['transmission_color'] == 1.
    assert _one(converter, 'homogeneous')['sigma_t']['type'] == 'constvolume'
    converter.dict_to_xml(str(xml))
    original = mi.variant()
    try:
        mi.set_variant('cuda_ad_spectral')
        assert dr.backend_v(mi.Float) == dr.JitBackend.CUDA
        loaded = mi.load_file(str(xml))
        sensor, = loaded.sensors()
        count = 1 << 16
        axis = dr.full(mi.Float, .5, count)
        ray, _ = sensor.sample_ray(0., .5, mi.Point2f(axis, .5), [.5, .5])
        ray.wavelengths = mi.Spectrum(433., 511., 559., 630.)
        assert dr.all(loaded.ray_test(ray))

        def measure(origin):
            view = mi.Ray3f(ray)
            view.o = origin
            sampler = mi.load_dict({'type': 'independent'})
            sampler.seed(781, count)
            value, _ = loaded.integrator().sample(loaded, sampler, view)
            assert dr.all(dr.isfinite(value), axis=None)
            return np.array(dr.mean(value, axis=1)).reshape(-1)

        behind = measure(ray.o + 10. * ray.d)
        assert np.all(behind > 0.)
        ratio = measure(ray.o) / behind
        # Two scene units at 100 units/m match the authored 2 cm depth.
        si = dr.zeros(mi.SurfaceInteraction3f)
        si.wavelengths = ray.wavelengths
        tint = mi.load_dict({'type': 'srgb', 'color': mi.ScalarColor3f(.25, .5, .8)})
        expected = np.array(dr.clip(tint.eval(si), .001, 1.)).reshape(-1)
        np.testing.assert_allclose(ratio, expected, rtol=0., atol=.009)
    finally:
        mi.set_variant(original)
