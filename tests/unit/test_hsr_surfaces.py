"""GPU checks for the opt-in Cycles surface shader and MaterialX materials."""

import bpy
import numpy as np
import pytest

from test_hsr_render_features import _export, _f12, _nodes


def _surface(scene, kind='ShaderNodeBsdfPrincipled'):
    scene.mitsuba.use_cycles_surface = True
    scene.render.engine = 'MITSUBA'
    material = bpy.data.materials.new('Surface')
    if material.node_tree is None:
        material.use_nodes = True
    tree = material.node_tree
    shader = tree.nodes.new(kind)
    tree.links.new(shader.outputs[0], tree.nodes['Material Output'].inputs['Surface'])
    cube = bpy.data.objects['Cube']
    cube.data.materials.clear()
    cube.data.materials.append(material)
    return material, shader


def test_principled_fields(hsr_cuda_scene, tmp_path):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    shader.inputs['Base Color'].default_value = (.2, .6, .9, 1)
    shader.inputs['Specular Tint'].default_value = (.4, .45, .9, 1)
    shader.inputs['Specular IOR Level'].default_value = .27
    shader.inputs['Diffuse Roughness'].default_value = .7
    shader.inputs['Coat Weight'].default_value = .4
    shader.inputs['Sheen Weight'].default_value = .3
    shader.inputs['Sheen Roughness'].default_value = .1
    mat.cycles.use_bump_map_correction = False
    converter = _export(exporter, tmp_path)
    bsdf = converter.export_ctx.data_get('mat-Surface')
    assert bsdf['type'] == 'blender_principled'
    assert bsdf['spec_tint']['value'] == pytest.approx([.4, .45, .9])
    assert bsdf['spec_ior_level'] == pytest.approx(.27)
    assert bsdf['diffuse_roughness'] == pytest.approx(.7)
    assert bsdf['clearcoat'] == pytest.approx(.4)
    assert bsdf['sheen'] == pytest.approx(.3)
    assert bsdf['sheen_roughness'] == pytest.approx(.1)
    assert not bsdf['bump_map_correction']
    assert bsdf['two_sided']
    result = np.asarray(mi.render(converter.dict_to_scene(), spp=4, seed=17))
    assert np.isfinite(result).all() and result[24, 32].max() > 0


@pytest.mark.parametrize('name,value,key', [
    ('Subsurface Weight', .5, 'principled_subsurface'),
    ('Thin Film Thickness', 400, 'principled_thin_film'),
    ('Thin Wall', True, 'principled_thin_wall'),
    ('Transmission Dispersion Scale', .8, 'principled_dispersion'),
])
def test_unsupported_active_inputs(hsr_cuda_scene, tmp_path, name, value, key):
    exporter, scene = hsr_cuda_scene
    _, shader = _surface(scene)
    if name in ('Thin Wall', 'Transmission Dispersion Scale'):
        shader.inputs['Transmission Weight'].default_value = .7
        shader.inputs['Transmission Dispersion Abbe Number'].default_value = 40
    if name == 'Thin Film Thickness':
        # A conductor requires the complex-amplitude film model.
        shader.inputs['Metallic'].default_value = .8
    if name == 'Thin Wall':
        # The paired thin slab profile currently supports uncoated sheets.
        shader.inputs['Coat Weight'].default_value = .35
    shader.inputs[name].default_value = value
    with pytest.raises(exporter.export_context.ExportLoss) as loss:
        _export(exporter, tmp_path)
    assert loss.value.key == key


@pytest.mark.parametrize('anisotropy,rotation,axes', [
    (.5, 0, (.125, .5)), (-.5, 0, (.5, .125)), (.5, .25, (.5, .125)),
])
def test_glass_axes(hsr_cuda_scene, tmp_path, anisotropy, rotation, axes):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    _, shader = _surface(scene, 'ShaderNodeBsdfGlass')
    shader.distribution = 'GGX'
    shader.inputs['Roughness'].default_value = .5
    shader.inputs['Anisotropy'].default_value = anisotropy
    shader.inputs['Rotation'].default_value = rotation
    shader.inputs['Color'].default_value = (.2, .7, .9, 1)
    converter = _export(exporter, tmp_path)
    bsdf = converter.export_ctx.data_get('mat-Surface')
    if mi.PluginManager.instance().plugin_type('blender_glass') == mi.ObjectType.BSDF:
        assert bsdf['type'] == 'blender_glass'
        assert (bsdf['roughness'], bsdf['anisotropy'], bsdf['rotation']) == pytest.approx(
            (.5, anisotropy, rotation))
        assert bsdf['color']['value'] == pytest.approx([.2, .7, .9])
        assert mi.load_dict(bsdf) is not None
        shader.inputs['Rotation'].default_value = .1
        converter = _export(exporter, tmp_path / 'arbitrary')
        assert converter.export_ctx.data_get('mat-Surface')['rotation'] == pytest.approx(.1)
        return
    assert bsdf['type'] == 'roughdielectric'
    assert (bsdf['alpha_u'], bsdf['alpha_v']) == pytest.approx(axes)
    assert bsdf['specular_reflectance'] == bsdf['specular_transmittance']
    assert mi.load_dict(bsdf) is not None
    shader.inputs['Rotation'].default_value = .1
    with pytest.raises(exporter.export_context.ExportLoss, match='glass_tangent'):
        _export(exporter, tmp_path)


def test_generated_rgba_and_f12(hsr_cuda_scene, tmp_path):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    tree = mat.node_tree
    image = bpy.data.images.new('Tint', width=8, height=8, alpha=True, float_buffer=True)
    image.colorspace_settings.interop_id = 'data'
    pixels = np.full((8, 8, 4), [.15, .25, .35, 1.0], np.float32)
    pixels[:4, :, 3] = .25
    image.pixels.foreach_set(pixels.ravel())
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.image = image
    tex.extension = 'CLIP'
    tex.interpolation = 'Cubic'
    tree.links.new(tex.outputs['Color'], shader.inputs['Base Color'])
    tree.links.new(tex.outputs['Alpha'], shader.inputs['Alpha'])
    scene.render.film_transparent = True
    converter = _export(exporter, tmp_path)
    params = converter.scene_dict()['mat-Surface']
    color = params['base_color']
    alpha = params['alpha']
    assert color['type'] == alpha['type'] == 'blender_image'
    assert color['output'] == 'Color' and alpha['output'] == 'Alpha'
    assert color['filename'] == alpha['filename']
    assert color['raw']
    assert len(list((tmp_path / 'textures').iterdir())) == 1
    field = mi.load_dict({**alpha, 'filename': str(tmp_path / alpha['filename'])})
    si = mi.SurfaceInteraction3f()
    si.uv = mi.Point2f([.5, .5], [.25, .75])
    np.testing.assert_allclose(np.array(field.eval_1(si)), [.25, 1.0], atol=1e-5)
    names = {image.name for image in bpy.data.images}
    result = _f12(scene, tmp_path / 'generated.exr')
    assert np.isfinite(result).all()
    assert result[..., 3].min() == 0.0 and result[..., 3].max() > 0.5
    assert {image.name for image in bpy.data.images} - {'Render Result'} == names - {'Render Result'}
    np.testing.assert_allclose(np.asarray(image.pixels[:]), pixels.ravel(), atol=1e-6)


@pytest.mark.parametrize('paired', [False, True])
def test_principled_emission_coverage(hsr_cuda_scene, tmp_path, paired):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    scene.mitsuba.use_cycles_surface = paired
    tree = mat.node_tree
    coord = tree.nodes.new('ShaderNodeTexCoord')
    axes = tree.nodes.new('ShaderNodeSeparateXYZ')
    tree.links.new(coord.outputs['UV'], axes.inputs[0])
    shift = tree.nodes.new('ShaderNodeMath')
    shift.operation = 'MULTIPLY_ADD'
    tree.links.new(axes.outputs['X'], shift.inputs[0])
    shift.inputs[1].default_value = 3.
    shift.inputs[2].default_value = -1.
    tree.links.new(shift.outputs[0], shader.inputs['Alpha'])
    shader.inputs['Emission Color'].default_value = (1., .25, .5, 1.)
    # A gray-scale projection of a color socket must be resolved before
    # weighting the RGB radiance. An implicit RGB multiplication would
    # turn this red-column source into an entirely red emitter.
    red = tree.nodes.new('ShaderNodeCombineColor')
    tree.links.new(axes.outputs['X'], red.inputs[0])
    red.inputs[1].default_value = red.inputs[2].default_value = 0.
    tree.links.new(red.outputs[0], shader.inputs['Emission Strength'])
    converter = _export(exporter, tmp_path)
    shape, = _nodes(converter, 'packed')
    emitter = mi.load_dict(shape['emitter'])
    si = dr.zeros(mi.SurfaceInteraction3f)
    for u in (.1, .5, .9):
        si.uv = mi.Point2f(u, .5)
        opacity = min(1., max(0., 3. * u - 1.))
        expected = mi.Color3f(1., .25, .5) * (u * .212671 * opacity)
        for side in (1., -1.):
            # Cycles Principled emits on both faces.
            si.wi = mi.Vector3f(0., 0., side)
            dr.assert_allclose(emitter.eval(si), expected, atol=2e-6)


def _doc(path):
    import MaterialX as mx

    doc = mx.createDocument()
    shader = doc.addNode('open_pbr_surface', 'Surface', 'surfaceshader')
    doc.addMaterialNode('Paint', shader)
    shader.setInputValue('base_weight', 0.0)
    shader.setInputValue('specular_weight', 0.0)
    shader.setInputValue('emission_luminance', 100.0)
    shader.setInputValue('emission_color', mx.Color3(1, .25, 0), 'color3')
    mx.writeToXmlFile(doc, str(path))
    return doc, shader


def test_materialx_emission_f12(hsr_cuda_scene, tmp_path):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    scene.mitsuba.use_cycles_surface = False
    scene.render.film_transparent = True
    path = tmp_path / 'paint.mtlx'
    _doc(path)
    settings = mat.mitsuba
    settings.materialx_file = str(path)
    settings.materialx_material = 'Paint'
    with pytest.raises(exporter.export_context.ExportLoss, match='luminance_scale'):
        _export(exporter, tmp_path / 'rejected')
    settings.luminance_scale = .02
    converter = _export(exporter, tmp_path / 'resources')
    assert converter.export_ctx.data_get('mat-Surface')['type'] == 'open_pbr_surface'
    direct = np.asarray(mi.render(converter.dict_to_scene()))
    np.testing.assert_allclose(direct[24, 32], [2, .5, 0, 1], atol=1e-5)
    f12 = _f12(scene, tmp_path / 'materialx.exr')
    np.testing.assert_allclose(f12, direct, atol=1e-5)
    assert shader.outputs[0].is_linked


def test_materialx_image_snapshot_and_xml(hsr_cuda_scene, tmp_path, monkeypatch):
    import MaterialX as mx
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, _ = _surface(scene)
    path = tmp_path / 'paint.mtlx'
    doc, shader = _doc(path)
    shader.removeInput('emission_luminance')
    shader.removeInput('emission_color')
    shader.setInputValue('base_weight', 1.0)
    image = doc.addNode('image', 'Color', 'color3')
    source = tmp_path / 'texture.exr'
    mi.Bitmap(np.full((4, 4, 3), [.7, .3, .1], np.float32)).write(str(source))
    image.setInputValue('file', source.name, 'filename')
    image.setColorSpace('lin_rec709')
    shader.setConnectedNode('base_color', image)
    mx.writeToXmlFile(doc, str(path))
    mat.mitsuba.materialx_file = str(path)
    output = tmp_path / 'resources'
    converter = _export(exporter, output)
    bsdf = converter.export_ctx.data_get('mat-Surface')
    copied = output / bsdf['base_color']['filename']
    assert copied.parent == output / 'textures'
    assert copied.read_bytes() == source.read_bytes()
    source.unlink()
    path.unlink()
    monkeypatch.chdir(tmp_path.parent)
    scene_xml = output / 'standalone.xml'
    converter.dict_to_xml(str(scene_xml))
    direct = np.asarray(mi.render(converter.dict_to_scene(), spp=2, seed=17))
    xml = np.asarray(mi.render(mi.load_file(str(scene_xml)), spp=2, seed=17))
    assert np.isfinite(direct).all() and direct[24, 32].max() > 0
    np.testing.assert_allclose(direct, xml, atol=1e-5)


@pytest.mark.parametrize('variant', ['cuda_ad_spectral', 'cuda_ad_spectral_polarized'])
def test_spectral_surface_guard(hsr_cuda_scene, tmp_path, variant):
    from bl_ext.user_default.mitsuba_blender.backend import activate_cuda

    exporter, scene = hsr_cuda_scene
    _surface(scene)
    try:
        activate_cuda(variant)
        with pytest.raises(exporter.export_context.ExportLoss, match='RGB'):
            _export(exporter, tmp_path)
    finally:
        activate_cuda()


def test_inactive_lobes_are_ignored(hsr_cuda_scene, tmp_path):
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    _, shader = _surface(scene)
    shader.inputs['Metallic'].default_value = 1
    shader.inputs['Transmission Weight'].default_value = 1
    shader.inputs['Thin Wall'].default_value = True
    shader.inputs['Transmission Dispersion Scale'].default_value = .5
    shader.inputs['Subsurface Weight'].default_value = 1
    converter = _export(exporter, tmp_path)
    bsdf = converter.export_ctx.data_get('mat-Surface')
    assert bsdf['transmission'] == 0
    assert mi.load_dict(bsdf) is not None


@pytest.mark.parametrize('flag,key', [('is_holdout', 'holdout'),
                                      ('is_shadow_catcher', 'shadow_catcher')])
def test_unsupported_mattes(hsr_cuda_scene, tmp_path, flag, key):
    exporter, scene = hsr_cuda_scene
    scene.render.film_transparent = True
    setattr(bpy.data.objects['Cube'], flag, True)
    with pytest.raises(exporter.export_context.ExportLoss) as exc:
        _export(exporter, tmp_path)
    assert exc.value.key == key


@pytest.mark.parametrize('paired', [False, True])
@pytest.mark.parametrize('link', ['unused', 'dangling', 'active', 'reroute', 'muted',
                                       'same', 'same_uv', 'wrapped', 'zero', 'nested'])
def test_straight_image_color_without_calibration(hsr_cuda_scene, tmp_path, paired, link):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene)
    scene.mitsuba.use_cycles_surface = paired
    path = tmp_path / 'rgba.png'
    mi.Bitmap(np.array([[[255, 0, 65, 128], [0, 255, 0, 0]]], np.uint8)).write(str(path))
    tree = mat.node_tree
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(path))
    tex.extension = 'REPEAT'
    shader.inputs['Emission Strength'].default_value = 1.
    tree.links.new(tex.outputs['Color'], shader.inputs['Emission Color'])
    alpha = tex.outputs['Alpha']
    if link == 'reroute':
        route = tree.nodes.new('NodeReroute')
        tree.links.new(alpha, route.inputs[0])
        alpha = route.outputs[0]
    if link in {'active', 'reroute'}:
        tree.links.new(alpha, shader.inputs['Alpha'])
    elif link == 'muted':
        tree.links.new(alpha, shader.inputs['Alpha']).is_muted = True
    elif link == 'dangling':
        unused = tree.nodes.new('ShaderNodeMath')
        tree.links.new(alpha, unused.inputs[0])
    elif link in {'same', 'same_uv', 'wrapped'}:
        second = tree.nodes.new('ShaderNodeTexImage')
        second.image = tex.image
        second.extension = 'CLIP' if link == 'wrapped' else tex.extension
        if link == 'same_uv':
            for image_node in (tex, second):
                coord = tree.nodes.new('ShaderNodeTexCoord')
                tree.links.new(coord.outputs['UV'], image_node.inputs['Vector'])
        tree.links.new(second.outputs['Alpha'], shader.inputs['Alpha'])
    elif link == 'zero':
        fold = tree.nodes.new('ShaderNodeMath')
        fold.operation = 'MULTIPLY'
        fold.inputs[1].default_value = 0.
        tree.links.new(alpha, fold.inputs[0])
        # The AOV depends on the folded value without blocking the emitter.
        aov = bpy.context.view_layer.aovs.add()
        aov.name, aov.type = 'AlphaZero', 'VALUE'
        node = tree.nodes.new('ShaderNodeOutputAOV')
        node.aov_name = aov.name
        tree.links.new(fold.outputs[0], node.inputs['Value'])
    elif link == 'nested':
        nested = bpy.data.node_groups.new('Measured Alpha AOV', 'ShaderNodeTree')
        nested.interface.new_socket(name='Alpha', in_out='INPUT', socket_type='NodeSocketFloat')
        entry = nested.nodes.new('NodeGroupInput')
        aov = bpy.context.view_layer.aovs.add()
        aov.name, aov.type = 'AlphaNested', 'VALUE'
        node = nested.nodes.new('ShaderNodeOutputAOV')
        node.aov_name = aov.name
        nested.links.new(entry.outputs[0], node.inputs['Value'])
        group = tree.nodes.new('ShaderNodeGroup')
        group.node_tree = nested
        tree.links.new(alpha, group.inputs['Alpha'])
    loaded = _export(exporter, tmp_path).dict_to_scene()
    si = loaded.ray_intersect(mi.Ray3f(mi.Point3f(.25, .4, 3), mi.Vector3f(0, 0, -1)))
    assert si.is_valid()[0]
    emitter = si.emitter(loaded)
    si.uv = mi.Point2f(.5, .5)
    if link in {'active', 'reroute', 'same', 'same_uv'}:
        expected = dr.srgb_to_linear(mi.Color3f(1., 0., .25)) * (64. / 255.)
    elif link == 'nested':
        expected = dr.srgb_to_linear(mi.Color3f(1., 0., .25))
    else:
        expected = dr.srgb_to_linear(mi.Color3f(64., 0., 16.) / 255.)
        if link == 'wrapped':
            expected *= 64. / 255.
    dr.assert_allclose(emitter.eval(si), expected, atol=2.e-6)
