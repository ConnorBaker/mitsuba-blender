"""5.3 standalone closure evaluation on the paired CUDA renderer."""

import pytest

from test_hsr_material_fields import _hit
from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


def test_principled_uses_cycles_tables(hsr_cuda_scene, tmp_path):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    _, shader = _surface(scene)
    shader.inputs['Metallic'].default_value = 1.
    shader.inputs['Base Color'].default_value = (1., 1., 1., 1.)
    shader.inputs['Roughness'].default_value = 1.
    shader.distribution = 'MULTI_GGX'
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    assert params['cycles_tables']
    loaded = converter.dict_to_scene()
    si = _hit(loaded)
    value = si.bsdf().eval(mi.BSDFContext(), si, si.wi)
    dr.assert_allclose(value, 1. / (4 * dr.pi * .306853), rtol=1e-5)


@pytest.mark.parametrize('model', ['F82', 'PHYSICAL_CONDUCTOR'])
def test_metallic(hsr_cuda_scene, tmp_path, model):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    _, shader = _surface(scene, 'ShaderNodeBsdfMetallic')
    shader.distribution = 'MULTI_GGX'
    shader.fresnel_type = model
    shader.inputs['Roughness'].default_value = 0.
    if model == 'F82':
        expected = [.3, .4, .8]
        shader.inputs['Base Color'].default_value = (*expected, 1.)
        shader.inputs['Edge Tint'].default_value = (.2, .45, .6, 1.)
    else:
        eta, k = [1.5, .2, 2.3], [2.1, 3.3, 1.6]
        shader.inputs['IOR'].default_value = eta
        shader.inputs['Extinction'].default_value = k
        expected = [((a - 1) ** 2 + b ** 2) / ((a + 1) ** 2 + b ** 2)
                    for a, b in zip(eta, k)]
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    assert params['type'] == 'blender_metallic'
    assert params['distribution'] == 'multi_ggx'
    if model == 'F82':
        assert params['edge_tint']['value'] == pytest.approx([.2, .45, .6])
    else:
        assert params['extinction']['unbounded']
        assert params['extinction']['color'] == pytest.approx(k)
    loaded = converter.dict_to_scene()
    si = _hit(loaded)
    bs, value = si.bsdf().sample(mi.BSDFContext(), si, .3, [.35, .65])
    assert dr.all(bs.is_delta())
    dr.assert_allclose(value, expected, atol=2e-6)


@pytest.mark.parametrize('model', ['GGX', 'MULTI_GGX', 'BECKMANN'])
def test_glossy_signed_axes(hsr_cuda_scene, tmp_path, model):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene, 'ShaderNodeBsdfAnisotropic')
    shader.distribution = model
    shader.inputs['Roughness'].default_value = .4
    shader.inputs['Anisotropy'].default_value = -.55
    angle = mat.node_tree.nodes.new('ShaderNodeMath')
    angle.operation = 'ADD'
    angle.inputs[0].default_value = .1
    angle.inputs[1].default_value = .05
    mat.node_tree.links.new(angle.outputs[0], shader.inputs['Rotation'])
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    assert params['type'] == 'blender_glossy'
    assert params['distribution'] == model.lower()
    assert 'bump_map_correction' not in params
    assert params['anisotropy'] == pytest.approx(-.55)
    assert isinstance(params['rotation'], dict)
    loaded = converter.dict_to_scene()
    si = _hit(loaded)
    ctx = mi.BSDFContext()
    bs, weight = si.bsdf().sample(ctx, si, .3, [.35, .65])
    assert dr.all((bs.pdf > 0.) & ~bs.is_delta())
    dr.assert_allclose(weight * bs.pdf, si.bsdf().eval(ctx, si, bs.wo), rtol=5e-5)


def test_standalone_sheen(hsr_cuda_scene, tmp_path):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    _, shader = _surface(scene, 'ShaderNodeBsdfSheen')
    shader.distribution = 'MICROFIBER'
    shader.inputs['Roughness'].default_value = .65
    shader.inputs['Color'].default_value = (.1, .3, .8, 1.)
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    assert params['sheen'] == 1. and params['sheen_roughness'] == pytest.approx(.65)
    assert params['spec_ior_level'] == params['base_color'] == 0.
    loaded = converter.dict_to_scene()
    si = _hit(loaded)
    wo = mi.Vector3f(.8, 0., .6)
    value = si.bsdf().eval(mi.BSDFContext(), si, wo)
    assert dr.all(dr.min(value) > 0.)
    dr.assert_allclose(value / value[0], [1., 3., 8.], rtol=5e-5)


@pytest.mark.parametrize('case,key', [('film', 'metallic_thin_film'), ('tangent', 'metallic_tangent')])
def test_guard_unsupported_metallic(hsr_cuda_scene, tmp_path, case, key):
    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene, 'ShaderNodeBsdfMetallic')
    if case == 'film':
        shader.inputs['Thin Film Thickness'].default_value = 425.
    else:
        shader.inputs['Anisotropy'].default_value = .6
        tangent = mat.node_tree.nodes.new('ShaderNodeTangent')
        mat.node_tree.links.new(tangent.outputs[0], shader.inputs['Tangent'])
    with pytest.raises(exporter.export_context.ExportLoss) as exc:
        _export(exporter, tmp_path)
    assert exc.value.key == key


@pytest.mark.parametrize('model', ['GGX', 'BECKMANN', 'MULTI_GGX'])
def test_glass_dynamic_ior(hsr_cuda_scene, tmp_path, model):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    mat, shader = _surface(scene, 'ShaderNodeBsdfGlass')
    shader.distribution = model
    shader.inputs['Roughness'].default_value = .5
    shader.inputs['Anisotropy'].default_value = .5
    shader.inputs['Rotation'].default_value = .15
    ior = mat.node_tree.nodes.new('ShaderNodeMath')
    ior.operation = 'ADD'
    ior.inputs[0].default_value = 1.
    ior.inputs[1].default_value = .5
    mat.node_tree.links.new(ior.outputs[0], shader.inputs['IOR'])
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    assert params['type'] == 'blender_glass'
    assert 'bump_map_correction' not in params  # anisotropic
    assert params['distribution'] == model.lower()
    assert isinstance(params['ior'], dict)
    loaded = converter.dict_to_scene()
    si = _hit(loaded)
    bs, value = si.bsdf().sample(mi.BSDFContext(), si, .5, [.45, .6])
    assert dr.all((bs.pdf > 0.) & (bs.wo.z < 0.) & ~bs.is_delta())
    dr.assert_allclose(bs.eta, 1.5)
    dr.assert_allclose(bs.sampled_roughness_squared, .5 ** 4)
    dr.assert_allclose(value * bs.pdf, si.bsdf().eval(mi.BSDFContext(), si, bs.wo), rtol=1e-4)


def test_guard_glass_thinfilm(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    _, shader = _surface(scene, 'ShaderNodeBsdfGlass')
    shader.inputs['Thin Film Thickness'].default_value = 490.
    with pytest.raises(exporter.export_context.ExportLoss) as exc:
        _export(exporter, tmp_path)
    assert exc.value.key == 'glass_thin_film'


@pytest.mark.parametrize('metal,transmission,opacity', [
    (0., 1., 1.), (0., .7, 1.), (.33, .5, 1.), (.33, .5, .8),
])
def test_uncoated_principled_thin_wall(hsr_cuda_scene, tmp_path, metal, transmission, opacity):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    _, node = _surface(scene)
    node.inputs['Thin Wall'].default_value = True
    node.inputs['Base Color'].default_value = (1., 1., 1., 1.)
    node.inputs['Specular Tint'].default_value = (1., 1., 1., 1.)
    node.inputs['IOR'].default_value = 1.5
    node.inputs['Roughness'].default_value = 0.
    node.inputs['Metallic'].default_value = metal
    node.inputs['Transmission Weight'].default_value = transmission
    node.inputs['Alpha'].default_value = opacity
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    loaded = converter.dict_to_scene()
    si = _hit(loaded)
    si.ray_mask = mi.UInt32(int(mi.RayMask.Shadow))
    t = (1. - opacity) + opacity * (1. - metal) * transmission * 12. / 13.
    dr.assert_allclose(si.bsdf().eval_null(si), t, atol=1e-6)
    if transmission == 1.:
        assert params['type'] == 'blender_thin_glass'
        si.ray_mask = mi.UInt32(int(mi.RayMask.Camera))
        bs, value = si.bsdf().sample(mi.BSDFContext(), si, .5, [.4, .65])
        assert dr.all(bs.is_delta() & ~bs.is_null())
        dr.assert_allclose(bs.eta, 1.)
        dr.assert_allclose(value, 1.)
    else:
        assert params['type'] == ('mask' if opacity < 1. else 'blendbsdf')


@pytest.mark.parametrize('glass', [0., .3])
@pytest.mark.parametrize('g', [-.6, .4])
def test_principled_thin_subsurface(hsr_cuda_scene, tmp_path, glass, g):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    _, node = _surface(scene)
    node.inputs['Thin Wall'].default_value = True
    node.inputs['Base Color'].default_value = (.2, .6, .8, 1.)
    node.inputs['Specular IOR Level'].default_value = 0.
    node.inputs['Roughness'].default_value = 0.
    node.inputs['Subsurface Weight'].default_value = .7
    node.inputs['Subsurface Anisotropy'].default_value = g
    node.inputs['Transmission Weight'].default_value = glass
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    if glass:
        assert params['type'] == 'blendbsdf'
        params = params['bsdf1']
    assert params['type'] == 'blender_principled'
    assert params['thin_subsurface'] == pytest.approx(.7)
    assert params['thin_subsurface_anisotropy'] == pytest.approx(g)
    assert params['transmission'] == 0.
    loaded = converter.dict_to_scene()
    si = _hit(loaded)
    color = mi.Color3f(.2, .6, .8)
    assert mi.variant() == 'cuda_ad_rgb'
    # The smooth thin glass only adds discrete events. The residual
    # continuous density is the two diffuse lobes of the sheet.
    forward = .7 * .5 * (1. + g)
    for sign, weight in [(1., 1. - forward), (-1., forward)]:
        value = si.bsdf().eval(mi.BSDFContext(), si, sign * si.wi)
        dr.assert_allclose(value, (1. - glass) * color * weight * dr.inv_pi, atol=2.e-6)


def _grazing_mesh():
    import bpy
    mesh = bpy.data.meshes.new('Grazing reflection')
    points = [(cx + dx, y, -.75 * dx) for cx in (-.5, .5)
              for dx, y in ((-.4, -.5), (.4, -.5), (.4, .5), (-.4, .5))]
    mesh.from_pydata(points, [], [(0, 1, 2, 3), (4, 7, 6, 5)])
    mesh.update()
    for face in mesh.polygons:
        face.use_smooth = True
    mesh.normals_split_custom_set_from_vertices(
        [(sign * .96 ** .5, 0., -sign * .2) for sign in (1., -1.) for _ in range(4)])
    bpy.data.objects['Cube'].data = mesh


@pytest.mark.parametrize('kind', ['ShaderNodeBsdfMetallic', 'ShaderNodeBsdfAnisotropic'])
@pytest.mark.parametrize('enabled', [True, False])
def test_smooth_reflection_setting(hsr_cuda_scene, tmp_path, kind, enabled):
    from mitsuba.python.ad.bsdfs.blender_reflection import BlenderReflection
    if not getattr(BlenderReflection, 'supports_isotropic_bump_correction', False):
        pytest.skip('Requires paired reflection correction')
    exporter, scene = hsr_cuda_scene
    mat, node = _surface(scene, kind)
    node.inputs['Anisotropy'].default_value = 0.
    mat.cycles.use_bump_map_correction = enabled
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    assert params['bump_map_correction'] is enabled
    converter.dict_to_scene()


@pytest.mark.parametrize('kind', ['ShaderNodeBsdfMetallic', 'ShaderNodeBsdfAnisotropic'])
@pytest.mark.parametrize('enabled,roughness', [(False, 0.), (False, .23), (True, 0.)])
def test_grazing_paired_mesh(hsr_cuda_scene, tmp_path, kind, enabled, roughness):
    """The two panels have opposite winding and the same oriented normals."""
    import drjit as dr
    import mitsuba as mi
    from mitsuba.python.ad.bsdfs.blender_reflection import BlenderReflection
    if not getattr(BlenderReflection, 'supports_isotropic_bump_correction', False):
        pytest.skip('Requires paired reflection correction')
    exporter, scene = hsr_cuda_scene
    _grazing_mesh()
    mat, node = _surface(scene, kind)
    node.distribution = 'GGX'
    node.inputs['Anisotropy'].default_value = 0.
    node.inputs['Roughness'].default_value = roughness
    mat.cycles.use_bump_map_correction = enabled
    converter = _export(exporter, tmp_path)
    xml = tmp_path / 'scene.xml'
    converter.dict_to_xml(str(xml))
    for target in (converter.dict_to_scene(), mi.load_file(str(xml))):
        ray = mi.Ray3f(mi.Point3f([-.5, .5], .1, 3.), mi.Vector3f(0., 0., -1.))
        si = target.ray_intersect(ray)
        assert dr.all(si.is_valid())
        dr.assert_allclose(si.n.z, mi.Float([.8, -.8]), atol=1.e-5)
        dr.assert_allclose(si.wi.z, mi.Float([-.2, .2]), atol=3.e-4)
        ctx = mi.BSDFContext()
        bs, weight = si.bsdf().sample(ctx, si, .4, [.5, .5])
        if enabled:
            dr.assert_allclose(bs.pdf, 1.)
            assert dr.all(weight > 0., axis=None)
            dr.assert_allclose(dr.dot(si.n, si.to_world(bs.wo)),
                               mi.Float([.01, -.01]), atol=1.e-5)
        else:
            dr.assert_allclose(bs.pdf, 0.)
            dr.assert_allclose(weight, 0.)
            value, pdf = si.bsdf().eval_pdf(ctx, si, mi.reflect(si.wi))
            dr.assert_allclose(value, 0.)
            dr.assert_allclose(pdf, 0.)


@pytest.mark.parametrize('model', ['GGX', 'BECKMANN', 'MULTI_GGX'])
@pytest.mark.parametrize('enabled', [True, False])
def test_glass_correction(hsr_cuda_scene, tmp_path, model, enabled):
    import drjit as dr
    import mitsuba as mi
    from mitsuba.python.ad.bsdfs.blender_glass import BlenderGlass
    exporter, scene = hsr_cuda_scene
    _grazing_mesh()
    mat, node = _surface(scene, 'ShaderNodeBsdfGlass')
    node.distribution = model
    node.inputs['Anisotropy'].default_value = 0.
    node.inputs['Roughness'].default_value = 0.
    node.inputs['IOR'].default_value = 1.05
    mat.cycles.use_bump_map_correction = enabled
    converter = _export(exporter, tmp_path)
    params = converter.export_ctx.data_get('mat-Surface')
    supported = getattr(BlenderGlass, 'supports_isotropic_glass_correction', False)
    if supported:
        assert params['bump_map_correction'] is enabled
    else:
        assert 'bump_map_correction' not in params
    xml = tmp_path / 'scene.xml'
    converter.dict_to_xml(str(xml))
    for target in (converter.dict_to_scene(), mi.load_file(str(xml))):
        ray = mi.Ray3f(mi.Point3f([-.5, .5], .1, 3.), mi.Vector3f(0., 0., -1.))
        si = target.ray_intersect(ray)
        assert dr.all(si.is_valid())
        dr.assert_allclose(si.n.z, mi.Float([.8, -.8]), atol=1.e-5)
        dr.assert_allclose(si.wi.z, mi.Float([-.2, .2]), atol=3.e-4)
        bs, weight = si.bsdf().sample(mi.BSDFContext(), si, .99, [.5, .5])
        if supported and enabled:
            assert dr.all(bs.pdf > 0.)
            assert dr.all(weight > 0., axis=None)
            dr.assert_allclose(bs.eta, mi.Float([1.05, 1. / 1.05]))
            direction = dr.dot(si.n, si.to_world(bs.wo))
            assert dr.all(direction * mi.Float([1., -1.]) < 0.)
        elif supported:
            # Disabled correction still faces the geometric normal. Both
            # smooth normals point away from the incident direction.
            dr.assert_allclose(bs.pdf, 0.)
            dr.assert_allclose(weight, 0.)
        else:
            # Legacy Glass decides incident side from shading space. The
            # first ray is on the wrong side of the critical angle and
            # totally reflects. The geometric check rejects the second.
            cosine = dr.abs(si.wi.z)
            tir = (si.wi.z < 0.) & (1.05**2 * (1. - cosine**2) > 1.)
            dr.assert_allclose(mi.Float(tir), mi.Float([1., 0.]))
            dr.assert_allclose(bs.pdf, mi.Float(tir))
            dr.assert_allclose(dr.select(tir, bs.eta, 1.), 1.)
            mirror = mi.reflect(si.wi, mi.Vector3f(0., 0., 1.))
            dr.assert_allclose(dr.select(tir, bs.wo, mirror), mirror)
            assert dr.all(dr.select(tir, weight > 0., weight == 0.), axis=None)
