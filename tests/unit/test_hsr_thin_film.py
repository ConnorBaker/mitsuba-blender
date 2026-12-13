"""Blender 5.3.1 opaque Principled dielectric film in dictionary and XML."""

import pytest

from test_hsr_material_fields import _hit
from test_hsr_paired_import import _import
from test_hsr_render_features import _export
from test_hsr_surfaces import _surface


def test_dielectric_film(hsr_cuda_scene, tmp_path, mi_addon):
    import drjit as dr
    import mitsuba as mi

    exporter, scene = hsr_cuda_scene
    assert scene.mitsuba.variant == mi.variant() == 'cuda_ad_rgb'
    _, node = _surface(scene)
    node.distribution = 'GGX'
    for key, value in {
        'Roughness': 0., 'IOR': 1.5, 'Specular IOR Level': .5,
        'Thin Film Thickness': 400., 'Thin Film IOR': 1.33,
    }.items():
        node.inputs[key].default_value = value
    converter = _export(exporter, tmp_path)
    bsdf = converter.export_ctx.data_get('mat-Surface')
    assert bsdf['thin_film_thickness'] == 400.
    assert bsdf['thin_film_ior'] == pytest.approx(1.33)
    assert len(bsdf['thin_film_xyz_to_rgb'].split(',')) == 9
    output = tmp_path / 'film.xml'
    converter.dict_to_xml(str(output))
    for loaded in (converter.dict_to_scene(), mi.load_file(str(output))):
        si = _hit(loaded, x=.12, y=.23)
        ctx = mi.BSDFContext()
        ctx.type_mask = +mi.BSDFFlags.DeltaReflection
        sample, weight = si.bsdf().sample(ctx, si, .4, [.1, .8])
        assert dr.all(sample.is_delta() & (sample.pdf > 0.))
        dr.assert_allclose(weight * sample.pdf,
                           mi.Color3f(.017798984, .040089080, .012923862), atol=5.e-6)
    props = mi.Properties('blender_principled')
    for key in ('thin_film_thickness', 'thin_film_ior', 'thin_film_xyz_to_rgb'):
        props[key] = bsdf[key]
    _, restored = _import(mi_addon, props)
    assert restored.inputs['Thin Film Thickness'].default_value == 400.
    assert restored.inputs['Thin Film IOR'].default_value == pytest.approx(1.33)


def test_tiny_and_transmissive_film(hsr_cuda_scene, tmp_path):
    exporter, scene = hsr_cuda_scene
    _, node = _surface(scene)
    node.inputs['Transmission Weight'].default_value = .5
    node.inputs['Thin Film Thickness'].default_value = .1
    converter = _export(exporter, tmp_path / 'tiny')
    assert 'thin_film_thickness' not in converter.export_ctx.data_get('mat-Surface')
    node.inputs['Thin Film Thickness'].default_value = 300.
    with pytest.raises(exporter.export_context.ExportLoss) as loss:
        _export(exporter, tmp_path / 'glass')
    assert loss.value.key == 'principled_thin_film'
