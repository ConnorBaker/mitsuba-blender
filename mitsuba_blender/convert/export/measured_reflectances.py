"""Calibrated spectral reflectance for exact native diffuse materials."""

import math
from collections.abc import Mapping
from pathlib import Path

import bpy

from .. import ConversionError
from ...compat import uses_nodes
from .spectral_samples import irregular_spectrum, spectral_samples


def _tables(data):
    if isinstance(data, Mapping) and data.keys() == {'mix'}:
        arms = data['mix']
        if not isinstance(arms, (list, tuple)) or len(arms) != 2:
            raise ConversionError('Measured reflectance mix requires two tables in shader socket order.')
        return arms
    return (data,)


def _table(data, name):
    if not isinstance(data, Mapping) or data.keys() != {'wavelengths_nm', 'values'}:
        raise ConversionError('Measured reflectances require wavelengths_nm and values.')
    wavelengths, values = spectral_samples(data, 'Measured reflectances')
    if not all(math.isfinite(v) and 0. <= v <= 1. for v in values):
        raise ConversionError(f'{name}: measured reflectance must be within [0, 1].')
    return (irregular_spectrum(wavelengths, values, name) if any(values)
            else {'type': 'uniform', 'value': 0.})


def reflectance_signatures(reflectances):
    return {owner.session_uid: tuple((tuple(table['wavelengths_nm']), tuple(table['values']))
                                    for table in _tables(data))
            for owner, data in reflectances.items()}


def _direct_link(socket):
    return socket.links[0] if socket and socket.is_linked else None


def _lambertian(link):
    shader = link.from_node if link else None
    return (shader is not None and shader.bl_idname == 'ShaderNodeBsdfDiffuse'
            and not any(socket.is_linked for socket in shader.inputs)
            and shader.inputs['Roughness'].default_value == 0.)


def _image_mask(link):
    if not link or link.from_socket.identifier != 'Alpha':
        return False
    node = link.from_node
    if node.bl_idname != 'ShaderNodeTexImage':
        return False
    image = node.image
    if (node.projection != 'FLAT' or node.inputs['Vector'].is_linked
            or node.interpolation not in {'Closest', 'Linear'}
            or image is None or image.source != 'FILE' or image.channels != 4
            or image.is_float or image.depth != 32
            or image.alpha_mode not in {'STRAIGHT', 'CHANNEL_PACKED'}):
        return False
    if image.packed_file is not None:
        return image.has_data
    # The general image exporter may search by basename or use a sibling
    # datablock after a missing file. A measured mask requires its own data.
    return Path(bpy.path.abspath(image.filepath_raw, library=image.library)).is_file()


def _diffuse(node):
    return (isinstance(node, dict) and node.get('type') == 'twosided'
            and node.get('bsdf', {}).get('type') == 'diffuse'
            and node['bsdf'].get('reflectance', {}).get('type') == 'rgb')


def _with_spectrum(node, spectrum):
    return {**node, 'bsdf': {**node['bsdf'], 'reflectance': spectrum.copy()}}


class MeasuredReflectances:
    def __init__(self, reflectances, spectral_export, material_override):
        import mitsuba as mi

        if not isinstance(reflectances, Mapping):
            raise ConversionError('Measured reflectances require a mapping keyed by original Materials.')
        if not spectral_export or mi.variant() not in {'cuda_ad_rgb', 'cuda_ad_spectral'}:
            raise ConversionError('Measured reflectances require opt-in spectral export with a CUDA RGB or spectral variant.')
        if material_override is not None:
            raise ConversionError('Measured reflectances require a view layer without a material override.')

        self.materials = {}
        self.bound = {}
        for owner, data in reflectances.items():
            if (not isinstance(owner, bpy.types.Material) or owner.is_evaluated
                    or owner.library is not None or owner.override_library is not None):
                raise ConversionError('Measured reflectances require exact local original Materials.')
            name = owner.name_full
            spectra = tuple(_table(table, name) for table in _tables(data))
            self.materials[owner.session_uid] = name, spectra

    def check_placement(self, material, has_uvs):
        entry = self.materials.get(material.original.session_uid)
        if entry is not None and len(entry[1]) == 2 and not has_uvs:
            raise ConversionError(f'{entry[0]}: measured mask requires a mesh with render UVs.')

    def check_material(self, material):
        original = material.original
        key = original.session_uid
        if key not in self.materials:
            return
        settings = getattr(original, 'mitsuba', None)
        if settings and (settings.materialx_file or settings.use_materialx_opaque_film):
            raise ConversionError(f'{original.name_full}: measured reflectance cannot replace a MaterialX graph.')
        tree = material.node_tree if uses_nodes(material) else None
        output = tree.get_output_node('CYCLES') if tree else None
        surface = output.inputs['Surface'] if output else None
        link = _direct_link(surface)
        extra = output and any(output.inputs[name].is_linked for name in ('Volume', 'Displacement'))
        name, spectra = self.materials[key]
        if len(spectra) == 1:
            if _lambertian(link) and not extra:
                return
            raise ConversionError(f'{name}: measured reflectance requires a direct, constant, '
                                  'zero-roughness Diffuse BSDF without volume or displacement.')

        shader = link.from_node if link else None
        if (extra or shader is None or shader.bl_idname != 'ShaderNodeMixShader'
                or not all(_lambertian(_direct_link(socket)) for socket in shader.inputs[1:])):
            raise ConversionError(f'{name}: measured mask requires a direct Mix Shader with two '
                                  'constant, zero-roughness Diffuse BSDFs without volume or displacement.')
        if not _image_mask(_direct_link(shader.inputs['Fac'])):
            raise ConversionError(f'{name}: measured mask requires direct Image Texture Alpha '
                                  'from an 8-bit straight or channel-packed RGBA file with implicit UVs.')

    def bind(self, material, key, result):
        owner = material.original.session_uid
        if owner not in self.materials:
            return
        name, spectra = self.materials[owner]
        bsdf = result['bsdf']
        if len(spectra) == 1:
            if result['emitter'] is not None or not _diffuse(bsdf):
                raise ConversionError(f'{name}: measured reflectance requires an exported stock diffuse BSDF.')
        else:
            if (result['emitter'] is not None or not isinstance(bsdf, dict)
                    or bsdf.get('type') != 'blendbsdf'
                    or not all(_diffuse(bsdf.get(arm)) for arm in ('bsdf1', 'bsdf2'))):
                raise ConversionError(f'{name}: measured mask requires an exported blend of two diffuse BSDFs.')
            weight = bsdf.get('weight')
            if (not isinstance(weight, dict) or weight.get('type') != 'blender_image'
                    or weight.get('output') != 'Alpha'):
                raise ConversionError(f'{name}: measured mask requires an exported Image Texture Alpha field.')
        self.bound[key] = owner, name, bsdf, spectra

    def apply(self, data):
        missing = self.materials.keys() - {owner for owner, *_ in self.bound.values()}
        if missing:
            names = sorted(self.materials[key][0] for key in missing)
            raise ConversionError(f'Measured reflectances were not exported: {", ".join(names)}.')
        output = data.copy()
        for key, (_, name, bsdf, spectra) in self.bound.items():
            if data.get(key) is not bsdf:
                raise ConversionError(f'{name}: measured reflectance lost its exact exported material.')
            if len(spectra) == 1:
                output[key] = _with_spectrum(bsdf, spectra[0])
            else:
                output[key] = {**bsdf, 'bsdf1': _with_spectrum(bsdf['bsdf1'], spectra[0]),
                               'bsdf2': _with_spectrum(bsdf['bsdf2'], spectra[1])}
        return output
