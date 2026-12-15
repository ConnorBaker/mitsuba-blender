"""Calibrated spectral reflectance for exact native diffuse materials."""

import math
from collections.abc import Mapping

import bpy

from .. import ConversionError
from ...compat import uses_nodes
from .spectral_samples import irregular_spectrum, spectral_samples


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
            if not isinstance(data, Mapping) or data.keys() != {'wavelengths_nm', 'values'}:
                raise ConversionError('Measured reflectances require wavelengths_nm and values.')
            wavelengths, values = spectral_samples(data, 'Measured reflectances')
            if not all(math.isfinite(v) and 0. <= v <= 1. for v in values):
                raise ConversionError(f'{owner.name_full}: measured reflectance must be within [0, 1].')
            spectrum = (irregular_spectrum(wavelengths, values, owner.name_full) if any(values)
                        else {'type': 'uniform', 'value': 0.})
            self.materials[owner.session_uid] = owner.name_full, spectrum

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
        shader = surface.links[0].from_node if surface and surface.is_linked else None
        if (shader is None or shader.bl_idname != 'ShaderNodeBsdfDiffuse'
                or any(socket.is_linked for socket in shader.inputs)
                or shader.inputs['Roughness'].default_value != 0.
                or any(output.inputs[name].is_linked for name in ('Volume', 'Displacement'))):
            raise ConversionError(f'{original.name_full}: measured reflectance requires a direct, '
                                  'constant, zero-roughness Diffuse BSDF without volume or displacement.')

    def bind(self, material, key, result):
        owner = material.original.session_uid
        if owner not in self.materials:
            return
        name, spectrum = self.materials[owner]
        bsdf = result['bsdf']
        if (result['emitter'] is not None or bsdf is None or bsdf.get('type') != 'twosided'
                or bsdf.get('bsdf', {}).get('type') != 'diffuse'
                or bsdf['bsdf'].get('reflectance', {}).get('type') != 'rgb'):
            raise ConversionError(f'{name}: measured reflectance requires an exported stock diffuse BSDF.')
        self.bound[key] = owner, name, bsdf, spectrum

    def apply(self, data):
        missing = self.materials.keys() - {owner for owner, *_ in self.bound.values()}
        if missing:
            names = sorted(self.materials[key][0] for key in missing)
            raise ConversionError(f'Measured reflectances were not exported: {", ".join(names)}.')
        output = data.copy()
        for key, (_, name, bsdf, spectrum) in self.bound.items():
            if data.get(key) is not bsdf:
                raise ConversionError(f'{name}: measured reflectance lost its exact exported material.')
            output[key] = {**bsdf, 'bsdf': {**bsdf['bsdf'], 'reflectance': spectrum.copy()}}
        return output
