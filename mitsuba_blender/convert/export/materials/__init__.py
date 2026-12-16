'''Registry of Blender shader node to Mitsuba material converters.

Converter modules in this package register functions with
@node_converter('<node.bl_idname or node.type>'). A converter receives (export_ctx, ref),
where `ref` is a resolve.NodeRef pairing the shader node with the group
instance path it was reached through, and returns either a Mitsuba BSDF
dict, or a {'bsdf': dict, 'emitter': dict|None} pair when the node
(also) emits light. Converters signal failure by raising ConversionError;
convert_material substitutes an error BSDF unless a scene-loss guard
requests an explicit refusal.

Texture-producing nodes register with @texture_converter('<node.type>')
instead and are picked up by the socket resolver in resolve.
'''

import copy
import importlib
import pkgutil
from urllib.parse import quote

from ... import ConversionError
from .._identity import material_id
from ....compat import uses_nodes
from . import _resolve
from ._resolve import (FALLBACK_COLOR, ERROR_COLOR, Constant, NodeRef,
                       Texture, Unsupported, eval_color, eval_float,
                       resolve, texture_converter)

_node_converters = {}


def node_converter(*node_types):
    '''Register a converter by Blender node identifier or legacy node type.'''
    def decorator(func):
        for node_type in node_types:
            _node_converters[node_type] = func
        return func
    return decorator

ERROR_BSDF = {
    'type': 'twosided',
    'bsdf': {
        'type': 'diffuse',
        'reflectance': {'type': 'rgb', 'value': ERROR_COLOR},
    },
}
FALLBACK_BSDF = {
    'type': 'twosided',
    'bsdf': {
        'type': 'diffuse',
        'reflectance': {'type': 'rgb', 'value': FALLBACK_COLOR},
    },
}
BLACK_BSDF = {
    'type': 'twosided',
    'bsdf': {
        'type': 'diffuse',
        'reflectance': {'type': 'rgb', 'value': [0.0, 0.0, 0.0]},
    },
}

def convert_shader_node(export_ctx, ref):
    '''Convert one shader node into a {'bsdf', 'emitter'} pair.'''
    node = ref.node
    converter = _node_converters.get(getattr(node, 'bl_idname', '')) or _node_converters.get(node.type)
    if converter is None:
        raise ConversionError(f'shader node "{node.name}" of type '
                              f'{node.type} is not supported')
    result = converter(export_ctx, ref)
    if 'type' in result:
        return {'bsdf': result, 'emitter': None}
    return {'bsdf': result.get('bsdf'), 'emitter': result.get('emitter')}


def surface_ref(b_mat, *, medium_handled=False):
    '''A NodeRef for the node feeding the Surface input of the material
    output, or None. The Surface node may live inside a node group, so the
    group instance path the trace ended with is kept alongside it.'''
    output = b_mat.node_tree.get_output_node('CYCLES')
    if output is None:
        return None
    # HSR (ports 140a009): a linked VOLUME socket is a REFUSAL, not a socket
    # to read past. The default integrator this exporter emits is `path`,
    # which does not transport through participating media at all, so a
    # material whose Volume socket is driven renders as if the volume were
    # not there -- silently, and with the Surface result standing in for a
    # scene the user did not describe. Read-past is the one outcome that
    # cannot be right; declining is recoverable.
    volume = output.inputs.get('Volume')
    if volume is not None and volume.is_linked and not medium_handled:
        raise ConversionError(
            'the Material Output "Volume" socket is linked. Volumes need a '
            'volumetric integrator (volpath); the `path` integrator this '
            'exporter emits would drop the medium and render the surface '
            'alone. Disconnect it, or export with a Mitsuba integrator that '
            'transports through media.')
    node, _, stack = _resolve.trace_source(output.inputs['Surface'])
    return NodeRef(node, stack) if node is not None else None



def _uses_backfacing(tree, seen=None):
    '''Whether a node tree, or a group used in it, reads the Backfacing
    output of a Geometry node'''
    seen = set() if seen is None else seen
    seen.add(tree.as_pointer())
    for node in tree.nodes:
        if node.bl_idname == 'ShaderNodeNewGeometry' and \
                node.outputs['Backfacing'].is_linked:
            return True
        group = getattr(node, 'node_tree', None) if node.type == 'GROUP' else None
        if group is not None and group.as_pointer() not in seen and \
                _uses_backfacing(group, seen):
            return True
    return False


def _one_sided(bsdf):
    '''The BSDF with its twosided wrappers removed, or None when that is
    not possible'''
    if not isinstance(bsdf, dict):
        return None
    kind = bsdf.get('type')
    if kind == 'twosided' and set(bsdf) == {'type', 'bsdf'}:
        return bsdf['bsdf']
    if kind in ('normalmap', 'bumpmap'):
        inner = _one_sided(bsdf['bsdf'])
        return None if inner is None else {**bsdf, 'bsdf': inner}
    if kind == 'blendbsdf':
        weight = bsdf['weight']
        if weight in (0.0, 1.0):
            return _one_sided(bsdf['bsdf1' if weight == 0.0 else 'bsdf2'])
        bsdf1, bsdf2 = _one_sided(bsdf['bsdf1']), _one_sided(bsdf['bsdf2'])
        if bsdf1 is None or bsdf2 is None:
            return None
        return {**bsdf, 'bsdf1': bsdf1, 'bsdf2': bsdf2}
    return None


def _front_back(front, back):
    '''Combine the BSDFs converted for the front and the back side into a
    twosided BSDF with one nested BSDF per side, or None when Mitsuba
    cannot express the combination'''
    if front == back:
        return front
    if front.get('type') == 'mask' and back.get('type') == 'mask' and \
            front['opacity'] == back['opacity']:
        inner = _front_back(front['bsdf'], back['bsdf'])
        return None if inner is None else {**front, 'bsdf': inner}
    front_1, back_1 = _one_sided(front), _one_sided(back)
    if front_1 is None or back_1 is None:
        return None
    if front_1 == back_1:
        return {'type': 'twosided', 'bsdf': front_1}
    # twosided takes its nested BSDFs in order: front, then back
    return {'type': 'twosided', 'front': front_1, 'back': back_1}


def _convert_sides(export_ctx, b_mat, ref):
    '''Convert a material whose nodes read the Backfacing output once per
    side and combine the results'''
    try:
        export_ctx.backfacing = 0.0
        front = convert_shader_node(export_ctx, ref)
        export_ctx.backfacing = 1.0
        back = convert_shader_node(export_ctx, ref)
    finally:
        export_ctx.backfacing = None
    # A white null front and a black emissive back can share the same
    # geometric Backfacing predicate in their mask and directional radiance.
    emitter = back['emitter']
    if (front == {'bsdf': {'type': 'null'}, 'emitter': None} and emitter
            and emitter.keys() == {'type', 'radiance', 'twosided'} and emitter['type'] == 'area'
            and emitter['twosided'] and export_ctx.use_cycles_surface):
        from .combinators import DEFAULT_BSDF, _combine_emission
        from .fields import geometry
        if back['bsdf'] == DEFAULT_BSDF:
            backfacing = geometry(export_ctx, 'Backfacing')
            return {
                'bsdf': {'type': 'mask', 'opacity': backfacing, 'bsdf': back['bsdf']},
                'emitter': _combine_emission(export_ctx, None, emitter, backfacing),
            }

    if front['emitter'] != back['emitter']:
        export_ctx.scene_loss('two_sided_emission',
            f'Material "{b_mat.name}": the emission differs '
            'between the front and the back side; exporting '
            'that of the front side.')
    if front['bsdf'] is None or back['bsdf'] is None:
        bsdf = None
    else:
        bsdf = _front_back(front['bsdf'], back['bsdf'])
    if bsdf is None:
        export_ctx.scene_loss('two_sided_material',
            f'Material "{b_mat.name}" differs between the front '
            'and the back side, which can only be exported for '
            'opaque reflective BSDFs; exporting the front side.')
        bsdf = front['bsdf']
    return {'bsdf': bsdf, 'emitter': front['emitter']}


def convert_material(export_ctx, b_mat, *, opaque_film_geometry=False):
    '''Convert a Blender material into {'bsdf': dict,
    'emitter': dict|None}. An unlinked Surface is a black BSDF. A failing
    view-layer override would change the entire scene and can be fatal.'''
    import os
    from ....io.exporter.export_context import ExportLoss

    original = getattr(b_mat, "original", b_mat)
    settings = getattr(original, 'mitsuba', None)
    external = settings and settings.materialx_file
    opaque_film = getattr(settings, 'use_materialx_opaque_film', False)
    previous = getattr(export_ctx, 'current_material_name', None)
    previous_bump = getattr(export_ctx, 'automatic_bump', None)
    export_ctx.automatic_bump = None
    export_ctx.current_material_name = getattr(b_mat, 'name_full', b_mat.name)
    try:
        if opaque_film:
            if not opaque_film_geometry:
                raise ExportLoss('materialx_opaque_film_geometry',
                                 f'Opaque film on "{b_mat.name}" needs a verified flat mesh placement.')
            from .materialx import convert_materialx
            return convert_materialx(export_ctx, b_mat, opaque_film=True)
        if external:
            from .materialx import convert_materialx
            return convert_materialx(export_ctx, b_mat)

        export_ctx.bump_map_correction = getattr(
            getattr(original, 'cycles', None), 'use_bump_map_correction', True)
        if not uses_nodes(b_mat):
            # HSR (ports a6557cd item 8): wrapped in `twosided`. Blender
            # shades a non-node material on BOTH faces; Mitsuba's `diffuse`
            # is one-sided and returns black on a backface. Every other BSDF
            # this module produces for a two-sided Blender material is
            # wrapped -- ERROR_BSDF and FALLBACK_BSDF above, and
            # `convert_principled`'s own `{'type': 'twosided', ...}` -- so a
            # material that does not shade with a node tree was the one route
            # out of here that came back one-sided. (Do not name the
            # deprecated bpy flag in this comment: `tests/unit/test_compat.py`
            # greps the raw source for it and this comment failed that gate.)
            # (`combinators.DEFAULT_BSDF` is bare
            # `diffuse` on purpose: its reflectance is 0.0, so sidedness
            # cannot be observed.)
            return {'bsdf': {
                'type': 'twosided',
                'bsdf': {
                    'type': 'diffuse',
                    'reflectance': export_ctx.spectrum(b_mat.diffuse_color),
                },
            }, 'emitter': None}
        medium_handled = material_id(b_mat, export_ctx) in getattr(export_ctx, 'volume_materials', {})
        ref = surface_ref(b_mat, medium_handled=medium_handled)
        if ref is None:
            if medium_handled:
                # A volume-only material is an index-matched boundary, even
                # at zero density. A black diffuse would block the camera.
                return {'bsdf': {'type': 'null'}, 'emitter': None}
            export_ctx.log(f'Material "{b_mat.name}" has no output node with '
                           'a linked Surface input. Exporting a black BSDF, '
                           'which is what Cycles renders.', 'WARN')
            return {'bsdf': copy.deepcopy(BLACK_BSDF), 'emitter': None}
        from .autobump import automatic_bump, needs_bump
        export_ctx.automatic_bump = automatic_bump(export_ctx, b_mat)
        if export_ctx.automatic_bump is not None:
            export_ctx.uses_displacement_bump = True
        from .visibility import record_fallback, visibility_fallback
        ref, visibility = visibility_fallback(export_ctx, ref)
        from . import skin
        fields = skin.parameters(export_ctx, ref, b_mat, visibility)
        if fields is not None:
            if _uses_backfacing(b_mat.node_tree):
                skin.unsupported(f'Material "{b_mat.name}" combines Skin with Backfacing.')
            from .openpbr import convert_cycles_principled
            result = convert_cycles_principled(export_ctx, ref, owner_local_skin=True)
            if result['emitter'] is not None:
                skin.unsupported(f'Material "{b_mat.name}" combines Skin with emission.')
            result['skin'] = fields
        elif _uses_backfacing(b_mat.node_tree):
            result = _convert_sides(export_ctx, b_mat, ref)
        else:
            result = convert_shader_node(export_ctx, ref)
        if export_ctx.automatic_bump is not None and needs_bump(result.get('emitter')):
            raise ConversionError('Automatic bump has no shading footprint during area sampling.')
        return record_fallback(export_ctx, result, b_mat, visibility)
    except ExportLoss:
        raise
    except Exception as e:
        if opaque_film:
            raise ExportLoss('materialx_opaque_film_profile',
                             f'Opaque film on "{b_mat.name}": {e}') from e
        if os.environ.get('MITSUBA_BLENDER_DEBUG'):
            import traceback
            traceback.print_exc()
        # The UI policy selects a diagnostic or neutral fallback. The
        # scene guard independently controls whether substitution is
        # allowed at all. Escape arbitrary names for the comma-separated
        # list so accepting one broken material cannot hide a second one.
        if b_mat == export_ctx.material_override:
            key = 'material_override_dropped'
        elif external:
            key = 'materialx_surface'
        else:
            reason = 'material_fallback' if isinstance(e, ConversionError) else 'material_error'
            key = f'{reason}/{quote(export_ctx.current_material_name, safe="")}'
        kind = 'an ERROR' if export_ctx.strict else 'a neutral'
        export_ctx.scene_loss(key,
            f'Failed to convert material "{b_mat.name}": {e}. '
            f'Exporting {kind} diffuse fallback.')
        fallback = ERROR_BSDF if export_ctx.strict else FALLBACK_BSDF
        return {'bsdf': copy.deepcopy(fallback), 'emitter': None}
    finally:
        export_ctx.current_material_name = previous
        export_ctx.automatic_bump = previous_bump

def add_material_to_dict(export_ctx, mat_id, bsdf, emitter):
    '''Store a converted BSDF/emitter pair in the scene dict, in the layout
    the shape exporter expects: the BSDF under mat_id, mixed pairs in the
    exported materials cache.'''
    from .autobump import store_material
    store_material(export_ctx, bsdf, mat_id)
    if emitter is None:
        return
    export_ctx.exported_mats[mat_id] = {'bsdf': mat_id, 'emitter': emitter}


def export_material(export_ctx, b_mat, *, opaque_film_geometry=False):
    '''Convert a Blender material and store it in the scene dict, once per
    material name.'''
    if b_mat is None:
        return
    mat_id = material_id(b_mat, export_ctx)
    if export_ctx.data_get(mat_id) is not None \
            or mat_id in export_ctx.exported_mats:
        return
    reflectances = getattr(export_ctx, 'measured_reflectances', None)
    if reflectances is not None:
        reflectances.check_material(b_mat)
    result = convert_material(export_ctx, b_mat, opaque_film_geometry=opaque_film_geometry)
    if reflectances is not None:
        reflectances.bind(b_mat, export_ctx.sanitize(mat_id), result)
    if 'skin' in result:
        export_ctx.skin_materials[mat_id] = result['skin']
    if 'ray_visibility' in result:
        export_ctx.material_ray_visibility[mat_id] = result['ray_visibility']
    add_material_to_dict(export_ctx, mat_id, result['bsdf'],
                         result['emitter'])


# Converter modules register themselves when imported
for _module in pkgutil.iter_modules(__path__):
    if not _module.name.startswith('_'):
        importlib.import_module(f'.{_module.name}', __name__)
