"""Inventory active Cycles shader connections without exporting or rendering.

Run inside Blender with a loaded file and pass -- --out scene.json. Reachability
is structural. Enabled branches are included regardless of their numeric weights.
The script records authored material slots and camera bounds before render-time
tessellation, dependency-graph instancing, occlusion or displacement.
"""

import argparse
import json
import math
import sys
from pathlib import Path


def simple(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if hasattr(value, 'name_full'):
        return value.name_full
    try:
        return [simple(x) for x in value]
    except TypeError:
        return type(value).__name__


def attributes(owner, names):
    return {k: simple(getattr(owner, k)) for k in names.split() if hasattr(owner, k)}


def settings(node):
    result = attributes(node, """
        blend_type data_type factor_mode operation interpolation_type
        use_clamp clamp_factor clamp_result invert invert_y invert_x
        distribution subsurface_method component space vector_type uv_map
        projection projection_blend interpolation extension from_instancer
        attribute_type attribute_name layer_name gradient_type noise_type
        noise_dimensions normalize voronoi_dimensions feature distance
        wave_type bands_direction rings_direction wave_profile object
        convert_from convert_to rotation_type samples inside include_local
        only_local target is_active_output
    """)
    image = getattr(node, 'image', None)
    if image:
        result['image'] = attributes(image, 'name_full size source alpha_mode')
        result['image']['space'] = image.colorspace_settings.name
    if hasattr(node, 'color_ramp'):
        ramp = node.color_ramp
        result['ramp'] = attributes(ramp, 'interpolation color_mode hue_interpolation')
        result['ramp']['elements'] = [[x.position, simple(x.color)] for x in ramp.elements]
    if hasattr(node, 'mapping') and hasattr(node.mapping, 'curves'):
        result['mapping'] = attributes(node.mapping, 'extend use_clip black_level white_level')
        result['mapping']['curves'] = [
            [[simple(p.location), p.handle_type] for p in c.points] for c in node.mapping.curves]
    return result


def shader_tree(tree):
    """Walk from the active output. Keep separate paths for instances of shared groups."""
    if tree is None:
        return {'nodes': [], 'issues': [], 'tree': 'none'}
    output = tree.get_output_node('CYCLES')
    if output is None:
        return {'nodes': [], 'issues': [], 'tree': 'no active output'}
    records, visited, issues = {}, set(), []

    def path(stack, node):
        return tuple(n.name for n in stack) + (node.name,)

    def link(socket):
        return next((item for item in socket.links if not item.is_muted), None)

    def follow(stack, socket):
        connection = link(socket)
        if not connection:
            return
        if not connection.is_valid:
            issues.append(['invalid link', path(stack, socket.node), socket.identifier])
            return
        visit(stack, connection.from_node, connection.from_socket)

    def counterpart(source, node, target):
        socket = next((s for s in target.inputs if s.identifier == source.identifier), None)
        if socket is not None:
            return socket
        index = list(node.outputs).index(source)
        return target.inputs[index] if index < len(target.inputs) else None

    def visit(stack, node, source):
        key = path(stack, node)
        socket_id = source.identifier if source is not None else None
        if (key, socket_id) in visited:
            return
        visited.add((key, socket_id))
        # A group instance gets a record for its interface and one record
        # per reachable internal node. Only connected output paths are followed.
        if key not in records:
            inputs = {}
            for socket in node.inputs:
                if not socket.enabled or getattr(socket, 'is_unavailable', False):
                    continue
                connection = link(socket)
                if connection:
                    inputs[socket.identifier] = {
                        'node': connection.from_node.name, 'out': connection.from_socket.identifier}
                elif hasattr(socket, 'default_value'):
                    inputs[socket.identifier] = simple(socket.default_value)
            records[key] = {'path': key, 'type': node.bl_idname, 'mute': node.mute,
                            'settings': settings(node), 'inputs': inputs, 'outputs': {}}
        record = records[key]
        if source is not None:
            record['outputs'][socket_id] = simple(getattr(source, 'default_value', None))
        if node.mute:
            internal = next((item for item in node.internal_links if item.to_socket == source), None)
            if internal:
                follow(stack, internal.from_socket)
        elif node.type == 'GROUP':
            if node in stack:
                issues.append(['cyclic group', key])
                return
            group = node.node_tree
            active = next((n for n in group.nodes if n.type == 'GROUP_OUTPUT'
                           and n.is_active_output), None) if group else None
            socket = counterpart(source, node, active) if active else None
            if socket is None:
                issues.append(['missing group output', key, socket_id])
                return
            record['settings']['group'] = group.name_full
            follow(stack + (node,), socket)
        elif node.type == 'GROUP_INPUT':
            socket = counterpart(source, node, stack[-1]) if stack else None
            if socket is not None:
                follow(stack[:-1], socket)
            else:
                issues.append(['missing group input', key, socket_id])
        else:
            for socket in node.inputs:
                unused_color = (node.type == 'TEX_CHECKER' and socket_id == 'Fac'
                                and socket.identifier in ('Color1', 'Color2'))
                if socket.identifier in record['inputs'] and not unused_color:
                    follow(stack, socket)

    visit((), output, None)
    return {'tree': tree.name_full, 'nodes': list(records.values()), 'issues': issues}


def object_settings(scene, obj):
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    info = attributes(obj, 'type hide_render visible_camera visible_shadow instance_type')
    info['data'] = getattr(obj.data, 'name_full', None)
    info['materials'] = [s.material.name_full if s.material else None for s in obj.material_slots]
    info['modifiers'] = [attributes(m, """
        name type show_render subdivision_type levels render_levels use_adaptive_subdivision
        adaptive_space adaptive_pixel_size adaptive_object_edge_length uv_smooth boundary_smooth
    """) for m in obj.modifiers]
    if obj.type == 'MESH':
        info['faces'] = len(obj.data.polygons)
        info['uv'] = [attributes(u, 'name active_render') for u in obj.data.uv_layers]
    if scene.camera and scene.camera.data.type in {'PERSP', 'ORTHO'} and obj.bound_box:
        corners = [world_to_camera_view(scene, scene.camera, obj.matrix_world @ Vector(p))
                   for p in obj.bound_box]
        info['bounds_ndc'] = [[simple(fn(p[k] for p in corners)) for k in range(3)]
                              for fn in (min, max)]
    return info


def capture():
    import bpy
    scene = bpy.context.scene
    report = {
        'version': bpy.app.version_string,
        'file': bpy.path.basename(bpy.data.filepath),
        'scene': scene.name_full,
        'frame': scene.frame_current,
        'camera': getattr(scene.camera, 'name_full', None),
        'cycles': attributes(getattr(scene, 'cycles', None),
                             'dicing_rate max_subdivisions dicing_camera'),
        'objects': {obj.name_full: object_settings(scene, obj) for obj in scene.objects},
        'owners': [],
    }
    for kind, blocks in [('material', bpy.data.materials), ('light', bpy.data.lights),
                         ('world', [scene.world] if scene.world else [])]:
        for block in blocks:
            record = attributes(block, """
                name_full users displacement_method max_vertex_displacement surface_render_method
                use_backface_culling type energy exposure normalize use_temperature temperature
                color size size_y spot_size spot_blend spread angle shadow_soft_size
            """)
            record['cycles'] = attributes(getattr(block, 'cycles', None),
                                          'emission_sampling use_bump_map_correction')
            record['kind'] = kind
            record.update(shader_tree(getattr(block, "node_tree", None)))
            report['owners'].append(record)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    data = capture()
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False, ensure_ascii=False)
        stream.write('\n')
    print('SCENE_MATERIAL_AUDIT', data['version'], data['file'],
          len(data['objects']), 'objects', len(data['owners']), 'owners',
          sum(len(row['issues']) for row in data['owners']), 'issues')
