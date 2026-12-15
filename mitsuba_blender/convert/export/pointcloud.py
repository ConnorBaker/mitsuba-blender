"""Export ordinary Blender points as opaque spheres on CUDA."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ...compat import uses_nodes
from . import placement_holdout


RAY_FLAGS = ('visible_camera', 'visible_diffuse', 'visible_glossy',
             'visible_transmission', 'visible_shadow', 'visible_volume_scatter', 'visible_raycast')


class UnsupportedPointCloud(ValueError):
    """An ordinary point cloud requests semantics outside the sphere path."""


def _sphere_records(centers, radii, transform):
    if (centers.shape != (len(radii), 3) or radii.ndim != 1 or not len(radii)
            or transform.shape != (4, 4)
            or not np.isfinite(centers).all() or not np.isfinite(radii).all()
            or not np.isfinite(transform).all()):
        raise UnsupportedPointCloud('Invalid point positions, radii or transform.')

    linear = transform[:3, :3]
    gram = linear.T @ linear
    scale_squared = float(np.trace(gram) / 3)
    if (not np.isfinite(scale_squared) or scale_squared <= 0.
            or not np.allclose(gram / scale_squared, np.eye(3), atol=1e-6, rtol=1e-6)):
        raise UnsupportedPointCloud('The sphere export requires uniform scale without shear.')
    radii = radii.astype(np.float64) * np.sqrt(scale_squared)
    world = centers @ linear.T + transform[:3, 3]
    largest = np.finfo(np.float32).max / 4.
    largest_radius = np.sqrt(np.finfo(np.float32).max) / 4.
    if np.any(radii < 1e-6) or np.any(radii > largest_radius) or np.any(np.abs(world) > largest):
        raise UnsupportedPointCloud('Sphere positions or radii exceed the PLY precision range.')

    center32 = world.astype(np.float32)
    log_radii = np.log(radii).astype(np.float32)
    packed_radii = np.maximum(np.exp(log_radii), np.float32(1e-6))[:, None]
    if np.any(center32 + packed_radii <= center32) or np.any(center32 - packed_radii >= center32):
        raise UnsupportedPointCloud('A sphere radius is unresolved at its packed position.')

    # The Mitsuba ellipsoids PLY reader expects logarithmic scales and wxyz
    # quaternions. Bake the evaluated placement and make every ellipsoid
    # isotropic. Its analytic intersection culls the rear of the sphere.
    records = np.zeros((len(radii), 13), dtype='<f4')
    records[:, :3] = center32
    records[:, 6:9] = log_radii[:, None]
    records[:, 9] = 1.
    return records


def _write_spheres(directory, records):
    fields = ('x', 'y', 'z', 'nx', 'ny', 'nz', 'scale_0', 'scale_1', 'scale_2',
              'rot_0', 'rot_1', 'rot_2', 'rot_3')
    header = ('ply\nformat binary_little_endian 1.0\n'
              f'element vertex {len(records)}\n'
              + ''.join(f'property float {field}\n' for field in fields)
              + 'end_header\n').encode('ascii')
    payload = memoryview(records).cast('B')
    digest = sha256(header)
    digest.update(payload)
    name = f'points-{digest.hexdigest()}.ply'
    directory = Path(directory) / 'pointclouds'
    directory.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=directory, prefix='.points-', delete=False) as temp:
            temp_path = Path(temp.name)
            temp.write(header)
            temp.write(payload)
        temp_path.replace(directory / name)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return f'pointclouds/{name}'


def _material(ctx, obj):
    material = ctx.material_override
    if material is None and len(obj.material_slots):
        # Cycles 5.3 assigns ordinary points to material slot zero.
        material = obj.material_slots[0].material
    if material is None:
        raise UnsupportedPointCloud('An unset material uses the Cycles default Principled shader. '
                                    'Assign a smooth Diffuse BSDF explicitly.')

    # The shared material converter uses the external graph before it reads
    # Blender nodes. In particular, OpenPBR can install a medium that this
    # sphere path does not attach to the shape.
    settings = getattr(material.original, 'mitsuba', None)
    if getattr(settings, 'materialx_file', ''):
        raise UnsupportedPointCloud('MaterialX overrides are unsupported on point-cloud spheres.')
    output = material.node_tree.get_output_node('CYCLES') if uses_nodes(material) else None
    if output is not None:
        surface = output.inputs['Surface']
        if (len(surface.links) == 1 and not output.inputs['Volume'].is_linked
                and not output.inputs['Displacement'].is_linked):
            link = surface.links[0]
            node = link.from_node
            if (link.is_valid and not link.is_muted
                    and node.type == 'BSDF_DIFFUSE' and not node.mute
                    and not any(socket.is_linked for socket in node.inputs)
                    and node.inputs['Roughness'].default_value == 0.):
                return material
    raise UnsupportedPointCloud('Expected a directly connected smooth Diffuse BSDF.')


def _require_cuda_spheres():
    import mitsuba as mi

    if (mi.variant() != 'cuda_ad_rgb' or
            mi.PluginManager.instance().plugin_type('ellipsoids') != mi.ObjectType.Shape):
        raise UnsupportedPointCloud('Sphere export requires the CUDA RGB ellipsoids shape.')


def export_spheres(ctx, instance, parent):
    from .mesh import material_refs, read_attribute

    obj = instance.object
    data = obj.data
    if getattr(data, 'type', 'POINTS') != 'POINTS':
        raise UnsupportedPointCloud('Gaussian splats require a separate intersection and shading model.')
    _require_cuda_spheres()
    if ctx.motion is not None:
        raise UnsupportedPointCloud('Point-cloud motion blur is unsupported.')
    for source in (obj, parent):
        if source is None:
            continue
        if not all(getattr(source, flag, True) for flag in RAY_FLAGS):
            raise UnsupportedPointCloud('Sphere export requires visibility to all ray types.')
        layer = ctx.deg.view_layer
        if (placement_holdout(source, layer) or source.is_shadow_catcher
                or source.original.indirect_only_get(view_layer=layer)):
            raise UnsupportedPointCloud('Point-cloud mattes and indirect-only collections are unsupported.')

    count = len(data.points)
    xyz = read_attribute(data, 'position', 'vector', np.float32, count * 3,
                         legacy=(data.points, 'co')).reshape(count, 3)
    radius_attr = data.attributes.get('radius')
    if radius_attr is not None and (radius_attr.domain != 'POINT' or radius_attr.data_type != 'FLOAT'):
        raise UnsupportedPointCloud('Expected a float radius on the point domain.')
    radii = read_attribute(data, 'radius', 'value', np.float32, count)
    if radii is None:
        radii = np.full(count, 0.01, dtype=np.float32)
    records = _sphere_records(xyz, radii, np.asarray(ctx.axis_mat @ instance.matrix_world,
                                                    dtype=np.float64))
    material = _material(ctx, obj)
    bsdf, emitter = material_refs(ctx, material, has_uvs=False)
    if emitter is not None:
        raise UnsupportedPointCloud('The analytic ellipsoid shape cannot sample emitted light.')
    entry = {'type': 'ellipsoids',
             'filename': _write_spheres(ctx.directory, records),
             'extent': 1., 'bsdf': ctx.create_ref(bsdf)}
    name = f'points-{obj.name_full}' if ctx.export_ids and not instance.is_instance else None
    ctx.data_add(entry, name=name)
