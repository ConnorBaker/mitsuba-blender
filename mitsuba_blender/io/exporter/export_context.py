import os
from collections import OrderedDict

from mathutils import Matrix


class ExportLoss(RuntimeError):
    """A scene setting would change during conversion."""

    def __init__(self, key, message):
        self.key = key
        super().__init__(f"{message}\n  loss key: {key!r}\n"
                         f"  To accept this change set MITSUBA_BLENDER_ALLOW_LOSS={key}.")


def ALLOWED_LOSSES():
    """Read concrete scene-loss keys at export time, as in the HSR runner."""
    keys = os.environ.get('MITSUBA_BLENDER_ALLOW_LOSS', '').split(',')
    return {key.strip() for key in keys if key.strip()}


class ExportContext:
    '''
    Export Context
    '''

    # Subfolders of the export directory receiving textures and LUTs
    TEXTURES_FOLDER = 'textures'
    LUTS_FOLDER = 'luts'
    # Every exported mesh and hair particle system is appended to one of
    # these ``.packed`` containers next to the scene file, and the shapes
    # reference their entry by index
    PACKED_NAME = 'meshes.packed'
    CURVES_PACKED_NAME = 'curves.packed'

    def __init__(self):
        self.scene_data = OrderedDict([('type','scene')])
        self.warnings = [] # Messages of WARN or ERROR level, for reporting after the export
        self.accepted_losses = {}
        self.counter = 0 # Counter to create unique IDs.
        # Materials with both a BSDF and an emitter, as
        # {mat_id: {'bsdf': bsdf_id, 'emitter': emitter_dict}}; shapes
        # using them need two references
        self.exported_mats = {}
        self.named_color_attributes = {}
        self.skin_materials = {}
        self.skin_owner = None
        # Material id -> id of its variant for shapes that only camera rays see
        self.primary_materials = {}
        # BSDF id -> id of its wrapper for shapes that shadow rays ignore
        self.shadowless_materials = {}
        self.material_ray_visibility = {}
        self.camera_hidden_emitters = []
        # (owner name, output name) of the Light Path outputs reported as
        # replaced by a constant
        self.light_path_warnings = set()
        # Value of the Geometry node's Backfacing output while a material
        # is converted once per side; None outside of that
        self.backfacing = None
        # Wrap meshes whose material displaces in the displace shape
        # (see convert.export.materials.displacement)
        self.export_displacement = True
        # Material ID -> its displacement dict, or None
        self.displacements = {}
        self.automatic_bump = None
        self.uses_displacement_bump = False
        # Unspecialized BOTH materials are not loadable Mitsuba plugins.
        self.bump_templates = {}
        self.export_ids = False # Export Object IDs in the XML file
        # The Cycles corner split also preserves openings in concave faces.
        # Keep the faster fan available independently of the surface model.
        self.blender_triangulation = True
        # Add the filmic post-processing stage to the film so that the
        # scene's color management (view transform, look, exposure, gamma,
        # curves) is applied to 8-bit output
        self.bake_display_transform = True
        # Shared .packed containers of the exported meshes and curves, and
        # their entry counts
        self.packed_file = None
        self.packed_count = 0
        self.curves_file = None
        self.curves_count = 0
        # Blender lights with a radius, keyed by visibility class; each
        # class becomes one cycles_lights shape (see finalize_lights)
        self.cycles_lights = OrderedDict()
        self.shadowless_lights = []  # (area emitter, light name) to recheck after media export
        self.bounce_limited_lights = []
        self.flat_emissive_meshes = []
        self.finite_suns = []
        self.finite_spots = []
        # Parsed IES profiles by source file or text block, None for
        # profiles that failed to load (see convert.export.lights)
        self.ies_profiles = {}
        # All the args defined below are set in the Converter
        self.directory = ''
        self.axis_mat = Matrix() # Coordinate shift
        self.deg = None # Dependency graph
        self.strict = True
        self.render = False
        self.blender_result = False
        self.fail_on_scene_loss = False
        self.material_override = None
        self.transparent_film = False
        self.motion = None
        self.use_cycles_surface = False
        self.use_cycles_ribbons = False
        self.bump_map_correction = True

    def begin_conversion(self, depsgraph, blender_result, fail_on_scene_loss):
        """Reset per-export state without invalidating the caller's context."""
        if self.deg is not None:
            self.finalize_packed()
            self.scene_data = OrderedDict(type='scene')
            self.warnings = []
            self.accepted_losses = {}
            self.counter = self.packed_count = self.curves_count = 0
            self.exported_mats.clear()
            self.named_color_attributes.clear()
            self.skin_materials.clear()
            self.skin_owner = None
            self.primary_materials.clear()
            self.shadowless_materials.clear()
            self.material_ray_visibility.clear()
            self.camera_hidden_emitters.clear()
            self.light_path_warnings.clear()
            self.displacements.clear()
            self.automatic_bump = None
            self.uses_displacement_bump = False
            self.bump_templates.clear()
            self.cycles_lights.clear()
            self.shadowless_lights.clear()
            self.bounce_limited_lights.clear()
            self.flat_emissive_meshes.clear()
            self.finite_suns.clear()
            self.finite_spots.clear()
            self.ies_profiles.clear()
            self.__dict__.pop('exported_images', None)
            self.material_override = None
            self.transparent_film = False
        self.directory = os.path.abspath(self.directory)
        self.deg = depsgraph
        self.blender_result = blender_result
        self.fail_on_scene_loss = fail_on_scene_loss

    def _open_container(self, name):
        import mitsuba as mi
        if self.directory:
            os.makedirs(self.directory, exist_ok=True)
        return mi.PackedFile(os.path.join(self.directory, name))

    def add_packed_mesh(self, mi_mesh):
        '''Append a mesh to the scene's shared .packed container, returning
        the entry index that a shape entry references it by.'''
        if self.packed_file is None:
            self.packed_file = self._open_container(self.PACKED_NAME)
        mi_mesh.write_packed(self.packed_file)
        self.packed_count += 1
        return self.packed_count - 1

    def add_packed_curves(self, name, points, offsets):
        '''Append a curve entry to the scene's curve container, returning
        the entry index that a curve shape references it by.

        ``points`` is a float32 array of shape (P, 4) holding the position
        and radius of every control point, and ``offsets`` a uint32 array
        with the first control point index of each curve followed by P. The
        entry layout is documented in the Mitsuba file format reference.
        '''
        import struct
        if self.curves_file is None:
            self.curves_file = self._open_container(self.CURVES_PACKED_NAME)
        pf = self.curves_file
        pf.begin(name)
        pf.stream().write(b'CURV' + struct.pack('<III', 1, len(offsets) - 1,
                                                len(points)))
        pf.write_array(offsets.tobytes())
        pf.write_array(points.tobytes())
        self.curves_count += 1
        return self.curves_count - 1

    def finalize_packed(self):
        '''Close the shared containers, which writes the dictionary that
        the plugins need to locate an entry.'''
        for attr in ('packed_file', 'curves_file'):
            pf = getattr(self, attr)
            if pf is not None:
                pf.close()
                setattr(self, attr, None)

    def packed_filename(self):
        '''Relative path that the mesh shape entries reference.'''
        return self.PACKED_NAME

    def curves_filename(self):
        '''Relative path that the curve shape entries reference.'''
        return self.CURVES_PACKED_NAME

    def mark_camera_hidden_emitter(self, shape, instance):
        """Keep real delta bounces distinct from the camera and null crossings."""
        if (shape.get('visibility') != 'secondary'
                or not getattr(self, 'use_cycles_path', False)
                or not getattr(self, 'use_cycles_surface', False)):
            return
        obj = instance.object
        placement = instance.parent if instance.is_instance else obj
        flags = ('visible_glossy', 'visible_transmission', 'visible_diffuse',
                 'visible_volume_scatter')
        if (obj.visible_camera or placement is None or
                not all(getattr(obj, flag, False) and getattr(placement, flag, False)
                        for flag in flags)):
            return
        if shape['type'] == 'cycles_lights':
            # Per-light marker. Do not split a group or alter its selection PDF.
            shape['visible_camera'] = False
        else:
            self.camera_hidden_emitters.append(shape)

    def add_cycles_light(self, params):
        '''Queue one light of the cycles_lights shape (a dict with the
        entries p, r, power, for spots dir, angle and blend, and for lights
        with an IES profile frame and ies, the latter a dict with the
        entries table, columns and range).'''
        visibility = params.get('visibility', 'all')
        self.cycles_lights.setdefault(visibility, []).append(params)

    def apply_light_shadow_setting(self, emitter, name, nee_only):
        import mitsuba as mi
        integrator = getattr(self, 'shader_integrator', {}).get('type')
        flags = getattr(mi, 'EmitterFlags', None)
        if (emitter is None or not hasattr(flags, 'NoShadow') or
                (nee_only and not hasattr(flags, 'NoBsdfSampling')) or
                integrator not in ('path', 'direct')):
            self.scene_loss('light_shadow',
                            f'Light "{name}" disables shadows. Only compatible Area emitters '
                            'with the native path or direct integrator support this setting.')
            return
        emitter['cast_shadow'] = False
        if nee_only:
            emitter['nee_only'] = True
        self.shadowless_lights.append((emitter, name))

    def apply_light_bounce_limit(self, emitter, name, max_bounces):
        import mitsuba as mi
        if not hasattr(mi.EmitterFlags, 'NeeBounceLimit'):
            self.scene_loss('light_bounce_limit',
                            f'Light "{name}" has a Cycles bounce limit, which this '
                            'Mitsuba build cannot preserve.')
            return
        emitter['max_nee_bounces'] = max_bounces
        self.bounce_limited_lights.append((emitter, name))

    def authored_flat_lights(self):
        scene = getattr(self.deg, 'scene_eval', None)
        return (getattr(self, 'use_cycles_path', False)
                and not getattr(getattr(scene, 'cycles', None), 'use_light_tree', True))

    def finalize_lights(self):
        '''Add the queued lights to the scene dict as one cycles_lights
        shape per visibility class, numbering their properties. Lights of
        a shape that use the same IES table share one profile entry.'''
        # Volume export may upgrade the original path integrator in place.
        integrator = getattr(self, 'shader_integrator', {}).get('type')
        if integrator not in ('path', 'direct'):
            for emitter, name in self.shadowless_lights:
                self.scene_loss('light_shadow', f'Light "{name}" disables shadows, but '
                                f'the final integrator {integrator!r} cannot preserve the setting.')
                emitter.pop('cast_shadow')
                emitter.pop('nee_only', None)
        if integrator not in ('path', 'direct', 'volpath', 'volpathmis'):
            for emitter, name in self.bounce_limited_lights:
                self.scene_loss('light_bounce_limit', f'Light "{name}" has a Cycles bounce limit, '
                                f'which the final integrator {integrator!r} cannot preserve.')
                emitter.pop('max_nee_bounces')
        self.shadowless_lights.clear()
        self.bounce_limited_lights.clear()
        if (self.finite_spots and integrator == 'path' and getattr(self, 'use_cycles_path', False)
                and not getattr(self, 'reconstruct_rgb_spectra', False)):
            import mitsuba as mi

            # A spectral export may still be assembled in RGB. Enable
            # interior emission only for a Cycles surface path in RGB.
            if mi.variant() == 'cuda_ad_rgb' and hasattr(mi.EmitterFlags, 'CyclesSpotInterior'):
                for spot in self.finite_spots:
                    spot['cycles_spot_interior'] = True
        self.finite_spots.clear()
        if (len(self.finite_suns) == 1 and integrator == 'path'
                and self.use_cycles_path and not self.transparent_film):
            import mitsuba as mi

            if mi.variant() == 'cuda_ad_rgb' and hasattr(mi.EmitterFlags, 'FiniteDisk'):
                sun, visibility = self.finite_suns[0]
                sun['finite_disk_mis'] = True
                if visibility != 'all':
                    sun['visibility'] = visibility
        self.finite_suns.clear()
        scene = getattr(self.deg, 'scene_eval', None)
        cycles = getattr(scene, 'cycles', None)
        use_light_tree = getattr(cycles, 'use_light_tree', True)
        from ...convert.export.lights import exclude_lamp_shadow

        for visibility, lights in self.cycles_lights.items():
            shape = {'type': 'cycles_lights'}
            if not use_light_tree:
                shape['light_selection'] = 'uniform'
            if visibility != 'all':
                shape['visibility'] = visibility
            if visibility == 'secondary' and all(
                    light.get('visible_camera') is False for light in lights):
                self.camera_hidden_emitters.append(shape)
            exclude_lamp_shadow(shape)
            profiles = OrderedDict()
            for i, light in enumerate(lights):
                for key in ('p', 'r', 'power', 'dir', 'angle', 'blend',
                            'frame', 'distance_exponent', 'distance_smooth', 'max_nee_bounces'):
                    if key in light:
                        shape[f'{key}{i}'] = light[key]
                if 'ies' in light:
                    ies = light['ies']
                    key = (ies['table'], ies['columns'], ies['range'])
                    shape[f'profile{i}'] = profiles.setdefault(key,
                                                               len(profiles))
            for k, (table, columns, bounds) in enumerate(profiles):
                shape[f'ies{k}'] = table
                shape[f'ies_columns{k}'] = columns
                shape[f'ies_range{k}'] = bounds
            name = f'emit-cycles_lights-{visibility}' if self.export_ids else ''
            self.data_add(shape, name=name)
        self.cycles_lights.clear()
        if self.flat_emissive_meshes:
            from ...convert.export.flat_light_distribution import apply_flat_emitter_weights
            apply_flat_emitter_weights(self.scene_data, self.flat_emissive_meshes)
            self.flat_emissive_meshes.clear()
        # Media export can replace the path integrator. Only make this
        # substitution once the final integrator and NEE policy are known.
        if self.camera_hidden_emitters and integrator == 'path':
            import mitsuba as mi

            if (hasattr(getattr(mi, 'RayMask', None), 'Camera')
                    and hasattr(mi.Shape, 'visibility_mask')):
                for shape in self.camera_hidden_emitters:
                    if not shape.get('emitter', {}).get('nee_only', False):
                        del shape['visibility']
                        shape['visible_camera'] = False
        self.camera_hidden_emitters.clear()

    def sanitize(self, name):
        '''
        Sanitize a name to be used in the scene dict.
        The parser class of Mitsuba does not accept dots in the names.
        '''
        return name.replace('.', '_')

    def create_ref(self, name):
        '''
        Create a reference dict pointing to the given name,
        after sanitizing it.
        '''
        return {
            'type': 'ref',
            'id': self.sanitize(name)
        }

    def data_add(self, mts_dict, name=''):
        '''
        Function to add new elements to the scene dict. The element is a
        plugin dict. If a name is provided it will be used as the key of
        the element. Otherwise the Id of the element is used if it exists
        or a new key is generated incrementally.
        '''
        if mts_dict is None or (isinstance(mts_dict, dict)
                                and 'type' not in mts_dict):
            self.log('Skipping scene dict entry "%s" without a plugin '
                     'type: %r' % (name, mts_dict), 'WARN')
            return

        if not name:
            if isinstance(mts_dict, dict) and 'id' in mts_dict:
                name = mts_dict['id']
                #remove the corresponding entry
                del mts_dict['id']
            else:
                name = 'elm__%i' % self.counter

        # Sanitize name
        self.scene_data.update([(self.sanitize(name), mts_dict)])
        self.counter += 1

    def data_get(self, name):
        key = self.sanitize(name)
        return self.scene_data.get(key, self.bump_templates.get(key))

    def scene_loss(self, key, message):
        self.report_scene_loss(key, message, self.fail_on_scene_loss)

    def report_scene_loss(self, key, message, fail_on_loss):
        """Keep the material conversion policy separate from scene settings."""
        if key in ALLOWED_LOSSES():
            self.accepted_losses[key] = self.accepted_losses.get(key, 0) + 1
        elif fail_on_loss:
            raise ExportLoss(key, message)
        self.log(f'[{key}] {message}', 'WARN')

    def log(self, message, level='INFO'):
        '''
        Log something using mitsuba's logging API. Messages of WARN or
        ERROR level are also collected in self.warnings so they can be
        reported once the export has finished.

        Params
        ------

        message: What to write
        level: Level of logging
        '''
        from mitsuba import Log, LogLevel
        if level in ('WARN', 'ERROR'):
            self.warnings.append(message)
        log_level = {
            'DEBUG': LogLevel.Debug,
            'INFO': LogLevel.Info,
            'WARN': LogLevel.Warn,
            'ERROR': LogLevel.Error,
            'TRACE': LogLevel.Trace
            }
        if level not in log_level:
            raise ValueError("Invalid logging level '%s'!" % level)
        Log(log_level[level], message)

    def spectrum(self, value):
        '''
        Format a float or RGB(A) value as an rgb spectrum for the scene
        dict. An alpha component is dropped.
        '''
        if isinstance(value, (float, int)):
            return {'type': 'rgb', 'value': float(value)}
        value = list(value)
        if len(value) in (3, 4) and \
                all(isinstance(x, (float, int)) for x in value):
            return {'type': 'rgb', 'value': value[:3]}
        raise ValueError('Expected a float or a 3/4-component sequence, '
                         'got: %s' % (value,))

    def transform_matrix(self, matrix):
        '''
        Apply coordinate shift and convert to a mitsuba Transform 4f
        '''
        from mitsuba import ScalarTransform4f
        if len(matrix) == 4:
            mat = self.axis_mat @ matrix
        else: #3x3
            mat = matrix.to_4x4()
        return ScalarTransform4f(list([list(x) for x in mat]))
