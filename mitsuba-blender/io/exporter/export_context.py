from collections import OrderedDict
import os
from shutil import copy2
from numpy import pi

from mathutils import Matrix

import bpy

class ExportLoss(RuntimeError):
    """Raised when export would silently change the scene.

    Every one of mitsuba-blender's degradation paths -- get_dummy_material(), the dropped
    world, the dropped light, the ignored shadow_soft_size, the discarded UV layers --
    previously logged a WARN and continued. Each renders a DIFFERENT SCENE and exits 0,
    which is indistinguishable from success in any automated comparison.
    """


def ALLOWED_LOSSES():
    """Losses the caller has explicitly accepted, from MITSUBA_BLENDER_ALLOW_LOSS.

    A whitelist of concrete keys, never a category: a category-level opt-in is how an
    unnoticed loss gets in, because the caller allows the one they know about and silently
    inherits the ones they do not.
    """
    raw = os.environ.get('MITSUBA_BLENDER_ALLOW_LOSS', '')
    return {t.strip() for t in raw.split(',') if t.strip()}


texture_exts = {
    'BMP': '.bmp',
    'HDR': '.hdr',
    'JPEG': '.jpg',
    'JPEG2000': '.jpg',
    'PNG': '.png',
    'OPEN_EXR': '.exr',
    'OPEN_EXR_MULTILAYER': '.exr',
    'TARGA': '.tga',
    'TARGA_RAW': '.tga',
}

convert_format = {
    'CINEON': 'EXR',
    'DPX': 'EXR',
    'TIFF': 'PNG',
    'IRIS': 'PNG'
}

class ExportedMaterialsCache:
    '''
    Store a list of the exported materials, that have both a BSDF and an emitter
    We need it to add 2 refs to each shape using this material
    This is useless when a material is only one bsdf/emitter, so we won't add those.
    '''
    def __init__(self):
        self.mats = {} # the mixed materials (1 BSDF, 1 emitter)

    def add_material(self, mat_dict, mat_id):
        """
        Store a dict containing one ref to a bsdf and one emitter

        mat_dict: {'emitter':emitter_dict, 'bsdf': bsdf_id}
        mat_id: id of the blender material that encapsulates all these
        """
        self.mats[mat_id] = mat_dict

    def has_mat(self, mat_id):
        """
        Determine if the given material is in the cache or not
        """
        return mat_id in self.mats.keys()

class Files:
    MAIN = 0
    MATS = 1
    GEOM = 2
    EMIT = 3
    CAMS = 4
    #TODO: Volumes

class ExportContext:
    '''
    Export Context
    '''

    def __init__(self):
        self.accepted_losses = {}
        self.scene_data = OrderedDict([('type','scene')])
        self.counter = 0 # Counter to create unique IDs.
        self.exported_mats = ExportedMaterialsCache()
        # HSR: ray-visibility bits a MATERIAL implies for the shapes that carry it.
        #
        # Blender's Light Path idiom ("this shader for these ray types, invisible for the
        # rest") is written in the material but is a property of the SHAPE in Mitsuba, so the
        # two have to be carried across the boundary between converting a material and
        # building the shape that references it. `_pending_ray_visibility` is filled by the
        # material converter and drained by `export_material` into `material_ray_visibility`,
        # keyed by material id, which `geometry.export_object` then merges into the shape.
        #
        # A shape is split PER MATERIAL SLOT, so this is finer-grained than Blender's own
        # per-object switches and needs no conflict resolution: the glass slot of a window
        # object becomes invisible to shadow rays while its aluminium frame slot does not.
        self._pending_ray_visibility = {}
        self.material_ray_visibility = {}
        self.export_ids = False # Export Object IDs in the XML file
        self.exported_ids = set()
        # All the args defined below are set in the Converter
        self.directory = ''
        self.axis_mat = Matrix() # Coordinate shift
        self.deg = None # Dependency graph
        self.subfolders = {
            'texture': 'textures',
            'emitter': 'textures',
            'shape': 'meshes',
            'spectrum': 'spectra'
        }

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

    def begin_ray_visibility(self):
        """Start collecting the ray-visibility bits implied by one material's node graph."""
        self._pending_ray_visibility = {}

    def add_ray_visibility(self, flags):
        """Record that this material makes its shape invisible to some ray types.

        Conflicting demands within ONE material graph are a contradiction rather than a
        precedence question -- two Light Path mixes nested so that a ray type is both
        transparent and shaded has no single answer -- so they are refused rather than
        resolved by whichever converter ran last.
        """
        for flag, value in flags.items():
            previous = self._pending_ray_visibility.get(flag)
            if previous is not None and previous != value:
                raise NotImplementedError(
                    "This material asks for '%s' to be both %s and %s. Nested Light Path "
                    "mixes that disagree about a ray type have no single shape-level "
                    "answer." % (flag, previous, value))
            self._pending_ray_visibility[flag] = value

    def end_ray_visibility(self):
        """Take what was collected, and reset."""
        flags, self._pending_ray_visibility = self._pending_ray_visibility, {}
        return flags

    def data_add(self, mts_dict, name=''):
        '''
        Function to add new elements to the scene dict.
        If a name is provided it will be used as the key of the element.
        Otherwise the Id of the element is used if it exists
        or a new key is generated incrementally.
        '''
        if mts_dict is None or not isinstance(mts_dict, dict) or len(mts_dict) == 0 or 'type' not in mts_dict:
            return False

        if not name:
            try:
                name = mts_dict['id']
                #remove the corresponding entry
                del mts_dict['id']

            except KeyError:
                name = 'elm__%i' % self.counter

        # Sanitize name
        self.scene_data.update([(self.sanitize(name), mts_dict)])
        self.counter += 1

        return True

    def data_get(self, name):
        return self.scene_data.get(self.sanitize(name))

    def log(self, message, level='INFO', key=None):
        '''
        Log something using mitsuba's logging API.

        A 'WARN' here always means the exported scene DIFFERS from the Blender scene -- a
        dropped light, a dummy material, an ignored soft-shadow radius. Emitting it as a log
        line and continuing produces a render of a different scene that exits 0, so by
        default it raises ExportLoss instead. `key` names the loss; set
        MITSUBA_BLENDER_ALLOW_LOSS to a comma-separated list of keys (or 'all') to accept
        specific ones. There is deliberately no per-call override.

        Params
        ------

        message: What to write
        level: Level of logging
        key: loss identifier, required for 'WARN'
        '''
        from mitsuba import Log, LogLevel
        log_level = {
            'DEBUG': LogLevel.Debug,
            'INFO': LogLevel.Info,
            'WARN': LogLevel.Warn,
            'ERROR': LogLevel.Error,
            'TRACE': LogLevel.Trace
            }
        if level not in log_level:
            raise ValueError("Invalid logging level '%s'!" % level)
        if level == 'WARN':
            k = key or 'unkeyed'
            allowed = ALLOWED_LOSSES()
            if 'all' not in allowed and k not in allowed:
                raise ExportLoss(
                    "%s\n  loss key: '%s'\n"
                    "  The exported scene would differ from the Blender scene. Fix the scene, "
                    "or accept this specific loss with "
                    "MITSUBA_BLENDER_ALLOW_LOSS=%s" % (message, k, k))
            self.accepted_losses[k] = self.accepted_losses.get(k, 0) + 1
        Log(log_level[level], message)

    def export_texture(self, image):
        """
        Return the path to a texture.
        Ensure the image is on disk and of a correct type

        image : The Blender Image object
        """
        # TODO: don't save packed images but convert them to a mitsuba texture, and let the XML writer save
        textures_folder = os.path.join(self.directory, self.subfolders['texture'])
        if image.file_format in convert_format:
            msg = "Image format of '%s' is not supported. Converting it to %s." % (image.name, convert_format[image.file_format])
            self.log(msg, 'WARN', key='image_format_converted')
            image.file_format = convert_format[image.file_format]
        original_name = os.path.basename(image.filepath)
        if original_name != '' and image.name.startswith(original_name): # Try to remove extensions from names of packed files to avoid stuff like 'Image.png.001.png'
            base_name, _ = os.path.splitext(original_name)
            name = image.name.replace(original_name, base_name, 1) # Remove the extension
            name += texture_exts[image.file_format]
        else:
            name = "%s%s" % (image.name, texture_exts[image.file_format])
        target_path = os.path.join(textures_folder, name)
        if not os.path.isdir(textures_folder):
            os.makedirs(textures_folder)
        old_filepath = image.filepath
        image.filepath_raw = target_path
        image.save()
        image.filepath_raw = old_filepath
        return f"{self.subfolders['texture']}/{name}"

    def spectrum(self, value, mode='rgb'):
        '''
        Given a spectrum value, format it for the scene dict.

        Params
        ------

        value: value of the spectrum: can be a list, a rgb triplet, a single number or a filename
        mode: rgb or spectrum, defaults to rgb
        '''
        spec = {}

        if isinstance(value, (float, int)):
            spec = {'value': value, 'type': mode}

        elif isinstance(value, (str)):
            spec = {'filename': value, 'type': 'spectrum'}

        else:
            value = list(value)
            if any(not isinstance(x, (float, int, tuple)) for x in value):
                raise ValueError("Unknown spectrum entry: %s" % value)
            if any(type(value[i]) != type(value[i+1]) for i in range(len(value)-1)):
                raise ValueError("Mixed types in spectrum entry %s" % value)
            totitems = len(value)
            if isinstance(value[0], (float, int)):
                if totitems == 3 or totitems == 4:
                    spec = {
                        'type': 'rgb',
                        'value': value[:3]
                        }
                elif totitems == 1:
                    spec = {'value': value[0], 'type': mode}
                else:
                    raise ValueError('Expected spectrum items to be 1,3 or 4 got %d: %s' % (len(value), value))

            else:
                #wavelength list
                spec = {'value': value, 'type': 'spectrum'}

        if not spec:
            spec = {'value': 0.0, 'type': 'spectrum'}

        return spec

    def set_object_space(self, b_object, b_mesh, shared):
        """Record the frame that object-space Texture Coordinates resolve against.

        `shared` is true for instances and particles, where ONE exported mesh is placed by
        many transforms. An object-space coordinate is then genuinely ambiguous -- the same
        material would have to mean a different thing per instance -- so it is recorded and
        refused at use rather than resolved to whichever transform happened to be current.
        """
        self._object_space = {'object': b_object, 'mesh': b_mesh, 'shared': shared}

    def clear_object_space(self):
        self._object_space = None

    def object_space_params(self, channel):
        """`to_object` for the current object, for the Object and Normal coordinates."""
        ctx = getattr(self, '_object_space', None)
        if ctx is None:
            raise NotImplementedError(
                "An object-space Texture Coordinate ('%s') was requested outside an object "
                "export -- a world or light material cannot have one." % channel)
        b_object = ctx['object']
        if ctx['shared']:
            raise NotImplementedError(
                "Object '%s' is instanced or a particle, so one exported mesh is placed by "
                "many transforms; an object-space Texture Coordinate ('%s') would have to "
                "mean something different for each instance." % (b_object.name, channel))
        return {'to_object': self.transform_matrix(b_object.matrix_world).inverse()}

    def current_mesh(self):
        """The mesh currently being exported, or None outside an object export.

        Unlike `object_space_params`, this is safe under instancing: a mesh ATTRIBUTE is a
        property of the mesh, so every placement of a shared mesh answers the same thing.
        It exists so a converter can resolve a node that names a mesh datablock's layer --
        a Vertex Color node left on its default, empty, layer name -- instead of emitting an
        attribute name the mesh does not carry.
        """
        ctx = getattr(self, '_object_space', None)
        return None if ctx is None else ctx['mesh']

    def require_generated(self):
        """Assert that the mesh being exported carries the `vertex_generated` attribute.

        Generated is NOT an object-space coordinate in the sense above: `geometry.py` bakes
        it per vertex, so it survives instancing, particles and every modifier, and it needs
        no transform here. What it does need is a mesh -- a world or light material has no
        vertices to carry it, and would otherwise fail inside the renderer instead of here.
        """
        ctx = getattr(self, '_object_space', None)
        if ctx is None:
            raise NotImplementedError(
                "A Generated texture coordinate was requested outside an object export. It "
                "is a per-vertex mesh attribute, so a world or light material cannot have "
                "one.")
        return {}

    def to_blender_matrix(self):
        """Mitsuba world -> BLENDER world, i.e. the inverse of the axis conversion.

        `transform_matrix` bakes `axis_mat` into every transform this exporter writes, so a
        node that reads a WORLD-space quantity (Geometry's Position, Normal, Incoming) has
        to undo it or it reports coordinates in the wrong frame. It is the identity whenever
        the caller left the axis conversion alone, and passing it explicitly is what keeps
        that from being an assumption.
        """
        from mitsuba import ScalarTransform4f
        return ScalarTransform4f(list([list(x) for x in self.axis_mat])).inverse()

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
    
    def blender_list_to_str(self, blender_list, convert_elem=None):
        '''
        Convert blender list to string using function convert_elem to convert blender 
        object to string with correct format
        '''
        s = []
        for e in blender_list:
            s.append(convert_elem(e))
        return '-'.join(s)
    
    def blender_color_to_str(self, bl_color, sep=' ', alpha=False):
        temp = []
        for i in range(3 if not alpha else 4):
            temp.append(str(bl_color[i]))
        return sep.join(temp)