import bpy
import numpy as np
from mathutils import Matrix
from .export_context import Files
from .nodegroup import NodeProxy

RoughnessMode = {'GGX': 'ggx', 'BECKMANN': 'beckmann', 'MULTI_GGX':'ggx'}
#TODO: update when other distributions are supported
# NOTE: THIS TABLE IS NOT A LIST OF SUPPORTED MODES -- read `microfacet_distribution` below,
# which is the only thing allowed to index it. Exactly ONE entry here is a deliberate
# downgrade, and the comment used to sit under a table with two:
#
#  * 'MULTI_GGX' -> 'ggx' is a KNOWN silent downgrade, and the mirror image of the Principled
#    defect fixed below: `roughconductor` / `roughdielectric` have no multiple-scattering
#    option, so a Glossy or Glass node set to Multiscatter GGX exports as single-scattering
#    and comes out too DARK. Tracked separately -- fixing it needs a plugin change, not an
#    exporter change, so it cannot be done by raising here without refusing scenes that
#    render acceptably today.
#
#  * 'ASHIKHMIN_SHIRLEY' -> 'beckmann' WAS IN THIS TABLE and is not tracked anywhere: it is a
#    different normal distribution function substituted with no note in the code and no
#    warning at run time, so an Ashikhmin-Shirley Glossy exported as a Beckmann one and
#    nothing said so. It is removed rather than remapped -- `microfacet_distribution` raises
#    on it, the way the Principled converter already raises on a distribution it does not
#    know.


def microfacet_distribution(node):
    """Blender's `distribution` enum as a Mitsuba `distribution` string.

    Every read of `RoughnessMode` goes through here so that an unknown mode -- a value this
    table has never heard of, or one deliberately withheld from it -- fails loudly at export
    instead of raising a bare KeyError or, worse, resolving to some other NDF.
    """
    dist = getattr(node, 'distribution', None)
    if dist not in RoughnessMode:
        raise NotImplementedError(
            "%s '%s': microfacet distribution %r has no Mitsuba counterpart (known: %s). "
            "Exporting it as a different normal distribution would change the material's "
            "highlights silently."
            % (node.bl_idname, node.name, dist, ', '.join(sorted(RoughnessMode))))
    return RoughnessMode[dist]

# Blender's Principled `distribution` enum -> whether Cycles adds multiple-scattering
# energy. Absent entries RAISE rather than defaulting; see the use site for why.
PRINCIPLED_DISTRIBUTION = {'GGX': False, 'MULTI_GGX': True}

# Blender's Image Texture `extension` -> `bitmap`'s `wrap_mode`. CLIP has no counterpart:
# it makes everything outside [0,1]^2 fully transparent, which `bitmap` cannot express, so it
# is absent here and raises rather than silently becoming EXTEND.
IMAGE_EXTENSION_TO_WRAP = {'REPEAT': 'repeat', 'EXTEND': 'clamp', 'MIRROR': 'mirror'}

# Blender's `interpolation` -> `bitmap`'s `filter_type`. Cubic and Smart are absent for the
# same reason: silently downgrading them to bilinear is a softer texture, not an error.
IMAGE_INTERPOLATION_TO_FILTER = {'Linear': 'bilinear', 'Closest': 'nearest'}

# Blender's full sets. `bitmap` covers the product of the two tables above -- nine of the
# twelve combinations -- and `blender_image` covers all twelve; anything outside these lists
# is not a Blender mode at all and is a bug rather than a gap.
GEOMETRY_CHANNELS = ('Position', 'Normal', 'True Normal', 'Incoming', 'Backfacing')

IMAGE_EXTENSIONS = ('REPEAT', 'EXTEND', 'CLIP', 'MIRROR')
IMAGE_INTERPOLATIONS = ('Linear', 'Closest', 'Cubic', 'Smart')


def convert_image_texture_node(export_ctx, tex_node, from_socket=None):

    # HSR: `extension` and `interpolation` used to be dropped, so a CLIP or MIRROR texture
    # came out tiling and a Closest one came out filtered -- both wrong renders that nothing
    # reported. Then the two modes `bitmap` cannot express raised, which stopped the export
    # of two of the 4.1 splash scene's materials. Both are now RENDERED, by `blender_image`:
    # Cycles' own `ImageInterpolator` transcribed, covering all twelve interpolation x
    # extension combinations.
    #
    # `bitmap` still handles the nine it can, because it is the hardware-accelerated path
    # and this is the hot texture in most scenes; `blender_image` picks up Cubic and CLIP.
    # The two are held to the same standard rather than one being assumed equivalent: the
    # node-parity harness renders every one of the twelve against Cycles.
    extension = getattr(tex_node, 'extension', 'REPEAT')
    interpolation = getattr(tex_node, 'interpolation', 'Linear')
    if extension not in IMAGE_EXTENSIONS:
        raise NotImplementedError(
            "Image Texture extension '%s' is not a Blender extension mode; expected %s."
            % (extension, ', '.join(IMAGE_EXTENSIONS)))
    if interpolation not in IMAGE_INTERPOLATIONS:
        raise NotImplementedError(
            "Image Texture interpolation '%s' is not a Blender interpolation mode; "
            "expected %s." % (interpolation, ', '.join(IMAGE_INTERPOLATIONS)))

    # HSR: WHICH OUTPUT SOCKET WAS READ. This converter did not take `from_socket` at all,
    # so an Alpha read and a Colour read of the same Image Texture node produced the SAME
    # dict and the alpha channel was never requested from anything. Downstream, neither
    # texture plugin could have supplied it even if asked: `bitmap` carries no alpha, and
    # `blender_image` converted to RGB and answered a float query with the colour's
    # LUMINANCE. So Blender's Principled `Alpha` -- every alpha-cutout material there is --
    # was driven by luminance. On the 4.1 splash scene's fireplace-flame texture that is a
    # mean of 0.83261 where the real alpha averages 0.31707, i.e. 2.6x too opaque, and it
    # renders as a plausible-looking mask rather than as an obvious defect.
    output = 'Color' if from_socket is None else from_socket.name
    if output not in ('Color', 'Alpha'):
        raise NotImplementedError(
            "Image Texture output '%s' on node '%s' is not a socket this node has; "
            "expected Color or Alpha." % (output, tex_node.name))

    if output == 'Alpha':
        # Always `blender_image`: `bitmap` has no alpha channel to give, so the usual
        # hardware-accelerated path is not available for this read at any interpolation or
        # extension. Correctness over speed, and stated rather than silently downgraded.
        params = {'type': 'blender_image',
                  'extension': extension,
                  'interpolation': interpolation,
                  'output': 'Alpha'}
    elif extension in IMAGE_EXTENSION_TO_WRAP and interpolation in IMAGE_INTERPOLATION_TO_FILTER:
        params = {'type': 'bitmap',
                  'wrap_mode': IMAGE_EXTENSION_TO_WRAP[extension],
                  'filter_type': IMAGE_INTERPOLATION_TO_FILTER[interpolation]}
    else:
        params = {'type': 'blender_image',
                  'extension': extension,
                  'interpolation': interpolation}
    # get the relative path to the copied texture from the full path to the original texture
    params['filename'] = export_ctx.export_texture(tex_node.image)
    # HSR: the list used to be ['Non-Color', 'Raw', 'Linear'], which are the PRE-4.0 names.
    # Blender 4.x renamed the linear-sRGB space to 'Linear Rec.709' and it is what normal
    # maps in the 4.1 splash scene actually carry -- so those textures fell through to the
    # warning branch and were exported WITHOUT `raw`, i.e. sRGB-decoded a second time. That
    # is a wrong render, not a missing feature, and no error said so.
    #
    # Only Rec.709 primaries are added. The other linear spaces Blender offers (ACEScg,
    # Rec.2020, DCI-P3, ACES2065-1) are linear in a DIFFERENT gamut, and calling them `raw`
    # would swap a gamma error for a primaries error just as silently. They keep warning.
    colorspace = tex_node.image.colorspace_settings.name
    if colorspace in ['Non-Color', 'Raw', 'Linear', 'Linear Rec.709', 'Generic Data']:
        #non color data, tell mitsuba not to apply gamma conversion to it
        params['raw'] = True
    elif colorspace != 'sRGB':
        export_ctx.log("Mitsuba only supports sRGB textures for color data, got '%s'."
                       % colorspace, 'WARN', key='texture_colorspace')

    # HSR: THE VECTOR INPUT WAS NEVER READ. A Texture Coordinate -> Mapping chain -- 26 of
    # them in Blender's own 4.1 splash scene -- was silently discarded and the texture
    # rendered at the default UV, i.e. at the wrong scale and offset, with no loss reported
    # and nothing in the output to say so. `uv_wrapper` substitutes the coordinate that the
    # nested texture is sampled at, which is exactly this node's semantics; it applies the
    # same v-flip `texture_coordinate` does, so the pair round-trips to the identity.
    vector = tex_node.inputs.get('Vector')
    if vector is not None and vector.is_linked:
        return {'type': 'uv_wrapper',
                'uv': convert_socket(export_ctx, vector),
                'input': params}

    return params

def convert_vector_node(export_ctx, current_node, from_socket=None):
    # HSR: was texture nodes only, so a Normal Map fed by a Vector Math -- which is what the
    # 4.1 splash scene does -- stopped the export. Same node table as every other input.
    return convert_shader_node(export_ctx, current_node, from_socket)


# ------------------------------------------------------------------------------
# HSR: general shader-node -> Mitsuba-texture conversion.
#
# mitsuba3#1732/#1822 registered a whole library of Blender shader-node plugins -- `math`,
# `vector_math`, `mix_color`, `separate_rgb`, `combine_color`, `hue_saturation_value`,
# `brightness_contrast`, `invert_color`, `rgb_to_bw`, `rgb_curve`, `color_ramp`,
# `normal_map`, `texture_coordinate`, `clamp`, `map_range`, `noise`, `uv_wrapper` -- and the
# exporter emitted six of them. So the RENDERER could evaluate graphs the EXPORTER could not
# write, and a Math node driving a roughness took the whole material down to a magenta dummy.
#
# These converters close that half. Every one is a NAME-FOR-NAME mapping onto Blender's own
# enum identifiers (`node.operation` is already 'MULTIPLY_ADD', `node.blend_type` is already
# 'OVERLAY'), so there is nothing to interpret and nothing to approximate -- which is also
# why the ONE place the names diverge is mapped explicitly rather than papered over.
#
# What has no plugin counterpart still raises, and that is deliberate: under the loss guard
# an unconvertible node stops the export instead of quietly becoming a dummy material.
# ------------------------------------------------------------------------------

# `vector_math`'s operator table spells subtraction 'SUBSTRACT'; Blender's enum is 'SUBTRACT'.
# Mapping it here rather than "fixing" the plugin keeps this exporter working against an
# unpatched mitsuba3.
_VECT_MATH_MODE_ALIASES = {'SUBTRACT': 'SUBSTRACT'}

# Blender output-socket name -> the channel `separate_rgb` wants.
_CHANNEL_BY_SOCKET = {'Red': 'r', 'Green': 'g', 'Blue': 'b',
                      'X': 'r', 'Y': 'g', 'Z': 'b'}


def _socket_by_identifier(sockets, identifier):
    for sock in sockets:
        if getattr(sock, 'identifier', None) == identifier:
            return sock
    return None


# The Texture Coordinate outputs this exporter can produce.
TEXCO_CHANNELS = ('UV', 'Generated', 'Object', 'Normal')

# Those that need the OBJECT FRAME: the same node graph yields different coordinates under
# different transforms, so a material reading one of them cannot be shared between two
# objects and its exported id has to carry the object as well.
#
# HSR: Generated used to be in this set and is not any more. It is a MESH ATTRIBUTE now
# (`vertex_generated`, written by `geometry.py` and read by the `texture_coordinate`
# plugin), which is what Cycles treats it as -- so it needs no object frame, it stays
# correct under instancing and particle systems where there is no single frame to supply,
# and a material that reads nothing else stays shared across objects.
OBJECT_FRAME_TEXCO = ('Object', 'Normal')
OBJECT_SPACE_TEXCO = OBJECT_FRAME_TEXCO

# Procedural textures whose Vector socket DEFAULTS to Generated coordinates when nothing is
# connected. (Image Texture is deliberately absent: its default is UV.)
GENERATED_BY_DEFAULT = ('TEX_NOISE', 'TEX_WHITE_NOISE', 'TEX_GRADIENT', 'TEX_VORONOI',
                        'TEX_WAVE', 'TEX_MAGIC', 'TEX_CHECKER', 'TEX_BRICK',
                        'TEX_MUSGRAVE', 'TEX_POINTDENSITY')


def _default_vector_is_generated(node):
    """Does this node's unconnected Vector actually reach the shader?

    The 1D variants of Noise and White Noise carry a Vector socket that Cycles never reads --
    W is their only coordinate -- so treating one as a Generated reference would make the
    material object-dependent for a value nothing consumes.
    """
    if node.type in ('TEX_NOISE', 'TEX_WHITE_NOISE'):
        return getattr(node, 'noise_dimensions', '3D') != '1D'
    return True


def _tree_reads(node_tree, texco_channels, generated_defaults, depth=0):
    """Does this tree read one of `texco_channels` off a Texture Coordinate node -- or, when
    `generated_defaults` is set, leave a Generated-defaulting texture's Vector unconnected?"""
    if node_tree is None or depth > 8:
        return False
    for node in node_tree.nodes:
        if node.type == 'TEX_COORD':
            for out in node.outputs:
                if out.is_linked and out.name in texco_channels:
                    return True
        if generated_defaults and node.type in GENERATED_BY_DEFAULT \
                and _default_vector_is_generated(node):
            vector = node.inputs.get('Vector')
            if vector is not None and not vector.is_linked:
                return True
        if node.type == 'GROUP' and _tree_reads(node.node_tree, texco_channels,
                                                generated_defaults, depth + 1):
            return True
    return False


def _tree_needs_object_space(node_tree, depth=0):
    return _tree_reads(node_tree, OBJECT_FRAME_TEXCO, False, depth)


def material_needs_object_space(material):
    return material is not None and _tree_needs_object_space(getattr(material, 'node_tree', None))


def material_needs_generated(material):
    """Does this material read the Generated coordinate, directly or by default?

    `geometry.py` asks this BEFORE converting anything, because the answer decides whether
    the mesh carries the `vertex_generated` attribute, and the mesh is built before its
    materials are. A material that reads Generated off a mesh without it does not render
    wrong -- `Mesh::eval_attribute_3` throws for an unknown name -- but it would fail
    mid-render rather than at export, which is the wrong place to find out.
    """
    return material is not None and _tree_reads(
        getattr(material, 'node_tree', None), ('Generated',), True)


def material_id(material, b_object=None):
    """The scene-dict id for a material, object-qualified when the graph demands it.

    Two objects sharing one Blender material normally share one Mitsuba material. That stops
    being true the moment the graph reads an object-space coordinate, and the failure is
    silent -- the second object renders with the first object's texture space. So the id
    carries the object, and both the exporter and the shape reference resolve it the same
    way through this one function.
    """
    if material_needs_object_space(material):
        if b_object is None:
            raise NotImplementedError(
                "Material '%s' reads an object-space coordinate (Generated / Object / "
                "Normal, or a procedural texture with an unconnected Vector), so it cannot "
                "be exported without knowing which object it is on." % material.name)
        return "mat-%s-obj-%s" % (material.name, bpy.path.clean_name(b_object.name_full))
    return "mat-%s" % material.name


def _generated_coordinate(export_ctx):
    export_ctx.require_generated()
    return {'type': 'texture_coordinate', 'channel': 'Generated'}


def convert_socket(export_ctx, socket):
    """One input socket as a Mitsuba texture dict, or as its constant when nothing drives it.

    The constant form follows the SOCKET's own type rather than the caller's: a colour socket
    becomes a spectrum, a value socket a float. Guessing from the caller instead is how a
    Math node's second operand ends up exported as a three-channel spectrum.
    """
    if socket.is_linked:
        link = socket.links[0]
        return convert_shader_node(export_ctx, link.from_node, link.from_socket)
    value = socket.default_value
    if socket.type in ('RGBA', 'VECTOR'):
        return export_ctx.spectrum([value[i] for i in range(3)])
    return value


def convert_vertex_color_node(export_ctx, node, from_socket=None):
    """A Color Attribute node, read at the socket the link actually came from.

    Two defects, both of the shape commit 41c0f71 fixed for Image Texture:

     * `from_socket` was ignored, so reading the node's ALPHA output returned its COLOUR.
       Here that cannot be fixed by asking for the alpha channel, because there is none to
       ask for: `src/shapes/blender.cpp` transports a Blender colour layer as THREE floats
       per vertex (`tmp_cols[p].reserve(3 * vertex_count)`), so the alpha never leaves
       Blender at all. An Alpha read is refused rather than answered with the colour.

     * `layer_name` DEFAULTS TO THE EMPTY STRING, which means "the mesh's active colour
       attribute" in Blender and produced the attribute name `vertex_` here -- a name no
       mesh carries, so the material either failed inside the renderer or, in a graph where
       it was mixed away, quietly evaluated to nothing. It is resolved against the mesh
       being exported, and refused when it cannot be.
    """
    output = 'Color' if from_socket is None else from_socket.name
    if output == 'Alpha':
        raise NotImplementedError(
            "Color Attribute node '%s': the Alpha output is read, but the `blender` shape "
            "plugin carries a colour layer as three floats per vertex -- the alpha channel "
            "is not exported, so this read cannot be answered with anything but the colour."
            % node.name)
    if output != 'Color':
        raise NotImplementedError(
            "Color Attribute node '%s': output '%s' is not a socket this node has; expected "
            "Color or Alpha." % (node.name, output))

    layer_name = node.layer_name
    b_mesh = export_ctx.current_mesh()
    if not layer_name:
        if b_mesh is None:
            raise NotImplementedError(
                "Color Attribute node '%s' names no layer, which means the mesh's ACTIVE "
                "colour attribute -- and there is no mesh here to ask (a world or light "
                "material has no vertices)." % node.name)
        layer_name = _active_color_layer_name(b_mesh, node)
    elif b_mesh is not None and layer_name not in {l.name for l in b_mesh.vertex_colors}:
        raise NotImplementedError(
            "Color Attribute node '%s' reads layer '%s', which mesh '%s' does not have; "
            "`geometry.py` exports only the layers in `mesh.vertex_colors`, so this lookup "
            "would fail inside the renderer." % (node.name, layer_name, b_mesh.name))
    return {'type': 'mesh_attribute', 'name': 'vertex_%s' % layer_name}


def _active_color_layer_name(b_mesh, node):
    """The layer an unnamed Color Attribute node resolves to, as EXPORTED.

    Preference order is Blender's own: the attribute marked for RENDER, then the active one.
    Whichever it lands on has to be a layer `convert_mesh` actually writes out (a
    `mesh.vertex_colors` entry) -- a float-colour or point-domain attribute is in
    `color_attributes` but not in `vertex_colors`, and naming it here would emit a
    `mesh_attribute` the shape does not carry.
    """
    exported = {l.name for l in b_mesh.vertex_colors}
    resolved = ''
    color_attributes = getattr(b_mesh, 'color_attributes', None)
    if color_attributes is not None:
        index = getattr(color_attributes, 'render_color_index', -1)
        if 0 <= index < len(color_attributes):
            resolved = color_attributes[index].name
        if resolved not in exported:
            resolved = getattr(color_attributes, 'active_color_name', '') or ''
    if resolved not in exported:
        active = getattr(getattr(b_mesh, 'vertex_colors', None), 'active', None)
        resolved = active.name if active is not None else ''
    if resolved not in exported:
        raise NotImplementedError(
            "Color Attribute node '%s' names no layer, so it reads the active colour "
            "attribute of mesh '%s' -- which has none that this exporter carries (exported "
            "layers: %s)." % (node.name, b_mesh.name, sorted(exported) or 'none'))
    return resolved


def _mapping_is_identity(node):
    for name, ident in (('Location', (0.0, 0.0, 0.0)),
                        ('Rotation', (0.0, 0.0, 0.0)),
                        ('Scale', (1.0, 1.0, 1.0))):
        sock = node.inputs.get(name)
        if sock is None:
            return False
        if sock.is_linked or tuple(sock.default_value) != ident:
            return False
    return True


def convert_shader_node(export_ctx, node, from_socket=None):
    """Convert one shader node, read at `from_socket`, into a Mitsuba texture dict."""
    node_type = node.type

    if node_type == 'TEX_IMAGE':
        return convert_image_texture_node(export_ctx, node, from_socket)

    if node_type == 'VALTORGB':
        return convert_ramp_texture_node(export_ctx, node, from_socket)

    if node_type == 'RGB':
        return export_ctx.spectrum(node.outputs['Color'].default_value)

    if node_type == 'VALUE':
        return node.outputs[0].default_value

    if node_type == 'VERTEX_COLOR':
        return convert_vertex_color_node(export_ctx, node, from_socket)

    if node_type == 'BRIGHTCONTRAST':
        return convert_brightcontrast_material_cycles(export_ctx, node)

    if node_type == 'CURVE_RGB':
        return convert_rgbcurves_material_cycles(export_ctx, node)

    if node_type == 'CURVE_FLOAT':
        return convert_floatcurve_material_cycles(export_ctx, node)

    if node_type in ('MIX', 'MIX_RGB'):
        return convert_mix_texture_node(export_ctx, node)

    if node_type == 'MATH':
        params = {'type': 'blender_math', 'mode': node.operation, 'clamp': bool(node.use_clamp)}
        for i in range(min(3, len(node.inputs))):
            params['input_%d' % i] = convert_socket(export_ctx, node.inputs[i])
        return params

    if node_type == 'VECT_MATH':
        params = {'type': 'vector_math',
                  'mode': _VECT_MATH_MODE_ALIASES.get(node.operation, node.operation),
                  'input_0': convert_socket(export_ctx, node.inputs[0])}
        if node.operation == 'SCALE':
            # Blender puts SCALE's scalar on a separate 'Scale' socket and leaves the second
            # Vector socket dead; the plugin's SCALE is input_0 * input_1, so reading by
            # index would multiply by an unused default instead of by the scale.
            scale = node.inputs.get('Scale')
            if scale is None:
                raise NotImplementedError("Vector Math 'SCALE' node has no 'Scale' input.")
            params['input_1'] = convert_socket(export_ctx, scale)
        else:
            for i in (1, 2):
                if i < len(node.inputs):
                    params['input_%d' % i] = convert_socket(export_ctx, node.inputs[i])
        return params

    if node_type in ('SEPARATE_COLOR', 'SEPRGB', 'SEPXYZ'):
        mode = getattr(node, 'mode', 'RGB') if node_type == 'SEPARATE_COLOR' else 'RGB'
        if mode not in ('RGB', 'HSV', 'HSL'):
            raise NotImplementedError(
                "Separate Color mode '%s' is not supported; RGB, HSV and HSL are." % mode)
        if from_socket is None:
            raise NotImplementedError(
                "Cannot tell which channel of '%s' is being read." % node.name)
        channel = _CHANNEL_BY_SOCKET.get(from_socket.name)
        if channel is None:
            raise NotImplementedError(
                "Unsupported output '%s' on node '%s'." % (from_socket.name, node.name))
        source = node.inputs[0]
        if not source.is_linked and mode == 'RGB':
            # A constant in RGB mode needs no plugin at all: pick the channel here. (In HSV
            # or HSL it still needs the conversion, so it goes through the plugin.)
            value = source.default_value
            return value[{'r': 0, 'g': 1, 'b': 2}[channel]]
        return {'type': 'separate_rgb', 'channel': channel, 'mode': mode,
                'input': convert_socket(export_ctx, source)}

    if node_type in ('COMBINE_COLOR', 'COMBRGB', 'COMBXYZ'):
        mode = getattr(node, 'mode', 'RGB') if node_type == 'COMBINE_COLOR' else 'RGB'
        if mode not in ('RGB', 'HSV', 'HSL'):
            raise NotImplementedError(
                "Combine Color mode '%s' is not supported; RGB, HSV and HSL are." % mode)
        return {'type': 'combine_color', 'mode': mode,
                'red': convert_socket(export_ctx, node.inputs[0]),
                'green': convert_socket(export_ctx, node.inputs[1]),
                'blue': convert_socket(export_ctx, node.inputs[2])}

    if node_type == 'HUE_SAT':
        return {'type': 'hue_saturation_value',
                'hue': convert_socket(export_ctx, node.inputs['Hue']),
                'saturation': convert_socket(export_ctx, node.inputs['Saturation']),
                'value': convert_socket(export_ctx, node.inputs['Value']),
                'mix': convert_socket(export_ctx, node.inputs['Fac']),
                'input': convert_socket(export_ctx, node.inputs['Color'])}

    if node_type == 'INVERT':
        return {'type': 'invert_color',
                'factor': convert_socket(export_ctx, node.inputs['Fac']),
                'color': convert_socket(export_ctx, node.inputs['Color'])}

    if node_type == 'RGBTOBW':
        return {'type': 'rgb_to_bw',
                'color': convert_socket(export_ctx, node.inputs['Color'])}

    if node_type == 'BUMP':
        # The `bump` plugin returns the perturbed normal in the SAME [0, 1] local-frame
        # encoding a Normal Map does, so a Bump and a Normal Map are interchangeable in the
        # `normalmap` socket and chain into each other exactly as they do in Blender.
        params = {'type': 'bump',
                  'invert': bool(node.invert),
                  'height': convert_socket(export_ctx, node.inputs['Height']),
                  'strength': convert_socket(export_ctx, node.inputs['Strength']),
                  'distance': convert_socket(export_ctx, node.inputs['Distance'])}
        # `Filter Width` scales the footprint the height field is differenced over
        # (`SOCKET_IN_FLOAT(filter_width, "Filter Width", 0.1f)`). It was dropped, which
        # left the plugin on its own default -- harmless while that default matched, and a
        # silent divergence for any material that changed it. Guarded because the socket
        # postdates some .blend versions this exporter still opens; when it is absent the
        # plugin's Blender-matching default stands, which is what Blender itself does.
        _fw = node.inputs.get('Filter Width')
        if _fw is not None:
            params['filter_width'] = convert_socket(export_ctx, _fw)
        normal = node.inputs.get('Normal')
        if normal is not None and normal.is_linked:
            params['normal'] = convert_socket(export_ctx, normal)
        return params

    if node_type == 'NORMAL_MAP':
        return {'type': 'normal_map', 'space': node.space,
                'color': convert_socket(export_ctx, node.inputs['Color']),
                'strength': convert_socket(export_ctx, node.inputs['Strength'])}

    if node_type == 'CLAMP':
        return {'type': 'clamp', 'clamp_type': node.clamp_type,
                'input': convert_socket(export_ctx, node.inputs['Value']),
                'min': convert_socket(export_ctx, node.inputs['Min']),
                'max': convert_socket(export_ctx, node.inputs['Max'])}

    if node_type == 'MAP_RANGE':
        data_type = getattr(node, 'data_type', 'FLOAT')
        if data_type != 'FLOAT':
            raise NotImplementedError(
                "Map Range data type '%s' is not supported; only 'FLOAT' is." % data_type)
        params = {'type': 'map_range', 'clamp': bool(node.clamp), 'vector': False,
                  'interpolation_type': node.interpolation_type,
                  'input': convert_socket(export_ctx, node.inputs['Value']),
                  'from_min': convert_socket(export_ctx, node.inputs['From Min']),
                  'from_max': convert_socket(export_ctx, node.inputs['From Max']),
                  'to_min': convert_socket(export_ctx, node.inputs['To Min']),
                  'to_max': convert_socket(export_ctx, node.inputs['To Max'])}
        steps = node.inputs.get('Steps')
        if steps is not None:
            params['steps'] = convert_socket(export_ctx, steps)
        return params

    if node_type == 'TEX_NOISE':
        # The `noise_texture` plugin is Cycles' own noise -- the same Jenkins lookup3 hash,
        # the same gradient tables, the same experimentally-fitted [-1, 1] rescale, the same
        # five fractal variants -- so every socket below is READ rather than accepted and
        # dropped. (The older `noise` plugin, still present for its own users, is 2D Perlin
        # on `si.uv` at a fixed resolution with Roughness, Lacunarity and Distortion inert;
        # exporting to it silently changed the texture, which is why this raised before.)
        dims = int(getattr(node, 'noise_dimensions', '3D')[0])
        vector = node.inputs.get('Vector')
        params = {'type': 'noise_texture',
                  'dimensions': dims,
                  'noise_type': getattr(node, 'noise_type', 'FBM'),
                  'normalize': bool(getattr(node, 'normalize', True)),
                  'channel': 'color' if (from_socket is not None
                                         and from_socket.name == 'Color') else 'fac',
                  }
        if vector is not None and dims != 1:
            # An unconnected Vector means GENERATED coordinates -- object-space position over
            # the object's texture space -- not UV. The 1D variants carry a Vector socket
            # that Cycles never reads: their only coordinate is W.
            params['vector'] = (convert_socket(export_ctx, vector) if vector.is_linked
                                else _generated_coordinate(export_ctx))
        # Offset and Gain exist only on the fractal types that use them, and W only on the
        # 1D and 4D variants; read what is present rather than indexing blind.
        for socket, key in (('Scale', 'scale'), ('Detail', 'detail'),
                            ('Roughness', 'roughness'), ('Lacunarity', 'lacunarity'),
                            ('Offset', 'offset'), ('Gain', 'gain'),
                            ('Distortion', 'distortion'), ('W', 'w')):
            sock = node.inputs.get(socket)
            if sock is not None:
                params[key] = convert_socket(export_ctx, sock)
        return params

    if node_type == 'TEX_WHITE_NOISE':
        vector = node.inputs.get('Vector')
        dims = int(getattr(node, 'noise_dimensions', '3D')[0])
        params = {'type': 'white_noise', 'dimensions': dims,
                  'channel': 'color' if (from_socket is not None
                                         and from_socket.name == 'Color') else 'fac'}
        if vector is not None and dims != 1:
            params['vector'] = (convert_socket(export_ctx, vector) if vector.is_linked
                                else _generated_coordinate(export_ctx))
        w = node.inputs.get('W')
        if w is not None:
            params['w'] = convert_socket(export_ctx, w)
        return params

    if node_type == 'LIGHT_PATH':
        # Reaching HERE means the graph is a Light Path branch that is NOT the ray-visibility
        # idiom -- `light_path_visibility_mix` is tried first, in `convert_mix_materials_cycles`,
        # and a graph it recognises never gets this far.
        #
        # What is left is genuinely outside the shading model. A Light Path output is a
        # property of the PATH that arrived at the surface, and a Mitsuba BSDF is handed
        # neither the ray type nor the path depth. The one shape that DOES translate is
        # `Mix(<ray-type predicate>, shader, white Transparent)`: a white Transparent BSDF
        # passes a ray through unattenuated and undeviated, which is exactly what a shape that
        # ray cannot see does -- so the branch is not approximated by per-shape ray visibility,
        # it is the same thing written twice. Anything that keeps a Light Path value as a
        # NUMBER (a Ray Depth ramp, a Ray Length falloff, a ray-type-weighted colour) has no
        # such rewriting and is refused.
        raise NotImplementedError(
            "Light Path is not expressible in Mitsuba here: its outputs are properties of the "
            "path (%s), and a Mitsuba BSDF is given neither the ray type nor the path depth. "
            "The one exception is already handled -- a Mix Shader choosing between a shader "
            "and a plain white Transparent BSDF on a ray-type predicate is exported as "
            "per-shape ray visibility (visible_camera / visible_diffuse / visible_glossy / "
            "visible_transmission / visible_shadow). This graph is not that shape, so there is "
            "nothing to rewrite it into. Replace the Light Path branch with the shading you "
            "want rendered."
            % ', '.join(o.name for o in node.outputs if o.is_linked))

    if node_type == 'AMBIENT_OCCLUSION':
        if from_socket is None:
            raise NotImplementedError("Ambient Occlusion was reached without an output "
                                      "socket.")
        if from_socket.name not in ('Color', 'AO'):
            raise NotImplementedError("Ambient Occlusion output '%s' is not supported; "
                                      "Color and AO are." % from_socket.name)
        if node.inputs['Normal'].is_linked:
            raise NotImplementedError(
                "Ambient Occlusion with a linked Normal input is not supported; the plugin "
                "hemisphere-samples around the shading frame, which a substituted normal "
                "would silently override.")
        if node.only_local:
            raise NotImplementedError(
                "Ambient Occlusion with 'Only Local' is not supported: Cycles restricts the "
                "trace to the shading point's own object and Mitsuba's ray_test has no such "
                "restriction, so the exported version would be a darker picture.")
        return {'type': 'ambient_occlusion',
                'channel': from_socket.name,
                'samples': int(node.samples),
                'inside': bool(node.inside),
                'only_local': False,
                'distance': convert_socket(export_ctx, node.inputs['Distance']),
                'color': convert_socket(export_ctx, node.inputs['Color'])}

    if node_type == 'LAYER_WEIGHT':
        # Cycles reads `dot(wi, N)`, which is the shading frame's z in Mitsuba -- so a
        # LINKED Normal is refused rather than approximated: it arrives in Blender's world
        # space and silently reusing the shading frame for it is a different picture.
        if node.inputs['Normal'].is_linked:
            raise NotImplementedError(
                "Layer Weight with a linked Normal input is not supported; the plugin reads "
                "the shading frame, which a substituted normal would silently override.")
        if from_socket is None:
            raise NotImplementedError("Layer Weight was reached without an output socket.")
        if from_socket.name not in ('Fresnel', 'Facing'):
            raise NotImplementedError("Layer Weight output '%s' is not supported; Fresnel "
                                      "and Facing are." % from_socket.name)
        return {'type': 'layer_weight',
                'weight_type': from_socket.name.upper(),
                'blend': convert_socket(export_ctx, node.inputs['Blend'])}

    if node_type == 'NEW_GEOMETRY':
        if from_socket is None:
            raise NotImplementedError("Geometry was reached without an output socket.")
        if from_socket.name not in GEOMETRY_CHANNELS:
            # Tangent needs the mesh's dPdu convention, Pointiness a curvature pass and
            # Random a per-object identifier Mitsuba does not carry. Each is a different
            # picture if guessed, so each raises.
            raise NotImplementedError("Geometry output '%s' is not supported; %s are."
                                      % (from_socket.name, ', '.join(GEOMETRY_CHANNELS)))
        return {'type': 'blender_geometry',
                'channel': from_socket.name,
                'to_blender': export_ctx.to_blender_matrix()}

    if node_type == 'BLACKBODY':
        return {'type': 'blender_blackbody',
                'temperature': convert_socket(export_ctx, node.inputs['Temperature'])}

    if node_type == 'TEX_GRADIENT':
        vector = node.inputs['Vector']
        return {'type': 'gradient', 'gradient_type': node.gradient_type,
                'vector': (convert_socket(export_ctx, vector) if vector.is_linked
                           else _generated_coordinate(export_ctx))}

    if node_type in ('TEX_COORD', 'UVMAP'):
        channel = 'UV'
        if node_type == 'TEX_COORD' and from_socket is not None:
            channel = from_socket.name
            if channel not in TEXCO_CHANNELS:
                # Camera, Window and Reflection each depend on the SENSOR rather than on the
                # surface, so a surface-only texture cannot express them and a coordinate
                # that quietly ignores the camera is a wrong picture.
                raise NotImplementedError(
                    "Texture Coordinate output '%s' is not supported; %s are."
                    % (channel, ', '.join(TEXCO_CHANNELS)))
        if channel == 'Generated':
            return _generated_coordinate(export_ctx)
        params = {'type': 'texture_coordinate', 'channel': channel}
        if channel in OBJECT_FRAME_TEXCO:
            params.update(export_ctx.object_space_params(channel))
        return params

    if node_type == 'MAPPING':
        # NORMAL is the one mode with no plugin counterpart, and it is excluded by NAME
        # rather than by inspecting the transform: it normalizes, so it is not a
        # pass-through even at the identity.
        vector_type = getattr(node, 'vector_type', 'POINT')
        vector = convert_socket(export_ctx, node.inputs['Vector'])
        if vector_type != 'NORMAL' and _mapping_is_identity(node):
            # Not an optimisation for its own sake: the identity is by far the commonest
            # case (a Mapping node dropped in beside a Texture Coordinate and left alone),
            # and skipping the plugin keeps those graphs exactly as they were before
            # `mapping` existed, so its arrival cannot regress them. NORMAL is excluded from
            # the shortcut because it NORMALISES -- it is not a pass-through at the identity.
            return vector
        params = {'type': 'mapping', 'vector_type': vector_type, 'vector': vector}
        # VECTOR and NORMAL modes HIDE the Location socket -- a direction has no origin --
        # so it must be read only when it exists, not indexed unconditionally.
        for key, name in (('location', 'Location'), ('rotation', 'Rotation'),
                          ('scale', 'Scale')):
            sock = node.inputs.get(name)
            if sock is not None:
                params[key] = convert_socket(export_ctx, sock)
        return params

    raise NotImplementedError("Node type %s is not supported in Mitsuba." % node_type)


def convert_float_texture_node(export_ctx, socket):
    # HSR: was TEX_IMAGE and VALTORGB only, so a Math node driving a roughness or a Separate
    # Color driving a metallic raised and the whole material became a dummy.
    if socket.is_linked:
        link = socket.links[0]
        return convert_shader_node(export_ctx, link.from_node, link.from_socket)
    return socket.default_value


def square_roughness(export_ctx, roughness):
    '''
    Blender's Glossy / Glass BSDFs take a PERCEPTUAL roughness; `roughconductor` and
    `roughdielectric` take `alpha` directly, so alpha = roughness**2. This is
    mitsuba-blender#151's fix, moved out of `convert_float_texture_node` (where it
    squared every socket whose NAME contained 'Roughness', including Principled's --
    whose Mitsuba counterpart is itself perceptual, so that one came out as r**4).

    #151 squares the CONSTANT only. A linked roughness socket comes back from
    `convert_float_texture_node` as a texture DICT, and `pow(dict, 2)` is a TypeError --
    so a textured roughness either crashes or, in the pre-#151 code, silently stayed
    UNSQUARED while a constant beside it was squared. Neither is visible in the render.
    The texture case squares through the `math` plugin instead, which is what the node
    graph itself would do.
    '''
    if isinstance(roughness, dict):
        return {
            'type': 'blender_math',
            'mode': 'POWER',
            'input_0': roughness,
            'input_1': 2.0,
        }
    return pow(roughness, 2)

# `mix_color` raises for an unimplemented blend mode inside `eval`, i.e. per-sample at RENDER
# time, long after the export the user would have to redo. Checking here turns it into an
# export-time loss with the node's name on it, which is the point of the loss guard. Keep
# this list in step with the plugin's `blend()`.
MIX_BLEND_TYPES = ('MIX', 'ADD', 'MULTIPLY', 'SCREEN', 'OVERLAY', 'SUBTRACT', 'DIVIDE',
                   'DIFFERENCE', 'DARKEN', 'LIGHTEN', 'EXCLUSION', 'DODGE', 'BURN',
                   'LINEAR_LIGHT', 'SOFT_LIGHT', 'HUE', 'SATURATION', 'COLOR', 'VALUE')


def _check_blend_type(blend_type, node):
    if blend_type not in MIX_BLEND_TYPES:
        raise NotImplementedError(
            "Mix node '%s' uses blend type '%s'; Mitsuba's `mix_color` implements only %s."
            % (node.name, blend_type, ', '.join(MIX_BLEND_TYPES)))


def scale_texture(export_ctx, texture, scale):
    """`texture * scale`, where either side may be a constant or a texture dict.

    Emission is the caller: `area.radiance` is a Texture, so a LINKED emission colour or
    strength is perfectly expressible -- it just needs a multiply, which the `math` plugin
    supplies. The converters used to refuse both outright.
    """
    if not isinstance(texture, dict) and not isinstance(scale, dict):
        try:
            return [c * scale for c in texture]
        except TypeError:
            return texture * scale
    return {'type': 'blender_math', 'mode': 'MULTIPLY', 'input_0': texture, 'input_1': scale}


def convert_mix_texture_node(export_ctx, current_node):
    if current_node.type == 'MIX_RGB':
        # The pre-3.4 Mix node, still present in older .blend files. Different socket names,
        # one clamp flag instead of two, and no data type.
        _check_blend_type(current_node.blend_type, current_node)
        return {
            'type': 'mix_color',
            'blend_type': current_node.blend_type,
            'data_type': 'RGBA',
            'clamp_result': bool(current_node.use_clamp),
            'clamp_factor': True,
            'factor': convert_socket(export_ctx, current_node.inputs['Fac']),
            'a': convert_socket(export_ctx, current_node.inputs['Color1']),
            'b': convert_socket(export_ctx, current_node.inputs['Color2']),
        }

    # The 3.4+ Mix node carries one socket triple PER DATA TYPE and hides the rest, and all
    # of them are NAMED 'Factor' / 'A' / 'B'. A lookup by name therefore returns whichever
    # comes first -- the Float triple -- no matter which type the node is set to, so a colour
    # Mix silently exported the values of three sockets the user never sees. The identifiers
    # ('A_Color', 'B_Vector', ...) are unique, so read by those.
    data_type = getattr(current_node, 'data_type', 'RGBA')
    suffix = {'FLOAT': 'Float', 'VECTOR': 'Vector', 'RGBA': 'Color'}.get(data_type)
    if suffix is None:
        raise NotImplementedError(
            "Mix node data type '%s' is not supported." % data_type)
    factor_id = ('Factor_Vector'
                 if data_type == 'VECTOR' and getattr(current_node, 'factor_mode',
                                                      'UNIFORM') == 'NON_UNIFORM'
                 else 'Factor_Float')
    sock_f = _socket_by_identifier(current_node.inputs, factor_id)
    sock_a = _socket_by_identifier(current_node.inputs, 'A_' + suffix)
    sock_b = _socket_by_identifier(current_node.inputs, 'B_' + suffix)
    if sock_f is None or sock_a is None or sock_b is None:
        raise NotImplementedError(
            "Mix node '%s' is missing its '%s' sockets." % (current_node.name, suffix))
    blend_type = current_node.blend_type if data_type == 'RGBA' else 'MIX'
    _check_blend_type(blend_type, current_node)
    return {
        'type': 'mix_color',
        'blend_type': blend_type,
        # The plugin needs this to know WHICH conversion Blender would apply when the node
        # is read through a float socket: luminance for a Color, average for a Vector.
        'data_type': data_type,
        'clamp_result': bool(current_node.clamp_result),
        'clamp_factor': bool(current_node.clamp_factor),
        'factor': convert_socket(export_ctx, sock_f),
        'a': convert_socket(export_ctx, sock_a),
        'b': convert_socket(export_ctx, sock_b),
    }

# `intern/cycles/kernel/types.h`: `#define RAMP_TABLE_SIZE 256`. The shipped array is
# `RAMP_TABLE_SIZE + 1` entries long (`colorramp_to_array` uses `full_size = size + 1`),
# and it is that length the kernel divides by, so the constant must not be "rounded" here.
RAMP_TABLE_SIZE = 256


def convert_ramp_texture_node(export_ctx, current_node, from_socket=None):
    fac = convert_float_texture_node(export_ctx, current_node.inputs['Fac'])

    color_ramp = current_node.color_ramp
    # HSR: BAKE THE RAMP, exactly as Cycles does, instead of shipping stops and
    # reimplementing colorband evaluation on the Mitsuba side.
    #
    #   intern/cycles/blender/shader.cpp:
    #       colorramp_to_array(b_color_ramp, ramp_values, ramp_alpha, RAMP_TABLE_SIZE);
    #       ramp->set_interpolate(b_color_ramp.ipotype != blender::COLBAND_INTERP_CONSTANT);
    #   intern/cycles/blender/util.h, colorramp_to_array():
    #       for (int i = 0; i < size + 1; i++)
    #           BKE_colorband_evaluate(&ramp, float(i) / float(size), color);
    #
    # `ColorRamp.evaluate()` IS `BKE_colorband_evaluate` (rna_color_ramp_evaluate), so this
    # loop is the same table, entry for entry. That makes every interpolation mode
    # (EASE / CARDINAL / B_SPLINE / CONSTANT / LINEAR) and every color mode
    # (RGB / HSV / HSL, all four hue directions) exact WITHOUT reimplementing any of them:
    # Blender performs the interpolation, we only carry the result. The former `elements`
    # export could express one of the fifteen combinations and raised on the rest -- from
    # inside a traced kernel, at render time.
    n = RAMP_TABLE_SIZE
    entries = []
    for i in range(n + 1):
        c = color_ramp.evaluate(float(i) / float(n))
        entries.append('%.9g %.9g %.9g %.9g' % (c[0], c[1], c[2], c[3]))
    # Which output socket was read. A Color read through a float socket becomes a luminance
    # in Blender (`NODE_CONVERT_CF`); an Alpha read is already a float. Without this the
    # plugin answered `eval_1` with the alpha no matter which socket the caller wired.
    output = 'Color' if from_socket is None else from_socket.name
    if output not in ('Color', 'Alpha'):
        raise NotImplementedError(
            "Color Ramp output '%s' on node '%s' is not a socket this node has; expected "
            "Color or Alpha." % (output, current_node.name))
    return {
        'type': 'color_ramp',
        'fac': fac,
        'table': ' '.join(entries),
        'interpolate': color_ramp.interpolation != 'CONSTANT',
        'output': output,
    }

def convert_color_texture_node(export_ctx, socket):
    # HSR: the six-branch chain this replaces is now the first six cases of
    # `convert_shader_node`, so colour, float and vector inputs all reach the SAME node
    # table. They had drifted apart -- MIX converted for colour and raised for float --
    # which made a node's supportedness depend on which socket happened to consume it.
    if socket.is_linked:
        link = socket.links[0]
        return convert_shader_node(export_ctx, link.from_node, link.from_socket)
    return export_ctx.spectrum(socket.default_value)

def two_sided_bsdf(bsdf):
    params = {
             'type':'twosided',
             'bsdf': bsdf
    }
    return params

def convert_diffuse_materials_cycles(export_ctx, current_node):
    params = {}
    if current_node.inputs['Normal'].is_linked:
        # Was dropped in SILENCE. Every other converter that cannot carry a normal
        # map says so (`translucent` raises, `refraction` logs); these three did
        # not, so a normal-mapped Diffuse/Glossy/Glass rendered flat with nothing
        # in the log to say a map had been discarded.
        export_ctx.log(
            "Diffuse BSDF: the Normal input is linked, but Mitsuba's `diffuse` has no normal map and the normal will be ignored.",
            'WARN', key='diffuse_normalmap')

    """
    roughness = convert_float_texture_node(export_ctx, current_node.inputs['Roughness'])
    if roughness:
        params.update({
            'type': 'roughdiffuse',
            'alpha': roughness,
            'distribution': 'beckmann',
        })
    """
    if current_node.inputs['Roughness'].is_linked or current_node.inputs['Roughness'].default_value != 0.0:
        export_ctx.log("Warning: rough diffuse BSDF is currently not supported in Mitsuba. Ignoring alpha parameter.", 'WARN', key='rough_diffuse_alpha')
    #Rough diffuse BSDF is currently not supported in Mitsuba
    params.update({
        'type': 'diffuse'
    })

    reflectance = convert_color_texture_node(export_ctx, current_node.inputs['Color'])

    if reflectance is not None:
        params.update({
            'reflectance': reflectance,
        })

    return two_sided_bsdf(params)

def convert_glossy_materials_cycles(export_ctx, current_node):
    params = {}
    if current_node.inputs['Normal'].is_linked:
        # Was dropped in SILENCE. Every other converter that cannot carry a normal
        # map says so (`translucent` raises, `refraction` logs); these three did
        # not, so a normal-mapped Diffuse/Glossy/Glass rendered flat with nothing
        # in the log to say a map had been discarded.
        export_ctx.log(
            "Glossy BSDF: the Normal input is linked, but Mitsuba's `conductor` / `roughconductor` have no normal map and the normal will be ignored.",
            'WARN', key='glossy_normalmap')


    roughness = convert_float_texture_node(export_ctx, current_node.inputs['Roughness'])

    # In blender, glossy BSDF uses sqrt roughness since 2.80 (https://developer.blender.org/docs/release_notes/2.80/cycles/)
    # but roughconductor takes alpha directly, so the value needs to be squared to be accurate.
    # (mitsuba-blender#151.)
    roughness = square_roughness(export_ctx, roughness)

    # The SHARP guard is mitsuba-blender#153's: RoughnessMode has no 'SHARP' key, so
    # without it a SHARP-distribution node raises KeyError two lines down.
    if roughness and current_node.distribution != 'SHARP':
        params.update({
            'type': 'roughconductor',
            'alpha': roughness,
            'distribution': microfacet_distribution(current_node),
        })
    else:
        params.update({
            'type': 'conductor'
        })

    specular_reflectance = convert_color_texture_node(export_ctx, current_node.inputs['Color'])

    if specular_reflectance is not None:
        params.update({
            'specular_reflectance': specular_reflectance,
        })

    return two_sided_bsdf(params)

def convert_glass_materials_cycles(export_ctx, current_node):
    params = {}
    if current_node.inputs['Normal'].is_linked:
        # Was dropped in SILENCE. Every other converter that cannot carry a normal
        # map says so (`translucent` raises, `refraction` logs); these three did
        # not, so a normal-mapped Diffuse/Glossy/Glass rendered flat with nothing
        # in the log to say a map had been discarded.
        export_ctx.log(
            "Glass BSDF: the Normal input is linked, but Mitsuba's `dielectric` / `roughdielectric` have no normal map and the normal will be ignored.",
            'WARN', key='glass_normalmap')


    if current_node.inputs['IOR'].is_linked:
        raise NotImplementedError("Only default IOR value is supported in Mitsuba.")

    ior = current_node.inputs['IOR'].default_value

    roughness = convert_float_texture_node(export_ctx, current_node.inputs['Roughness'])

    # roughdielectric takes alpha directly; Blender's Glass BSDF roughness is perceptual.
    # (mitsuba-blender#151.)
    roughness = square_roughness(export_ctx, roughness)

    if roughness and current_node.distribution != 'SHARP':
        params.update({
            'type': 'roughdielectric',
            'alpha': roughness,
            'distribution': microfacet_distribution(current_node),
        })

    else:
        if ior == 1.0:
            params['type'] = 'thindielectric'
        else:
            params['type'] = 'dielectric'

    params['int_ior'] = ior

    specular_transmittance = convert_color_texture_node(export_ctx, current_node.inputs['Color'])

    if specular_transmittance is not None:
        params.update({
            'specular_transmittance': specular_transmittance,
        })

    return params

def convert_emitter_materials_cycles(export_ctx, current_node):

    # HSR: both of these used to raise. `area.radiance` is a Texture, so a linked Colour or
    # Strength is a multiply, not an impossibility -- and the two materials in Blender's own
    # splash scene that hit this (`LED Cool`, `LED Warm`) drive Colour from a Blackbody-free
    # constant chain that converts fine.
    color_socket = current_node.inputs['Color']
    strength_socket = current_node.inputs['Strength']

    if not color_socket.is_linked and not strength_socket.is_linked:
        radiance = [x * strength_socket.default_value
                    for x in color_socket.default_value[:]]
        if np.sum(radiance) == 0:
            export_ctx.log("Emitter has zero emission, this will case mitsuba to fail! Ignoring it.", 'WARN', key='zero_emission')
            return {'type':'diffuse', 'reflectance': export_ctx.spectrum(0)}
        # HSR: `twosided` (the `area` plugin's spelling; the underscored
        # `two_sided` belongs to `blender_principled`) because Cycles' emission IS two-sided --
        # `intern/cycles/kernel/closure/emissive.h` evaluates
        # `cosNI = fabsf(dot(Ng, wi))` and emits wherever `cosNI > 0`, so a face emits on
        # whichever side a ray arrives on. Mitsuba's `area` light masks on
        # `cos_theta(si.wi) > 0` and is one-sided, so a mesh lamp whose normals point away
        # is a light there and an unlit surface here. Nothing in Blender's UI asks an
        # author to check their normals before using a mesh as a lamp, and its own 4.1
        # splash scene ships one that fails: `LED strip`, 100% back-facing to the camera.
        return {'type': 'area', 'twosided': True,
                'radiance': export_ctx.spectrum(radiance)}

    color = convert_color_texture_node(export_ctx, color_socket)
    strength = convert_float_texture_node(export_ctx, strength_socket)
    return {'type': 'area',
            'twosided': True,
            'radiance': scale_texture(export_ctx, color, strength)}

# HSR: `convert_emitter_materials_cycles` does NOT always return an emitter. When the
# emission is identically zero it reports the `zero_emission` loss and -- if the user has
# ACCEPTED that loss -- returns a black `diffuse` BSDF instead, because Mitsuba refuses an
# `area` light with zero radiance. Every Mix-shader branch below then reached straight into
# `emitter['radiance']` and died with a KeyError, so accepting a loss CRASHED the export
# that refusing it merely stopped. An accepted loss has to produce a valid scene; that is
# the whole point of the accept.
def _emitter_radiance_or_none(emitter):
    """The emitter's radiance, or None if it degenerated to a zero-emission BSDF."""
    if emitter.get('type') != 'area':
        return None
    return emitter['radiance']


def convert_add_materials_cycles(export_ctx, current_node):
    if not current_node.inputs[0].is_linked or not current_node.inputs[1].is_linked:
        raise NotImplementedError("Add shader is not linked to two materials.")
    mat_I = current_node.inputs[0].links[0].from_node
    mat_II = current_node.inputs[1].links[0].from_node

    # HSR: `current_node` is a NodeProxy, so `outputs[...].links` resolves DOWNSTREAM
    # through a GROUP_OUTPUT boundary. Inside a group the immediate consumer is that
    # boundary node, never the material output, so an un-proxied check rejected every
    # grouped Add Shader on a technicality about where it sits.
    _down = current_node.outputs[0].links
    if not _down or _down[0].to_node.type != 'OUTPUT_MATERIAL':
        raise NotImplementedError("Add Shader is supported only as the final node of the shader (right behind 'Material Output').")
    #TODO: we could support it better to an extent, but it creates lots of degenerate cases, some of which won't work. Is it really worth it?
    elif mat_I.type != 'EMISSION' and mat_II.type != 'EMISSION':
        #Two bsdfs, this is not supported
        raise NotImplementedError("Adding two BSDFs is not supported, consider using a mix shader instead.")
    elif mat_I.type == 'EMISSION' and mat_II.type == 'EMISSION':
        #weight radiances
        #only RGB values for emitter colors are supported for now, so we can do this. It may be broken if we allow textures or spectra in blender
        rad_I = _emitter_radiance_or_none(convert_emitter_materials_cycles(export_ctx, mat_I))
        rad_II = _emitter_radiance_or_none(convert_emitter_materials_cycles(export_ctx, mat_II))
        if rad_I is None and rad_II is None:
            return BLACK_BSDF  # both sides emit nothing, loss accepted
        radiance_I = ([0.0, 0.0, 0.0] if rad_I is None
                      else [float(f) for f in rad_I['value'].split(" ")])
        radiance_II = ([0.0, 0.0, 0.0] if rad_II is None
                       else [float(f) for f in rad_II['value'].split(" ")])

        sum_radiance = [radiance_I[i] + radiance_II[i] for i in range(3)]
        params = {
            'type': 'area',
            'twosided': True,
            'radiance': export_ctx.spectrum(sum_radiance),
        }
        return params
    else:
        #one emitter, one bsdf
        return [cycles_material_to_dict(export_ctx, mat_I),
                cycles_material_to_dict(export_ctx, mat_II)]

BLACK_BSDF = {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': [0.0, 0.0, 0.0]}}


def _one_minus(export_ctx, weight):
    """`1 - weight`, constant-folded when the weight is one."""
    if not isinstance(weight, dict):
        return 1.0 - float(weight)
    return {'type': 'blender_math', 'mode': 'SUBTRACT', 'input_0': 1.0, 'input_1': weight}


# HSR: the "X for these ray types, ABSENT for the rest" idiom, as per-shape ray visibility.
#
# Blender's own 4.1 splash scene lights its interior with it. `Window Glass` is
#
#     Factor = Is Shadow Ray + Is Diffuse Ray
#     Mix Shader(Factor, Glass BSDF, Transparent BSDF[white])
#
# i.e. a pane that refracts CAMERA rays and is not there for shadow and diffuse ones, so every
# diffuse surface in the room can see the sky directly. It is the single most consequential
# node graph in that scene: with the mix replaced by the bare Glass BSDF -- which is what this
# exporter's Light Path refusal forces a user to do -- the envmap lights the interior at
# roughly a TWELFTH of its Cycles value, and no amount of extra depth or sample count closes
# it, because the light is not arriving at all rather than arriving noisily.
#
# A white Transparent BSDF passes a ray through unattenuated and undeviated, which is exactly
# what a shape a ray cannot see does. So the graph is not approximated here, it is TRANSLATED:
# the inner shader becomes the BSDF and the named ray types become cleared visibility bits.
_LIGHT_PATH_RAY_TYPES = {
    'Is Camera Ray':       'visible_camera',
    'Is Shadow Ray':       'visible_shadow',
    'Is Diffuse Ray':      'visible_diffuse',
    'Is Glossy Ray':       'visible_glossy',
    'Is Transmission Ray': 'visible_transmission',
}


def _ray_type_predicate(socket):
    """Which ray types make the expression feeding `socket` evaluate to 1.

    Returns a set of `visible_*` names, or None when the expression is not a boolean
    combination of Light Path RAY-TYPE outputs. None is the ordinary answer for an ordinary
    Factor (a texture, a value, a Fresnel node) -- it means "not this pattern", not "broken".
    """
    if not socket.is_linked:
        value = getattr(socket, 'default_value', None)
        if value is None:
            return None
        # A constant 0 picks the first shader everywhere, and contributes nothing to a union.
        return set() if float(value) == 0.0 else None

    link = socket.links[0]
    node = link.from_node

    if node.bl_idname == 'ShaderNodeLightPath':
        flag = _LIGHT_PATH_RAY_TYPES.get(link.from_socket.name)
        # Every other Light Path output -- Ray Depth, Ray Length, Is Singular Ray, Is Volume
        # Scatter Ray, the per-lobe depths -- is a property of the path rather than a ray
        # TYPE, and none of them is a visibility bit. Not this pattern.
        return None if flag is None else {flag}

    if node.bl_idname == 'ShaderNodeMath' and node.operation in ('ADD', 'MAXIMUM'):
        # Cycles' ray types are mutually exclusive, so over indicator values in {0, 1} both
        # ADD and MAXIMUM are a logical OR. `use_clamp` cannot change that.
        parts = []
        for i in (0, 1):
            part = _ray_type_predicate(node.inputs[i])
            if part is None:
                return None
            parts.append(part)
        return parts[0] | parts[1]

    return None


def _clear_transparent(node):
    """A Transparent BSDF with an unlinked WHITE colour: a true pass-through."""
    if node.bl_idname != 'ShaderNodeBsdfTransparent':
        return False
    color = node.inputs['Color']
    if color.is_linked:
        return False
    return all(abs(float(c) - 1.0) < 1e-6 for c in color.default_value[:3])


def light_path_visibility_mix(mix_node):
    """Recognise the idiom above.

    Returns `(inner_shader_node, {'visible_*': False, ...})`, or None if this Mix Shader is
    something else. Nothing is logged on a miss -- the caller falls through to the normal
    mix conversion, and an unrecognised Light Path graph still hits the refusal below it.
    """
    a, b = mix_node.inputs[1], mix_node.inputs[2]
    if not (a.is_linked and b.is_linked):
        return None
    node_a, node_b = a.links[0].from_node, b.links[0].from_node

    named = _ray_type_predicate(mix_node.inputs['Fac'])
    if named is None:
        return None

    if _clear_transparent(node_b) and not _clear_transparent(node_a):
        # Factor == 1 selects the SECOND shader, so the named types are the invisible ones.
        inner, cleared = node_a, set(named)
    elif _clear_transparent(node_a) and not _clear_transparent(node_b):
        # Written the other way round: the named types get the real shader and everything
        # else passes through. The complement is taken over the five ray types a surface
        # integrator traces -- Mitsuba's `path` has no volume-scatter rays, so that set is
        # complete for it.
        inner, cleared = node_b, set(_LIGHT_PATH_RAY_TYPES.values()) - set(named)
    else:
        return None

    if not cleared:
        return None
    return inner, {flag: False for flag in sorted(cleared)}


# HSR: A KNOWN SEMANTIC DIFFERENCE THIS CONVERSION INTRODUCES, measured rather than argued.
#
# Cycles renders the idiom LITERALLY: the ray hits the Transparent BSDF, which is
# `LABEL_TRANSPARENT`, and `path_state_next` charges it against `transparent_max_bounce`
# (`kernel/integrator/path_state.h`). The conversion above turns that into per-object RAY
# VISIBILITY on the inner shader, so in Mitsuba those rays never interact with the surface at
# all -- a BUDGETED transparent bounce becomes an UNBUDGETED visibility skip.
#
# Invisible at any ordinary budget, and very loud at a small one. On the 4.1 splash scene with
# the world as the only light source (960x540, 128 spp, `max_bounces = 1`):
#
#     transparent_max_bounces   Cycles     Mitsuba
#     1                         0.004646   0.061172
#     32                        0.061453   0.061172
#
# Cycles moves 13.2x; Mitsuba's mean is BIT-IDENTICAL across the two, because none of its
# `null` BSDFs are on a camera path (the exported scene's 14 `null`s are all on emitter
# backing shapes carrying `visible_camera: False`, while the nine window panes carry
# `visible_shadow`/`visible_diffuse` flags instead). At `transparent_max_bounces = 1` Cycles
# lets light through one pane and then kills the path on the next surface, which in an
# interior lit through windows is most of the image.
#
# This is NOT a bug in the depth mapping -- `transparent_max_depth` is passed 1:1 because
# Cycles stores that one budget without the `+1` every other budget gets, and that was checked
# against `scene/integrator.cpp`. It is a consequence of choosing the visibility conversion,
# which is the only way this scene renders at all. Recorded here so a future budget-parity
# comparison at a SMALL transparent budget is read as this, and not as a mapping error.


def convert_mix_materials_cycles(export_ctx, current_node):#TODO: test and fix this
    # HSR: an unlinked shader socket used to stop the export. In Cycles it contributes no
    # closure at all, so the mix degenerates to the other side scaled by its own weight --
    # which `blendbsdf` against a black BSDF expresses exactly. A scene with a half-wired
    # Mix Shader is a scene defect, but it is one Cycles renders, so it is one we render.
    # Before anything else: is this the ray-visibility idiom rather than a real mix? It has to
    # be tested here, because the general path would walk into the Transparent BSDF and the
    # Light Path node and refuse a graph that is exactly expressible.
    recognised = light_path_visibility_mix(current_node)
    if recognised is not None:
        inner, visibility = recognised
        export_ctx.add_ray_visibility(visibility)
        return cycles_material_to_dict(export_ctx, inner)

    linked = [current_node.inputs[i].is_linked for i in (1, 2)]
    if not any(linked):
        raise NotImplementedError("Mix shader is not linked to any material.")

    mat_I = current_node.inputs[1].links[0].from_node if linked[0] else None
    mat_II = current_node.inputs[2].links[0].from_node if linked[1] else None

    if mat_I is None or mat_II is None:
        present, weight = ((mat_II, convert_color_texture_node(export_ctx, current_node.inputs['Fac']))
                           if mat_I is None else
                           (mat_I, _one_minus(export_ctx, convert_color_texture_node(
                               export_ctx, current_node.inputs['Fac']))))
        if present.type == 'EMISSION':
            emitter = convert_emitter_materials_cycles(export_ctx, present)
            radiance = _emitter_radiance_or_none(emitter)
            if radiance is None:
                return emitter  # zero emission, loss accepted: a black BSDF, not a light
            return {'type': 'area',
                    'twosided': True,
                    'radiance': scale_texture(export_ctx, radiance, weight)}
        return {'type': 'blendbsdf',
                'weight': weight,
                'bsdf1': BLACK_BSDF,
                'bsdf2': cycles_material_to_dict(export_ctx, present)}

    if mat_I.type == 'EMISSION' and mat_II.type == 'EMISSION':
        #weight radiances
        #only RGB values for emitter colors are supported for now, so we can do this. It may be broken if we allow textures or spectra in blender
        if current_node.inputs['Fac'].is_linked:#texture weight
            raise NotImplementedError("Only uniform weight is supported for mixing emitters.")
        radiance_I = [float(f) for f in convert_emitter_materials_cycles(export_ctx, mat_I)['radiance']['value'].split(" ")]
        radiance_II = [float(f) for f in convert_emitter_materials_cycles(export_ctx, mat_II)['radiance']['value'].split(" ")]
        w = current_node.inputs['Fac'].default_value
        weighted_radiance = [(1.0-w)*radiance_I[i] + w*radiance_II[i] for i in range(3)]
        params = {
            'type': 'area',
            'twosided': True,
            'radiance': export_ctx.spectrum(weighted_radiance),
        }
        return params
    elif mat_I.type != 'EMISSION' and mat_II.type != 'EMISSION':
        # TODO: When we can process textures in-memory, support exporting mask BSDFs
        weight = convert_color_texture_node(export_ctx, current_node.inputs['Fac'])
        params = {
            'type': 'blendbsdf',
            'weight': weight
        }
        # add first material
        mat_A = cycles_material_to_dict(export_ctx, mat_I)
        params.update([
            ('bsdf1', mat_A)
        ])

        # add second material
        mat_B = cycles_material_to_dict(export_ctx, mat_II)
        params.update([
            ('bsdf2', mat_B)
        ])

        return params
    else:
        # HSR: one BSDF, one emitter -- which used to be refused outright, taking two of the
        # 4.1 splash scene's materials down with it.
        #
        # Cycles' Mix Shader is a linear combination of CLOSURES: `(1-w)*A + w*B`. Mitsuba
        # spells an emissive surface as a (BSDF, emitter) PAIR on the same shape rather than
        # as one closure, and the two halves are evaluated independently -- so the same
        # combination is exact, with the weight applied to each half separately:
        #
        #   emitter  radiance scaled by the emitter's own share of the weight
        #   BSDF     blended against a BLACK BSDF at the BSDF's share
        #
        # `blendbsdf` computes `bsdf1*(1-weight) + bsdf2*weight`, so the black side goes
        # wherever the emitter is and the weight needs no inversion beyond that.
        fac = convert_color_texture_node(export_ctx, current_node.inputs['Fac'])
        emissive_is_second = (mat_II.type == 'EMISSION')
        emitter_node = mat_II if emissive_is_second else mat_I
        bsdf_node = mat_I if emissive_is_second else mat_II
        emitter_weight = fac if emissive_is_second else _one_minus(export_ctx, fac)
        emitter = convert_emitter_materials_cycles(export_ctx, emitter_node)
        bsdf = {'type': 'blendbsdf', 'weight': fac}
        if emissive_is_second:
            bsdf['bsdf1'] = cycles_material_to_dict(export_ctx, bsdf_node)
            bsdf['bsdf2'] = BLACK_BSDF
        else:
            bsdf['bsdf1'] = BLACK_BSDF
            bsdf['bsdf2'] = cycles_material_to_dict(export_ctx, bsdf_node)
        radiance = _emitter_radiance_or_none(emitter)
        if radiance is None:
            return bsdf  # zero emission, loss accepted: the mix is just the BSDF side
        # HSR: `twosided` for the same reason as every other emitter site -- Cycles'
        # emission closure is two-sided. This branch was the ONE emitter site that did not
        # carry it, which made a Mix(Emission, BSDF) lamp one-sided while an otherwise
        # identical bare Emission lamp was two-sided. Nothing in the render says which
        # branch a material took, so the inconsistency was invisible.
        return [bsdf, {'type': 'area',
                       'twosided': True,
                       'radiance': scale_texture(export_ctx, radiance,
                                                 emitter_weight)}]

def convert_principled_materials_cycles(export_ctx, current_node):
    node_ins = current_node.inputs
    get_color_input = lambda name: convert_color_texture_node(export_ctx, node_ins[name])
    get_float_input = lambda name: convert_float_texture_node(export_ctx, node_ins[name])

    # Subsurface lobe currently not supported
    if node_ins['Subsurface Weight'].is_linked or node_ins['Subsurface Weight'].default_value > 0:
        export_ctx.log("Principled BSDF: subsurface lobe currently is not supported and will be ignored.", 'WARN', key='principled_subsurface')

    # HSR: Emission lobe. The old test fired on `Emission Strength > 0` ALONE, and Blender's
    # default for that socket is 1.0 with the colour BLACK -- so it reported a dropped
    # emission lobe for practically every Principled material in a scene, which under the
    # loss guard means practically every scene refuses to export. A lobe emitting black is
    # not a lobe being dropped. It emits only when the strength AND the colour are non-zero,
    # and when it does, it is exported as an `area` emitter alongside the BSDF -- Mitsuba
    # BSDFs do not emit, so an emissive surface is a (bsdf, emitter) pair, exactly the shape
    # `export_material` already handles for the Add Shader.
    emission_radiance = None
    _em_str_sock, _em_col_sock = node_ins['Emission Strength'], node_ins['Emission Color']
    if _em_str_sock.is_linked or _em_col_sock.is_linked:
        # A TEXTURED emitter is expressible: `area.radiance` is a Texture and the product is
        # a `math` MULTIPLY. It cannot be range-checked for the zero case below, so it is
        # always emitted -- a texture that happens to be black everywhere is a black emitter,
        # which renders correctly, unlike a CONSTANT zero radiance (which Mitsuba rejects).
        emission_radiance = scale_texture(
            export_ctx,
            convert_color_texture_node(export_ctx, _em_col_sock),
            convert_float_texture_node(export_ctx, _em_str_sock))
    else:
        _em_strength = _em_str_sock.default_value
        _em_color = list(_em_col_sock.default_value)[:3]
        if _em_strength > 0 and max(_em_color) > 0:
            emission_radiance = [c * _em_strength for c in _em_color]

    # HSR: THE EMISSION LOBE IS ATTENUATED BY ALPHA, and leaving that out lights the whole
    # quad of every alpha-cutout billboard. Cycles applies transparency BEFORE any shading
    # component -- `intern/cycles/kernel/svm/closure.h`, under the comment "Before any actual
    # shader components, apply transparency":
    #
    #     if (alpha < 1.0f) {
    #       bsdf_transparent_setup(sd, weight * (1.0f - alpha), path_flag);
    #       weight *= alpha;
    #     }
    #
    # and only much later sets up emission with that same accumulator,
    # `emission_setup(sd, rgb_to_spectrum(emission) * weight)`. So the alpha is already folded
    # in by the time the emission is written, and Cycles' emitted radiance is
    # `EmissionColor * EmissionStrength * alpha`.
    #
    # Mitsuba's `area` emitter has no notion of alpha: it emits from every point of the shape
    # it is attached to, whatever the BSDF does with transparency. Blender's own 4.1 splash
    # scene has six of these -- the `Fire-Free-Download-PNG` fireplace flames, a Principled
    # whose Emission Color AND Alpha both come from the same RGBA image -- and they were
    # emitting from the entire rectangle instead of from the flame.
    #
    # MEASURED on the emissive-only arm (every LIGHT object deleted, world strength 0, so only
    # emissive materials light the scene; both engines unclamped). Deleting just those six
    # objects moved Mitsuba/Cycles from 1.2772 to 1.0900 -- they cost Mitsuba 0.008206 against
    # Cycles' 0.002370, a factor of 3.5, and about 70% of that arm's entire excess. With this
    # multiply AND the alpha read it depends on both fixed, the arm lands at 1.0373.
    #
    # This is HALF a fix on its own, and the other half is not in this file. Reading the Alpha
    # socket at all required `blender_image` to keep the alpha channel and the exporter to say
    # WHICH socket it is reading -- until then an Alpha read silently returned the image's
    # LUMINANCE, so this multiply scaled the emission by the picture instead of by its mask and
    # bought only 1.2772 -> 1.2553. Measured with the multiply present and the alpha read still
    # broken the arm is 1.2553; with the alpha read fixed but this multiply removed it is
    # 1.5710 -- WORSE than doing nothing, because a correctly-transparent quad lets more light
    # past while still emitting over its whole area. Both halves are load-bearing.
    #
    # Reference noise on this arm: Cycles' own mean spans 0.029176..0.030044 over five runs
    # (2.97%), so a ratio here is worth about two digits, not four. The arms that carry real
    # signal (`all`, `world`) are stable to ~0.2%.
    if emission_radiance is not None:
        _alpha_sock = node_ins['Alpha']
        if _alpha_sock.is_linked or _alpha_sock.default_value < 1.0:
            emission_radiance = scale_texture(
                export_ctx, emission_radiance,
                convert_float_texture_node(export_ctx, _alpha_sock))

        # The same accumulator carries the sheen and coat layering (`closure.h`, "Emission
        # (attenuated by sheen and coat)"), which this does NOT reproduce. Those are a
        # directional albedo and a Beer's-law tint, neither expressible as a factor on
        # `area.radiance`, so the difference is REPORTED rather than silently absorbed --
        # an emissive Principled that is also coated or sheened will be too bright here.
        for _lobe in ('Coat Weight', 'Sheen Weight'):
            _s = node_ins[_lobe]
            if _s.is_linked or _s.default_value > 0:
                export_ctx.log(
                    "Principled BSDF: the emission lobe is attenuated by %s in Cycles, and "
                    "Mitsuba's `area` emitter cannot express that attenuation. This emitter "
                    "will be brighter than the Blender scene." % _lobe,
                    'WARN', key='principled_emission_layering')

    # Thin Film lobe currently not supported
    if node_ins['Thin Film Thickness'].is_linked or node_ins['Thin Film Thickness'].default_value > 0:
        export_ctx.log("Principled BSDF: thin film lobe currently is not supported and will be ignored.", 'WARN', key='principled_thin_film')
    
    # Tangent direction for specular lobe's anisotropy currently not supported
    if node_ins['Tangent'].is_linked:
        export_ctx.log("Principled BSDF: anisotropy tangent input is not supported and will be ignored.", 'WARN', key='principled_tangent')

    # Blender's `distribution` enum (GGX / MULTI_GGX) selects whether Cycles adds
    # multiple-scattering energy to the microfacet lobes. It is NOT cosmetic and it is NOT
    # dead: Blender's sync sets it (`intern/cycles/blender/shader.cpp`,
    # `principled->set_distribution(...)`), `PrincipledBsdfNode::compile` forwards it, and
    # `kernel/svm/closure.h` turns it into `is_multiggx` for the metallic F82 fresnel and
    # the dielectric generalized-Schlick fresnel.
    #
    # This used to be a bare `TODO ... not supported` and the value was dropped, which is a
    # SILENT FALLBACK: `blender_principled` implements MULTI_GGX unconditionally, so every
    # material that actually said GGX rendered too bright. Measured against Cycles on a
    # one-material furnace sphere, mi/cy at GGX: dielectric 1.0018 (r=0.5) / 1.0052 (r=0.9),
    # metal 1.0126 / 1.0433, glass 1.0179 / 1.0969.
    _dist = current_node.distribution
    if _dist not in PRINCIPLED_DISTRIBUTION:
        raise NotImplementedError(
            "Principled BSDF: microfacet distribution %r is not supported (known: %s). "
            "Exporting it as any other distribution would change the material's energy "
            "silently." % (_dist, ', '.join(sorted(PRINCIPLED_DISTRIBUTION))))
    multiscatter = PRINCIPLED_DISTRIBUTION[_dist]

    two_sided = True
    transmission = node_ins['Transmission Weight'] 
    if transmission.is_linked or transmission.default_value > 0:
        two_sided = False

    params = {
        'type': 'blender_principled',
        'two_sided': two_sided,
        'multiscatter': multiscatter,

        # Base inputs
        'base_color': get_color_input('Base Color'),
        'roughness': get_float_input('Roughness'),
        'metallic': get_float_input('Metallic'),
        'eta': get_float_input('IOR'),
        'alpha': get_float_input('Alpha'),

        # Diffuse lobe
        'diffuse_roughness': get_float_input('Diffuse Roughness'),

        # Specular lobe 
        'spec_ior_level': get_float_input('Specular IOR Level'),
        'spec_tint': get_color_input('Specular Tint'),
        'anisotropic': get_float_input('Anisotropic'),
        'anisotropic_rot': get_float_input('Anisotropic Rotation'),

        # Transmission lobe
        'transmission': get_float_input('Transmission Weight'),

        # Coat lobe
        'clearcoat': get_float_input('Coat Weight'),
        'clearcoat_roughness': get_float_input('Coat Roughness'),
        'clearcoat_ior': get_float_input('Coat IOR'),
        'clearcoat_tint': get_color_input('Coat Tint'),

        # Sheen lobe
        'sheen': get_float_input('Sheen Weight'),
        'sheen_roughness': get_float_input('Sheen Roughness'),
        'sheen_tint': get_color_input('Sheen Tint'),
    }

    if node_ins['Normal'].is_linked:
        _nlink = node_ins['Normal'].links[0]
        tex_node = _nlink.from_node
        try:
            params.update({'normalmap': convert_vector_node(
                export_ctx, tex_node, _nlink.from_socket)})
        except NotImplementedError as e:
            export_ctx.log(f'Export of texture node \'{tex_node.name}\' failed: {e.args[0]}. Ignoring texture node.', 'WARN', key='normalmap_dropped')

    if node_ins['Coat Normal'].is_linked:
        _nlink = node_ins['Coat Normal'].links[0]
        tex_node = _nlink.from_node
        try:
            params.update({'clearcoat_normalmap': convert_vector_node(
                export_ctx, tex_node, _nlink.from_socket)})
        except NotImplementedError as e:
            export_ctx.log(f'Export of texture node \'{tex_node.name}\' failed: {e.args[0]}. Ignoring texture node.', 'WARN', key='normalmap_dropped')

    if emission_radiance is not None:
        # (bsdf, emitter) -- `export_material` splits the list, references the BSDF by id and
        # attaches the emitter to the shape.
        return [params, {'type': 'area',
                         'twosided': True,
                         'radiance': (emission_radiance
                                      if isinstance(emission_radiance, dict)
                                      else export_ctx.spectrum(emission_radiance))}]

    return params  

def convert_transparent_materials_cycles(export_ctx, current_node):
    if current_node.inputs['Color'].is_linked:
        #TODO: in order to support opacity textures, we need the ability to invert
        # a texture. This will be doable once we convert textures in-memory instead
        # of on-disk (cf PR #121).
        export_ctx.log("Transparent BSDF: opacity textures are currently not supported. Consider using a Mix Shader instead.", 'WARN', key='transparent_opacity_texture')
    bl_opacity = current_node.inputs['Color'].default_value
    if min(bl_opacity) == 1.0:
        # Completely transparent, export a null material
        return {'type': 'null'}

    # Invert the opacity value to match Mitsuba's convention
    mi_opacity = [*[1.0 - x for x in bl_opacity[:3]], bl_opacity[3]]
    params = {
        'type': 'mask',
        'opacity': export_ctx.spectrum(mi_opacity),
        'bsdf': {
            'type': 'diffuse',
            'reflectance': export_ctx.spectrum(0.0)
        }
    }

    return params

def convert_translucent_materials_cycles(export_ctx, current_node):
    if current_node.inputs['Normal'].is_linked:
        raise NotImplementedError("Current translucent node does not support normal texture.")
    
    params = {
        'type' : 'translucent',
        'color': convert_color_texture_node(export_ctx, current_node.inputs['Color'])
    }
    return params

def convert_brightcontrast_material_cycles(export_ctx, current_node):
    # HSR: an UNLINKED Color used to raise. Nothing about `brightness_contrast` needs a
    # texture there -- `props.get_texture` takes a constant -- and refusing it took down a
    # whole material (`9D_Soil_Rough_mqm.002` in the 4.1 splash scene) over a socket whose
    # value the exporter could read directly.
    color = convert_color_texture_node(export_ctx, current_node.inputs['Color'])
    
    if current_node.inputs['Bright'].is_linked:
        bright = convert_float_texture_node(export_ctx, current_node.inputs['Bright'])
    else: 
        bright = current_node.inputs['Bright'].default_value 

    if current_node.inputs['Contrast'].is_linked:
        contrast = convert_float_texture_node(export_ctx, current_node.inputs['Contrast'])
    else: 
        contrast = current_node.inputs['Contrast'].default_value

    params = {
        'type': 'brightness_contrast',
        'color': color,
        'brightness': bright,
        'contrast': contrast
    }

    return params

def _curve_mapping_minmax(mapping, num_curves):
    # `curvemapping_minmax` / `curvemap_minmax_curve` (intern/cycles/blender/util.h): the
    # union of the curves' FIRST and LAST control-point abscissae. Blender keeps a curve's
    # points sorted in x, so `points[0]` / `points[-1]` are `points.first()` / `.last()`.
    min_x = min(mapping.curves[i].points[0].location.x for i in range(num_curves))
    max_x = max(mapping.curves[i].points[-1].location.x for i in range(num_curves))
    return min_x, max_x


def _bake_curve_mapping_rgb(mapping):
    '''`curvemapping_color_to_array(cumap, data, RAMP_TABLE_SIZE, rgb_curve=true)`.

    `CurveMapping.evaluate` is `BKE_curvemap_evaluateF`, which is the function Cycles bakes
    with, so this is the same table entry for entry -- bezier handles, handle types and the
    curve's own extrapolation mode included. Note that `mapping.tone` is deliberately NOT
    consulted: neither does Cycles (tone lives in `BKE_curvemapping_evaluate_premulRGBF`,
    which the Cycles path never calls), so a FILMLIKE node renders as STANDARD in Cycles
    and this reproduces that rather than diverging from it.
    '''
    mapping.update()
    n = RAMP_TABLE_SIZE
    min_x, max_x = _curve_mapping_minmax(mapping, 4)
    range_x = max_x - min_x
    c_r, c_g, c_b, c_i = (mapping.curves[i] for i in (0, 1, 2, 3))
    entries = []
    for i in range(n + 1):
        t = min_x + float(i) / float(n) * range_x
        ti = mapping.evaluate(c_i, t)
        entries.append('%.9g %.9g %.9g' % (mapping.evaluate(c_r, ti),
                                           mapping.evaluate(c_g, ti),
                                           mapping.evaluate(c_b, ti)))
    return ' '.join(entries), min_x, max_x


def convert_rgbcurves_material_cycles(export_ctx, current_node):
    color = convert_color_texture_node(export_ctx, current_node.inputs['Color'])

    if current_node.inputs['Fac'].is_linked:
        fac = convert_float_texture_node(export_ctx, current_node.inputs['Fac'])
    else:
        fac = current_node.inputs['Fac'].default_value

    mapping = current_node.mapping
    table, min_x, max_x = _bake_curve_mapping_rgb(mapping)
    return {
        'type': 'rgb_curve',
        'factor': fac,
        'color': color,
        'table': table,
        'min_x': min_x,
        'max_x': max_x,
        'extrapolate': mapping.extend == 'EXTRAPOLATED',
    }


def convert_floatcurve_material_cycles(export_ctx, current_node):
    # `curvemapping_float_to_array` + `curvemapping_minmax(cumap, 1, ...)`, i.e. the single
    # curve, sampled over ITS OWN abscissa range rather than over [0, 1].
    value = convert_float_texture_node(export_ctx, current_node.inputs['Value'])

    if current_node.inputs['Factor'].is_linked:
        fac = convert_float_texture_node(export_ctx, current_node.inputs['Factor'])
    else:
        fac = current_node.inputs['Factor'].default_value

    mapping = current_node.mapping
    mapping.update()
    n = RAMP_TABLE_SIZE
    min_x, max_x = _curve_mapping_minmax(mapping, 1)
    range_x = max_x - min_x
    curve = mapping.curves[0]
    table = ' '.join('%.9g' % mapping.evaluate(curve, min_x + float(i) / float(n) * range_x)
                     for i in range(n + 1))
    return {
        'type': 'float_curve',
        'factor': fac,
        'value': value,
        'table': table,
        'min_x': min_x,
        'max_x': max_x,
        'extrapolate': mapping.extend == 'EXTRAPOLATED',
    }

def convert_refraction_material_cycles(export_ctx, current_node):
    color = convert_color_texture_node(export_ctx, current_node.inputs['Color'])
    ior = convert_float_texture_node(export_ctx, current_node.inputs['IOR'])
    roughness = convert_float_texture_node(export_ctx, current_node.inputs['Roughness'])

    if current_node.inputs['Normal'].is_linked:
        export_ctx.log("Refraction BSDF: Normal mapping is not supported for refraction.", 'WARN', key='refraction_normalmap')

    # HSR: `distribution` was NEVER READ here, where Glossy and Glass both read it -- so a
    # Refraction node set to GGX exported as though it said Beckmann, with nothing in the
    # log. `microfacet_distribution` is what refuses a mode the exporter has never heard of.
    #
    # And unlike Glossy/Glass this cannot be forwarded: the `refraction` plugin
    # (`src/python/python/ad/bsdfs/refraction.py`) hard-codes
    # `mi.MicrofacetDistribution(mi.MicrofacetType.Beckmann, a)` in `sample`, `eval` and
    # `pdf` alike, and declares no `distribution` property at all -- passing one would be an
    # unqueried property rather than a setting. So the only honest thing to do with GGX is
    # to say that it is being rendered as Beckmann.
    distribution = microfacet_distribution(current_node)
    if distribution != 'beckmann':
        export_ctx.log(
            "Refraction BSDF '%s': the node's microfacet distribution is %r, and Mitsuba's "
            "`refraction` plugin implements Beckmann only. The lobe will have the wrong "
            "shape -- a GGX lobe has markedly heavier tails than a Beckmann one at the same "
            "roughness." % (current_node.name, current_node.distribution),
            'WARN', key='refraction_distribution')

    return {
        'type': 'refraction',
        'color': color,
        'ior': ior,
        'roughness': roughness
    }

#TODO: Add more support for other materials: refraction, transparent, translucent
cycles_converters = {
    'BSDF_PRINCIPLED': convert_principled_materials_cycles,
    "BSDF_DIFFUSE": convert_diffuse_materials_cycles,
    'BSDF_GLOSSY': convert_glossy_materials_cycles,
    'BSDF_GLASS': convert_glass_materials_cycles,
    'BSDF_TRANSPARENT': convert_transparent_materials_cycles,
    'BSDF_TRANSLUCENT': convert_translucent_materials_cycles,
    'EMISSION': convert_emitter_materials_cycles,
    'MIX_SHADER': convert_mix_materials_cycles,
    'ADD_SHADER': convert_add_materials_cycles,
    'BRIGHTCONTRAST': convert_brightcontrast_material_cycles,
    'CURVE_RGB': convert_rgbcurves_material_cycles,
    'CURVE_FLOAT': convert_floatcurve_material_cycles,
    'BSDF_REFRACTION': convert_refraction_material_cycles
}

def _apply_bump_map_correction(params, enabled):
    """Stamp Cycles' material-level "Bump Map Correction" onto every principled BSDF.

    `use_bump_map_correction` is a property of the MATERIAL, not of the node
    (`intern/cycles/scene/shader.cpp` declares it on `Shader`, and `shader.cpp:686` turns it
    into the `SD_USE_BUMP_MAP_CORRECTION` shader flag), so it is applied here -- after the
    node graph has been converted -- rather than inside the principled converter, which
    never sees the material. A mix/add tree can produce several principled BSDFs from one
    material and the shader flag reaches all of them, so this walks the whole dict.
    """
    if isinstance(params, list):
        for p in params:
            _apply_bump_map_correction(p, enabled)
    elif isinstance(params, dict):
        if params.get('type') == 'blender_principled':
            params['bump_map_correction'] = enabled
        for v in params.values():
            if isinstance(v, (dict, list)):
                _apply_bump_map_correction(v, enabled)
    return params


def cycles_material_to_dict(export_ctx, node):
    ''' Converting one material from Blender to Mitsuba dict'''

    if node.type in cycles_converters:
        params = cycles_converters[node.type](export_ctx, node)
    else:
        raise NotImplementedError("Node type: %s is not supported in Mitsuba." % node.type)

    return params

def get_dummy_material(export_ctx):
    return {
        'type': 'diffuse',
        'reflectance': export_ctx.spectrum([1.0, 0.0, 0.3]),
    }

def b_material_to_dict(export_ctx, b_mat):
    ''' Converting one material from Blender / Cycles to Mitsuba'''

    mat_params = {}

    if b_mat.use_nodes:
        try:
            # Find the output by TYPE, not by the English UI name 'Material Output'.
            # Blender names this node in the UI language of the session that authored the
            # tree ('Sortie materiau' in a French one) and suffixes duplicates ('.001'), so
            # a name lookup silently produces get_dummy_material() for trees that are fine.
            outputs = [n for n in b_mat.node_tree.nodes
                       if n.bl_idname == 'ShaderNodeOutputMaterial']
            output_node = next((n for n in outputs if n.is_active_output),
                               outputs[0] if outputs else None)
            if output_node is None:
                export_ctx.log(f'Export of material {b_mat.name} failed: Cannot find material output node. Exporting a dummy material instead.', 'WARN', key='dummy_material')
                mat_params = get_dummy_material(export_ctx)
            elif not output_node.inputs['Surface'].is_linked:
                # mitsuba-blender#153 separated this case from the missing-output case; the
                # two are different scene defects and deserve different loss keys.
                export_ctx.log(f'Export of material {b_mat.name} failed: Surface input is not linked. Exporting a dummy material instead.', 'WARN', key='surface_unlinked')
                mat_params = get_dummy_material(export_ctx)
            else:
                # HSR: walk the graph through a group-aware proxy. Every converter below
                # follows links with `socket.links[0].from_node`, and that walk used to stop
                # at a GROUP node -- which is not a shader type, so the material fell back to
                # `get_dummy_material`. The proxy resolves group and reroute boundaries in
                # place, so the converters see the graph as if it had been ungrouped, without
                # anything being mutated. See `nodegroup.py`.
                # A linked Volume socket used to be read past in silence -- only `Surface`
                # was ever followed -- so a material whose whole point is its interior
                # medium exported as its surface alone and rendered as if the medium were
                # not there. `path` has no volumetric scattering to put it into, so this is
                # a real limit and belongs in the reader's face rather than in the image.
                if output_node.inputs['Volume'].is_linked:
                    raise NotImplementedError(
                        "the Volume socket is linked (%s), and the `path` integrator this "
                        "scene exports to has no volumetric scattering. Only the Surface "
                        "socket can be rendered"
                        % output_node.inputs['Volume'].links[0].from_node.bl_idname)

                # HSR: the DISPLACEMENT socket, which nothing in this exporter read -- the
                # word does not occur anywhere else under `io/`. Only `Surface` was ever
                # followed, so a material that shapes its shading through Displacement
                # exported flat.
                #
                # It is not a niche socket: on Blender's own 4.1 splash scene seven of the
                # node materials link it, including the one on most of the interior walls.
                # All three of Blender's methods change the render and none of them survives
                # here, so all three share one key:
                #
                #   BUMP          Cycles differences the displacement field and perturbs the
                #                 SHADING NORMAL with it.
                #   DISPLACEMENT  true geometric displacement of the surface. There is no
                #                 exported geometry to displace -- the PLY is written from
                #                 the evaluated mesh, which Cycles displaces AFTER export.
                #   BOTH          both of the above.
                #
                # THE BUMP CASE NOW HAS A VERIFIED TRANSLATION, and this comment used to say
                # it did not ("the mapping is not the Bump node's ... no verified translation
                # of that"). That was wrong in the most useful way: the mapping IS the Bump
                # node's, exactly, and Cycles says so in its own graph transform.
                # `ShaderGraph::bump_from_displacement` (`intern/cycles/scene/shader_graph.cpp`,
                # called from `graph->finalize(scene, has_bump_from_displacement, method ==
                # DISPLACE_BOTH)`) rewrites the graph to:
                #
                #   BumpNode  distance = 1.0,  strength/filter_width at their defaults
                #                              (`filter_width` 0.1), use_object_space =
                #                              (method == DISPLACE_BOTH) -- so FALSE for BUMP
                #   Normal    <- GeometryNode "Normal"
                #   height    <- dot(<the Displacement output VECTOR>, GeometryNode "Normal")
                #   SetNormalNode -> output "Normal"   (the one bump allowed to OVERWRITE the
                #                                       shader normal, per its own comment)
                #
                # and `svm_node_displacement` (`kernel/svm/displace.h`) makes that vector
                #
                #   OBJECT space (the node default):
                #       dP = normalize(M^T . N_world);  dP *= (h - midlevel) * scale;  dP = M . dP
                #   WORLD space:
                #       dP = N_world * (h - midlevel) * scale
                #
                # For a uniformly-scaled object M = k.R, so M . n_obj = k . N_world and the
                # dot against the geometric normal collapses to a SCALAR height field:
                #
                #       height = (h - midlevel) * scale * k        (OBJECT space, uniform k)
                #       height = (h - midlevel) * scale            (WORLD space)
                #
                # which is a `math` chain over the existing Height conversion, feeding the
                # fork's `bump` texture plugin -- the same plugin the Bump NODE already
                # exports to, already validated against Cycles' `svm_node_set_bump` to 3e-12.
                # `midlevel` is a constant offset under a forward-difference bump, so it
                # cancels exactly; it is still emitted rather than dropped, because a LINKED
                # Midlevel socket is a field and does not.
                #
                # WHAT STILL BLOCKS IT is not the mapping, it is WHERE THE NORMAL GOES. Cycles
                # sets the shading normal for the WHOLE surface graph via `SetNormalNode`;
                # this exporter has no equivalent, only a per-BSDF `normalmap` socket. So the
                # bump has to be injected into whatever `cycles_material_to_dict` returned --
                # under a `twosided` wrapper, into BOTH sides of a `blendbsdf`, and into a BSDF
                # that may already carry a Normal Map (which displacement-bump OVERRIDES). That
                # recursive injection is the work, and getting it wrong is a silent wrong
                # render rather than a loud one -- which is why the loss below still fires for
                # all three methods until it is written AND measured against Cycles.
                _disp = output_node.inputs.get('Displacement')
                if _disp is not None and _disp.is_linked:
                    _cy_mat = getattr(b_mat, 'cycles', None)
                    _method = getattr(b_mat, 'displacement_method',
                                      getattr(_cy_mat, 'displacement_method', 'BUMP'))
                    export_ctx.log(
                        "Material '%s': the Material Output's Displacement socket is linked "
                        "(%s, method %s) and is not exported. Cycles shades this material "
                        "with a perturbed surface; Mitsuba will render it flat."
                        % (b_mat.name, _disp.links[0].from_node.bl_idname, _method),
                        'WARN', key='displacement_dropped')
                proxy_output = NodeProxy(output_node)
                surface_node = proxy_output.inputs["Surface"].links[0].from_node
                mat_params = cycles_material_to_dict(export_ctx, surface_node)

                # Cycles' per-material "Bump Map Correction" (defaults ON). Absent, the
                # render matches Cycles-with-it-DISABLED, which at grazing incidence is a
                # different image by up to 5.6x -- so dropping it was a silent fidelity
                # loss, not a missing nicety. `mat.cycles` only exists when the Cycles addon
                # is registered; where it is not there is no per-material setting to read
                # and Cycles' own default is the only defined answer, so that is used.
                _cy = getattr(b_mat, 'cycles', None)
                _apply_bump_map_correction(
                    mat_params,
                    bool(getattr(_cy, 'use_bump_map_correction', True)))
        except NotImplementedError as e:
            export_ctx.log(f'Export of material \'{b_mat.name}\' failed: {e.args[0]}. Exporting a dummy material instead.', 'WARN', key='dummy_material')
            mat_params = get_dummy_material(export_ctx)
    else:
        # HSR: wrapped in `twosided` like every other diffuse this file emits. A bare
        # Mitsuba `diffuse` is ONE-SIDED -- it returns black for a ray hitting the back of
        # the surface -- so a non-node material on any open mesh (a plane, a single-sided
        # wall) went black from behind, where Cycles shades both sides.
        mat_params = two_sided_bsdf({
            'type': 'diffuse',
            'reflectance': export_ctx.spectrum(b_mat.diffuse_color),
        })

    return mat_params

def export_material(export_ctx, material, b_object=None):
    mat_params = {}

    if material is None:
        return mat_params

    mat_id = material_id(material, b_object)

    export_ctx.begin_ray_visibility()
    mat_params = b_material_to_dict(export_ctx, material)
    visibility = export_ctx.end_ray_visibility()
    if visibility:
        # Recorded even when the material was already exported below: the same material on a
        # second object implies the same bits there, and the lookup is by material id.
        export_ctx.material_ray_visibility[mat_id] = visibility

    #TODO: hide emitters
    if export_ctx.data_get(mat_id) is not None:
        #material was already exported
        return

    if isinstance(mat_params, list): # Add/mix shader
        mats = {}
        for mat in mat_params:
            if mat['type'] == 'area': # Emitter
                mats['emitter'] = mat # Directly store the emitter, we don't reference emitters
            else:#bsdf
                mat['id'] = mat_id
                mats['bsdf'] = mat_id
                export_ctx.data_add(mat)
        export_ctx.exported_mats.add_material(mats, mat_id)
    else:
        if mat_params['type'] == 'area': # Emitter with no bsdf
            mats = {}
            # We want the emitter object to be "shadeless", so we need to add it a dummy, empty bsdf, because all objects have a bsdf by default in mitsuba
            if not export_ctx.data_get('empty-emitter-bsdf'): # We only need to add one of this, but we may have multiple emitter materials
                empty_bsdf = {
                    'type':'diffuse',
                    'reflectance':export_ctx.spectrum(0.0), # No interaction with light
                    'id':'empty-emitter-bsdf'
                }
                export_ctx.data_add(empty_bsdf)
            mats['bsdf'] = 'empty-emitter-bsdf'
            mats['emitter'] = mat_params
            export_ctx.exported_mats.add_material(mats, mat_id)

        else: # Usual case
            export_ctx.data_add(mat_params, mat_id)

def convert_world(export_ctx, world, ignore_background):
    """
    convert environment lighting. Constant emitter and envmaps are supported

    Params
    ------

    export_ctx: the export context
    surface_node: the final node of the shader
    ignore_background: whether we want to export blender's default background or not
    """

    params = {}

    if world is None:
        export_ctx.log('No Blender world to export.', 'INFO')
        return

    if world.use_nodes and world.node_tree is not None:
        # HSR: found by TYPE and by `is_active_output`, the way `b_material_to_dict` already
        # finds a MATERIAL output. The English UI name 'World Output' is wrong twice over: a
        # tree authored in another UI language carries the translated name (so the world was
        # dropped outright with a 'cannot find' warning on a world that is perfectly fine),
        # and a DUPLICATE output is named 'World Output.001' -- so with two outputs where
        # the active one is the duplicate, the name lookup found the INACTIVE node and
        # exported the graph Blender does not render, silently and with no warning at all.
        outputs = [n for n in world.node_tree.nodes
                   if n.bl_idname == 'ShaderNodeOutputWorld']
        output_node = next((n for n in outputs if n.is_active_output),
                           outputs[0] if outputs else None)
        if output_node is None:
            export_ctx.log('Failed to export world: Cannot find world output node.', 'WARN', key='world_dropped')
            return
        # Same silent drop as on a material, and worse here: a world Volume socket is how
        # Blender scenes get atmospheric haze, and dropping it changes every pixel.
        if 'Volume' in output_node.inputs and output_node.inputs['Volume'].is_linked:
            raise NotImplementedError(
                "The world's Volume socket is linked (%s), and the `path` integrator this "
                "scene exports to has no volumetric scattering, so the world medium would "
                "simply not be rendered."
                % output_node.inputs['Volume'].links[0].from_node.bl_idname)
        if not output_node.inputs["Surface"].is_linked:
            return
        surface_node = output_node.inputs["Surface"].links[0].from_node
        if surface_node.inputs['Strength'].is_linked:
            raise NotImplementedError("Only default emitter strength value is supported.")#TODO: value input
        strength = surface_node.inputs['Strength'].default_value

        if strength == 0: # Don't add an emitter if it emits nothing
            export_ctx.log('Ignoring envmap with zero strength.', 'INFO')
            return

        if surface_node.type in ['BACKGROUND', 'EMISSION']:
            socket = surface_node.inputs["Color"]
            if socket.is_linked:
                color_node = socket.links[0].from_node
                if color_node.type == 'TEX_ENVIRONMENT':
                    # HSR: `projection` was dropped. Mitsuba's `envmap` is equirectangular
                    # and nothing else, so a MIRROR_BALL world -- an image of a chrome
                    # sphere, a completely different mapping from direction to pixel -- was
                    # reinterpreted as a latitude-longitude map and rendered as an
                    # unrecognisable smear of the same file, with no warning.
                    #
                    # (`ShaderNodeTexEnvironment` has no `extension` property, unlike
                    # `ShaderNodeTexImage`; there is nothing to read there.)
                    projection = getattr(color_node, 'projection', 'EQUIRECTANGULAR')
                    if projection != 'EQUIRECTANGULAR':
                        export_ctx.log(
                            "Environment Texture '%s' uses the '%s' projection. Mitsuba's "
                            "`envmap` interprets its image as equirectangular only, so the "
                            "world will be lit by a different image than the Blender scene."
                            % (color_node.name, projection),
                            'WARN', key='envmap_projection')

                    # `interpolation` was dropped too. `envmap` bilinearly interpolates its
                    # image; Cycles honours the node's setting, and 'Closest' in particular
                    # is chosen deliberately -- for a pixel-art or a stepped sky it is the
                    # whole point of the texture.
                    interpolation = getattr(color_node, 'interpolation', 'Linear')
                    if interpolation not in IMAGE_INTERPOLATIONS:
                        raise NotImplementedError(
                            "Environment Texture interpolation '%s' is not a Blender "
                            "interpolation mode; expected %s."
                            % (interpolation, ', '.join(IMAGE_INTERPOLATIONS)))
                    if interpolation != 'Linear':
                        export_ctx.log(
                            "Environment Texture '%s' is set to '%s' interpolation, and "
                            "Mitsuba's `envmap` always interpolates bilinearly."
                            % (color_node.name, interpolation),
                            'WARN', key='envmap_interpolation')

                    params.update({
                        'type': 'envmap',
                        'filename': export_ctx.export_texture(color_node.image),
                        'scale': strength
                    })
                    coordinate_mat = Matrix(((0,0,1,0),(1,0,0,0),(0,1,0,0),(0,0,0,1)))
                    to_world = Matrix()#4x4 Identity
                    if color_node.inputs["Vector"].is_linked:
                        vector_node = color_node.inputs["Vector"].links[0].from_node
                        if vector_node.type != 'MAPPING':
                            raise NotImplementedError("Node: %s is not supported. Only a mapping node is supported" % vector_node.bl_idname)
                        if not vector_node.inputs["Vector"].is_linked:
                            raise NotImplementedError("The node %s should be linked with a Texture coordinate node." % vector_node.bl_idname)
                        coord_node = vector_node.inputs["Vector"].links[0].from_node
                        coord_socket = vector_node.inputs["Vector"].links[0].from_socket
                        if coord_node.type != 'TEX_COORD':
                            raise NotImplementedError("Unsupported node type: %s." % coord_node.bl_idname)
                        if coord_socket.name != 'Generated':
                            raise NotImplementedError("Link should come from 'Generated'.")
                        # HSR: READ THE MODE BEFORE READING ANY TRANSFORM SOCKET. 'Vector'
                        # and 'Normal' HIDE the Location input -- a direction has no origin
                        # -- and on Blender 5.2.0 a hidden socket is a stranger thing than
                        # "disabled": `[s.name for s in node.inputs]` still LISTS 'Location'
                        # with `enabled = False`, while `node.inputs["Location"]` RAISES
                        # `KeyError: bpy_prop_collection[key]: key "Location" not found`.
                        # Measured on this box, not inferred -- 'Point' and 'Texture' list it
                        # enabled and subscript fine; 'Vector' and 'Normal' do not. So the
                        # `is_linked` guard that used to sit here turned a mode this code
                        # MEANS to refuse into a raw KeyError out of the exporter, and the
                        # `is_identity` test below reached for the same absent socket a second
                        # time. `convert_shader_node`'s MAPPING branch already knew this and
                        # reads through `node.inputs.get`; the world path had not been updated.
                        #
                        # 'Texture' is the only mode whose general transform this code
                        # implements, and refusing every other mode outright drops the world
                        # of any scene that merely left the Mapping node on its DEFAULT --
                        # which is 'Point'. Blender 4.1's own splash scene is exactly that
                        # case: vector_type 'POINT', location (0,0,0), rotation (0,0,0),
                        # scale (1,1,1). At the identity, 'Point', 'Vector' and 'Texture' all
                        # compute the same thing (the input unchanged), so accepting them
                        # there is exact rather than approximate -- no fallback, no drift.
                        # 'Normal' is NOT included: it normalizes, so it is not the identity
                        # even at an identity transform. Non-identity 'Point'/'Vector' still
                        # raise, because 'Texture' is the INVERSE transform of 'Point' and
                        # nothing here has been checked against a reference render.
                        #
                        # A HIDDEN socket counts as its own identity rather than as a
                        # violation: Blender hides Location in 'Vector' precisely because the
                        # mode does not apply it, so "no location" and "location 0" are the
                        # same picture. Reading it as a failure would refuse a graph that is
                        # exactly representable.
                        _MAPPING_IDENTITY = (('Location', (0.0, 0.0, 0.0)),
                                             ('Rotation', (0.0, 0.0, 0.0)),
                                             ('Scale', (1.0, 1.0, 1.0)))
                        _socks = {name: vector_node.inputs.get(name)
                                  for name, _ in _MAPPING_IDENTITY}
                        if any(s is not None and s.is_linked for s in _socks.values()):
                            raise NotImplementedError("Transfrom inputs shouldn't be linked.")
                        if vector_node.vector_type not in ('TEXTURE', 'POINT', 'VECTOR'):
                            # Told apart from the identity refusal below ON PURPOSE. 'Normal'
                            # is excluded because of WHAT IT COMPUTES, not because of the
                            # numbers on this node, and reporting it as "non-identity
                            # transform" sends the reader to zero the transform -- which
                            # changes nothing and looks like the exporter lying.
                            raise NotImplementedError(
                                "Mapping mode '%s' has no Mitsuba equivalent for a world "
                                "transform: it normalizes its input, so it is not a "
                                "pass-through even at an identity transform."
                                % vector_node.vector_type)
                        if vector_node.vector_type != 'TEXTURE':
                            is_identity = all(
                                _socks[name] is None
                                or tuple(_socks[name].default_value) == ident
                                for name, ident in _MAPPING_IDENTITY
                            )
                            if not is_identity:
                                raise NotImplementedError(
                                    "Mapping mode '%s' is only supported at an identity "
                                    "transform (location 0, rotation 0, scale 1), where it "
                                    "agrees with 'Texture'; this node has a non-identity "
                                    "transform." % vector_node.vector_type)

                        # Same reason as above: a mode that hides a socket does not apply it,
                        # so the absent one contributes its identity to `to_world`.
                        rotation = (_socks['Rotation'].default_value.to_matrix()
                                    if _socks['Rotation'] is not None else Matrix())
                        scale = (_socks['Scale'].default_value if _socks['Scale'] is not None
                                 else (1.0, 1.0, 1.0))
                        location = (_socks['Location'].default_value
                                    if _socks['Location'] is not None else (0.0, 0.0, 0.0))
                        for i in range(3):
                            for j in range(3):
                                to_world[i][j] = rotation[i][j]
                            to_world[i][i] *= scale[i]
                            to_world[i][3] = location[i]
                        to_world = to_world
                    #TODO: support other types of mappings (vector, point...)
                    #change default position, apply transform and change coordinates
                    params['to_world'] = export_ctx.transform_matrix(to_world @ coordinate_mat)
                elif color_node.type == 'RGB':
                    # HSR: `Node.color` IS THE EDITOR HEADER COLOUR -- the tint you give a
                    # node in the shader editor, which defaults to a uniform grey and has
                    # nothing to do with what the node outputs. The value Blender renders
                    # with is the output socket's default, which is how this same file reads
                    # an RGB node in `convert_shader_node`.
                    #
                    # It also silently defeated the check two branches down: the default
                    # background is recognised by comparing the radiance against
                    # 0.05087608844041824, and `node.color` cannot produce that number
                    # whatever the user sets, so `ignore_background` never fired on a world
                    # driven by an RGB node.
                    color = color_node.outputs['Color'].default_value
                else:
                    raise NotImplementedError("Node type %s is not supported. Consider using an environment texture or RGB node instead." % color_node.bl_idname)
            else:
                color = socket.default_value
            if 'type' not in params: # Not an envmap
                radiance = [x * strength for x in color[:3]]
                if ignore_background and radiance == [0.05087608844041824]*3:
                    export_ctx.log("Ignoring Blender's default background...", 'INFO')
                    return
                if np.sum(radiance) == 0:
                    export_ctx.log("Ignoring background emitter with zero emission.", 'INFO')
                    return
                params.update({
                    'type': 'constant',
                    'radiance': export_ctx.spectrum(radiance)
                })
        else:
            raise NotImplementedError("Only Background and Emission nodes are supported as final nodes for World export, got '%s'" % surface_node.name)
    else:
        # Single color field for emission, no nodes
        params.update({
            'type': 'constant',
            'radiance': export_ctx.spectrum(world.color)
        })

    if export_ctx.export_ids:
        export_ctx.data_add(params, "World")
    else:
        export_ctx.data_add(params)

# Blender's World > Settings > Ray Visibility. Cycles clears the matching `PATH_RAY_*` bit,
# so the world simply is not there for rays of that type -- clearing `camera` is the standard
# way to light a scene with an HDRI without seeing it in the background.
WORLD_VISIBILITY_FLAGS = ('camera', 'diffuse', 'glossy', 'transmission', 'scatter', 'shadow')


def report_world_visibility(export_ctx, world):
    """The world ray-visibility switches that are turned OFF.

    Nothing in this exporter read them -- Mitsuba's `envmap` and `constant` emitters have no
    per-ray-type visibility, unlike a Shape, which does carry Blender's six. So a scene that
    hid its HDRI from the camera exported with the HDRI drawn across the background, which
    changes every pixel that is not covered by geometry.

    Only the switches actually turned off are reported, so a scene that leaves them alone --
    which is nearly every scene, including Blender's own 4.1 splash -- says nothing.
    """
    visibility = getattr(world, 'cycles_visibility', None)
    if visibility is None:
        return
    hidden = [f for f in WORLD_VISIBILITY_FLAGS if getattr(visibility, f, True) is False]
    if not hidden:
        return
    export_ctx.log(
        "World '%s' is hidden from %s rays. Mitsuba's environment emitters have no per-ray "
        "visibility, so the world will contribute to every ray type."
        % (world.name, ', '.join(hidden)),
        'WARN', key='world_visibility_dropped')


def export_world(export_ctx, world, ignore_background):
    '''
    export_ctx: export context
    world: blender 'world' object
    ignore_background: whether we ignore blender's default grey background or not.
    '''

    if world is not None:
        report_world_visibility(export_ctx, world)

    try:
        convert_world(export_ctx, world, ignore_background)
    except NotImplementedError as err:
        export_ctx.log("Error while exporting world: %s. Not exporting it." % err.args[0], 'WARN', key='world_dropped')
