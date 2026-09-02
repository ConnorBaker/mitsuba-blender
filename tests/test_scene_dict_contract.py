"""Contract tests on the EXPORTED DICT itself -- no render, no reference image.

The render-comparison tests in this directory are the ground truth and are irreplaceable, but
they are slow, they need a GPU, and a wrong number in the exported dict reaches them only as a
slightly-off image that a tolerance may swallow. Several defects found on this exporter were
of exactly that shape: correct-looking output, wrong scene.

Everything below would have caught a real bug at essentially zero cost:

  * the integrator's depth mapping. Cycles' counters EXCLUDE the first scattering event and
    Mitsuba's INCLUDE it, so `max_depth = max_bounces + 2`. Exporting it 1:1 rendered every
    scene one bounce short -- invisible in a converged scene, 33% low at `max_bounces = 1`
    in a closed box. (The per-lobe budgets this bullet used to cover were REMOVED from
    `path` on 2026-09-02 as nonphysical variance controls; the exporter now emits NONE of
    them and warns when a scene's per-lobe setting binds. The dict must stay clean of the
    removed keys, because `path` refuses them by name and an exported scene would fail to
    load.)

  * a lamp's ray visibility. A Blender AREA light carries `visible_camera = False` out of the
    box, so Cycles does not draw lamps to the camera; the exporter dropped the switch and
    Mitsuba drew every lamp at full emitter radiance. In a furnace box that was a 4.07x error
    in the mean while the MEDIAN was within 4%, which is precisely the kind of defect an
    image-difference tolerance is bad at seeing and a dict assertion is good at.

  * a switch that CANNOT be expressed must be refused rather than dropped. A delta emitter has
    no surface to hang ray visibility on, so `visible_diffuse = False` on a point lamp changes
    which surfaces it lights and has no Mitsuba equivalent. Dropping it silently would render
    a scene Blender would not.
"""

import importlib

import mitsuba as mi
# The exporter builds `mi.ScalarTransform4f` for every lamp's `to_world`, and Mitsuba refuses
# to expose any type before a variant is chosen ("cannot import name 'ScalarTransform4f'").
# `scalar_rgb` is what the other tests in this directory select, and nothing here renders.
mi.set_variant("scalar_rgb")

import bpy
import pytest


class _NullProgress:
    """`scene_to_dict` drives a progress bar; nothing here needs one."""

    def progress_update(self, value):
        pass


def _module(name):
    # The addon package is literally named `mitsuba-blender`, so it is not importable with
    # the `import` statement and every test in this directory reaches it this way.
    return importlib.import_module(name)


def _empty_scene(**cycles):
    """A scene with nothing in it, Cycles selected, and the given bounce settings applied.

    Any per-lobe bounce NOT set explicitly is raised to `max_bounces`: Blender's factory
    defaults bind (diffuse/glossy 4 against max_bounces 12), and a binding budget is an
    `ExportLoss` (key `per_lobe_bounces`) since the per-lobe replication was removed --
    the exporter refuses to silently render transport Cycles would truncate. Tests about
    anything else use the documented remedy; `test01` binds them ON PURPOSE and covers
    both the refusal and the accepted-loss dict."""
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    for key, value in cycles.items():
        assert hasattr(scene.cycles, key), f"Blender {bpy.app.version_string} has no cycles.{key}"
        setattr(scene.cycles, key, value)
    for lobe in ('diffuse_bounces', 'glossy_bounces', 'transmission_bounces'):
        if lobe not in cycles:
            setattr(scene.cycles, lobe, int(scene.cycles.max_bounces))
    return scene


def _to_dict():
    exporter = _module("mitsuba-blender.io.exporter")
    converter = exporter.SceneConverter()
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get(), _NullProgress())
    return converter.export_ctx.scene_data


def _to_dict_in(directory):
    """`_to_dict`, but with somewhere to put the files the exporter writes.

    Anything with geometry writes -- a PLY per mesh part, a text file per curve set -- and
    `ExportContext.directory` defaults to the empty string, which lands them in the process's
    working directory. Tests that only build lamps never noticed.
    """
    exporter = _module("mitsuba-blender.io.exporter")
    converter = exporter.SceneConverter()
    converter.export_ctx.directory = str(directory)
    converter.scene_to_dict(bpy.context.evaluated_depsgraph_get(), _NullProgress())
    return converter.export_ctx.scene_data


def _add_hair(count=20, render_step=2, child_type='NONE', **settings_attrs):
    """A grid with one HAIR particle system, and the material the strands take."""
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=2.0)
    obj = bpy.context.active_object
    obj.data.materials.append(bpy.data.materials.new('Fur'))
    bpy.ops.object.particle_system_add()
    settings = obj.particle_systems[0].settings
    settings.type = 'HAIR'
    settings.render_type = 'PATH'
    settings.count = count
    settings.hair_length = 0.5
    settings.render_step = render_step
    settings.child_type = child_type
    for key, value in settings_attrs.items():
        assert hasattr(settings, key), f"Blender {bpy.app.version_string} has no settings.{key}"
        setattr(settings, key, value)
    return obj, settings


def _curve_blocks(scene_data, directory):
    """The `linearcurve` plugin's control points, READ BACK OFF DISK, one list per curve."""
    found = _plugins(scene_data, lambda p: p.get('type') == 'linearcurve')
    assert len(found) == 1, f"expected one linearcurve plugin, got {len(found)}"
    import os
    path = os.path.join(str(directory), *found[0]['filename'].split('/'))
    raw = open(path).read()
    return found[0], [[[float(x) for x in line.split()] for line in block.split('\n') if line.strip()]
                      for block in raw.split('\n\n') if block.strip()]


def _evaluated_counts(obj, settings):
    dg = bpy.context.evaluated_depsgraph_get()
    psys = obj.evaluated_get(dg).particle_systems[0]
    return len(psys.particles), len(psys.child_particles)


def _plugins(scene_data, predicate):
    return [v for v in scene_data.values() if isinstance(v, dict) and predicate(v)]


def _the_integrator(scene_data):
    found = _plugins(scene_data, lambda p: p.get('type') == 'path')
    assert len(found) == 1, f"expected exactly one path integrator, got {len(found)}"
    return found[0]


def _add_lamp(kind, **data_attrs):
    light = bpy.data.lights.new('L', type=kind)
    for key, value in data_attrs.items():
        assert hasattr(light, key), f"Blender {bpy.app.version_string} has no light.{key}"
        setattr(light, key, value)
    obj = bpy.data.objects.new('L', light)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def test01_integrator_depths_follow_cycles_bounce_semantics(monkeypatch):
    """`max_depth` is `max_bounces + 2`; the per-lobe budgets are NOT exported at all.

    The scene sets BINDING per-lobe bounces on purpose, which exercises both halves of the
    removal: (a) without an accepted loss the export REFUSES -- Cycles would truncate
    transport Mitsuba renders in full, and rendering a different scene silently is the
    exporter's named failure mode; (b) with the loss accepted, the dict carries the depth
    mapping and NONE of the removed keys. The absence half has teeth: `path` refuses
    `diffuse_max_depth` / `glossy_max_depth` / `transmission_max_depth` by name (removed
    2026-09-02 as nonphysical variance controls), so a dict that still carried one would
    fail to load, and binding values mean a reintroduced mapping cannot hide behind
    values that happen to be inert.
    """
    _empty_scene(max_bounces=3, diffuse_bounces=2, glossy_bounces=1,
                 transmission_bounces=0, transparent_max_bounces=5)

    export_context = _module("mitsuba-blender.io.exporter.export_context")
    monkeypatch.delenv('MITSUBA_BLENDER_ALLOW_LOSS', raising=False)
    with pytest.raises(export_context.ExportLoss, match='per_lobe_bounces'):
        _to_dict()

    monkeypatch.setenv('MITSUBA_BLENDER_ALLOW_LOSS', 'per_lobe_bounces')
    integrator = _the_integrator(_to_dict())

    assert integrator['max_depth'] == 5, "max_depth must be max_bounces + 2"
    for removed in ('diffuse_max_depth', 'glossy_max_depth', 'transmission_max_depth'):
        assert removed not in integrator, \
            f"{removed} must not be exported: path refuses it and the scene would not load"
    # Deliberately 1:1 -- Cycles budgets null crossings on their own counter and Mitsuba's
    # `transparent_max_depth` counts the same events.
    assert integrator['transparent_max_depth'] == 5


def test02_max_bounces_zero_still_renders_direct_lighting():
    """Cycles' `max_bounces = 0` already includes direct lighting; Mitsuba needs 2 for that.

    This is the boundary the +2 exists for. `max_depth = 1` renders only directly visible
    emitters and returns an exactly black image for a scene whose lamp is out of frame.
    """
    _empty_scene(max_bounces=0, diffuse_bounces=0, glossy_bounces=0,
                 transmission_bounces=0, transparent_max_bounces=0)
    integrator = _the_integrator(_to_dict())
    assert integrator['max_depth'] == 2
    assert 'diffuse_max_depth' not in integrator


def test03_an_area_lamp_is_not_drawn_to_the_camera():
    """Blender lamps default to `visible_camera = False`, and the export must carry that."""
    _empty_scene()
    lamp = _add_lamp('AREA', shape='SQUARE', size=1.0)
    assert lamp.visible_camera is False, \
        "Blender changed its default; this test's premise needs rechecking, not its assertion"

    lamps = _plugins(_to_dict(), lambda p: 'emitter' in p and p.get('type') == 'rectangle')
    assert len(lamps) == 1
    assert lamps[0].get('visible_camera') is False, \
        "the lamp would be drawn to the camera at full emitter radiance; Cycles draws nothing"


def test04_an_area_lamp_that_IS_camera_visible_stays_visible():
    """VACUITY CONTROL: the property above must track Blender rather than be hard-coded off.

    Without this, an exporter that unconditionally wrote `visible_camera: False` on every lamp
    would pass test03 while being just as wrong in the other direction.
    """
    _empty_scene()
    lamp = _add_lamp('AREA', shape='SQUARE', size=1.0)
    lamp.visible_camera = True

    lamps = _plugins(_to_dict(), lambda p: 'emitter' in p and p.get('type') == 'rectangle')
    assert len(lamps) == 1
    assert 'visible_camera' not in lamps[0], \
        "only non-default switches are emitted, so a camera-visible lamp carries no property"


def test05_a_delta_lamp_with_an_inexpressible_switch_is_refused():
    """`visible_diffuse = False` on a point lamp has no Mitsuba equivalent, so it must raise."""
    export_context = _module("mitsuba-blender.io.exporter.export_context")
    _empty_scene()
    lamp = _add_lamp('POINT', shadow_soft_size=0.0)
    lamp.visible_diffuse = False

    with pytest.raises(export_context.ExportLoss) as excinfo:
        _to_dict()
    assert 'visible_diffuse' in str(excinfo.value)


def test06_a_delta_lamp_with_only_the_default_switch_is_accepted():
    """VACUITY CONTROL for test05, and the reason it is not simply "delta lamps raise".

    `visible_camera` is off on EVERY Blender lamp, and a delta emitter has no surface for a
    camera ray to hit, so dropping that one is exact. If the refusal were written on "any
    cleared switch" it would reject every point lamp in every scene.
    """
    _empty_scene()
    _add_lamp('POINT', shadow_soft_size=0.0)

    emitters = _plugins(_to_dict(), lambda p: p.get('type') == 'point')
    assert len(emitters) == 1
    assert 'visible_camera' not in emitters[0]


def _lamp_with_blackbody(kind, temperature, **data_attrs):
    """A lamp whose colour comes from a node graph, as Blender's own splash scenes build them."""
    obj = _add_lamp(kind, **data_attrs)
    light = obj.data
    light.use_nodes = True
    tree = light.node_tree
    for node in list(tree.nodes):
        tree.nodes.remove(node)
    out = tree.nodes.new('ShaderNodeOutputLight')
    emission = tree.nodes.new('ShaderNodeEmission')
    blackbody = tree.nodes.new('ShaderNodeBlackbody')
    blackbody.inputs['Temperature'].default_value = temperature
    tree.links.new(blackbody.outputs['Color'], emission.inputs['Color'])
    tree.links.new(emission.outputs['Emission'], out.inputs['Surface'])
    # The premise of the test: the flat colour the exporter used to read is still white, so
    # a lamp exported from it alone is colourless.
    assert tuple(light.color) == (1.0, 1.0, 1.0)
    return obj


def _the_emission_node(b_light_data):
    """The Emission node feeding the active Light Output, which Blender creates by default."""
    nt = b_light_data.node_tree
    assert nt is not None, "Blender gives every lamp a node tree; this one has none"
    outs = [n for n in nt.nodes if n.bl_idname == 'ShaderNodeOutputLight']
    out = next((n for n in outs if n.is_active_output), outs[0] if outs else None)
    assert out is not None and out.inputs['Surface'].is_linked
    node = out.inputs['Surface'].links[0].from_node
    assert node.type == 'EMISSION', f"expected the default Emission node, got {node.type!r}"
    return node


def _radiance(plugin):
    return plugin['emitter']['radiance'] if 'emitter' in plugin else plugin['intensity']


def _find_blackbody(node):
    """The temperature of any `blender_blackbody` anywhere inside a radiance expression."""
    if isinstance(node, dict):
        if node.get('type') == 'blender_blackbody':
            return node.get('temperature')
        for value in node.values():
            found = _find_blackbody(value)
            if found is not None:
                return found
    return None


@pytest.mark.parametrize('kind,temperature,predicate,data_attrs', [
    ('AREA', 3500.0, lambda p: 'emitter' in p and p.get('type') == 'rectangle',
     {'shape': 'SQUARE', 'size': 1.0}),
    ('SPOT', 5000.0, lambda p: p.get('type') == 'spot', {}),
], ids=['area', 'spot'])
def test07_a_lamp_drives_its_colour_from_its_node_tree(kind, temperature, predicate,
                                                       data_attrs):
    """A lamp's shader graph must reach the export, not just `light.color`.

    `light_strength` read `b_light_data.color` and nothing else. Every lamp that takes its
    colour from a node tree carries the untouched default (1, 1, 1) there, so all of them
    exported WHITE -- silently, with nothing in the log.

    Measured on Blender's 4.1 splash scene, where 15 of 23 lamps are `Emission` fed by
    `Blackbody`: with the lamps isolated and the mesh emitters subtracted, the 3500 K group
    rendered at R 0.5971 / B 2.3071 of Cycles. Normalised to green, Cycles' warm lamps are
    1.89 / 1.00 / 0.43 and the export produced 1.08 / 1.00 / 0.94 -- neutral light where the
    reference has orange. The whole-frame cast was R 0.914 / B 1.101, and it went to
    R 0.9991 / B 1.0031 once the graph was exported.

    The two lamp families are separate CASES, not one loop, because they take DIFFERENT code
    paths -- an area lamp becomes a `rectangle` shape carrying an `area` emitter, a spot becomes
    a delta `spot` plugin with an `intensity` -- and fixing one leaves the other white. Written
    as a loop the first failure short-circuits the second, so a run against the unfixed exporter
    reports the area defect and says nothing at all about the spot one.
    """
    _empty_scene()
    _lamp_with_blackbody(kind, temperature, **data_attrs)
    found = _plugins(_to_dict(), predicate)
    assert len(found) == 1, f"{kind}: expected one lamp plugin, got {len(found)}"
    got = _find_blackbody(_radiance(found[0]))
    assert got == temperature, (
        f"{kind} lamp exported without its Blackbody node (found {got!r}); its colour "
        f"would render neutral where Cycles renders {temperature:.0f} K")


def test08_a_lamp_whose_graph_is_the_untouched_default_keeps_its_flat_colour():
    """VACUITY CONTROL for test07, in both directions.

    An exporter that attached a blackbody unconditionally would pass test07 while corrupting
    every ordinary lamp, and one that wrapped a no-op multiply around every lamp would rewrite
    values that were already correct. A plain coloured lamp must come out as exactly that
    colour, with nothing wrapped around it.

    Note this is NOT the "no node tree" case, and the first draft of this test asserted it was:
    Blender hands every new lamp `use_nodes = True` and a default graph (the property is
    deprecated and slated to disappear in 6.0), so `assert lamp.data.use_nodes is False` fails
    on a lamp nobody touched. That makes the control STRONGER than intended -- the exporter
    really does walk a graph here, and must still decide that white Emission at strength 1.0
    changes nothing.
    """
    _empty_scene()
    lamp = _add_lamp('AREA', shape='SQUARE', size=1.0, color=(1.0, 0.5, 0.25), energy=10.0)
    emission = _the_emission_node(lamp.data)
    assert not emission.inputs['Color'].is_linked and not emission.inputs['Strength'].is_linked
    assert tuple(emission.inputs['Color'].default_value)[:3] == (1.0, 1.0, 1.0)
    assert emission.inputs['Strength'].default_value == 1.0

    found = _plugins(_to_dict(), lambda p: 'emitter' in p and p.get('type') == 'rectangle')
    assert len(found) == 1
    radiance = _radiance(found[0])
    assert _find_blackbody(radiance) is None, "no lamp graph asks for one; none may be invented"
    assert radiance.get('type') == 'rgb', \
        f"a flat lamp colour must export as a plain rgb spectrum, got {radiance.get('type')!r}"
    # The ratios are the lamp's colour; the absolute scale is Cycles' per-type normalisation.
    r, g, b = radiance['value']
    assert abs(g / r - 0.5) < 1e-6 and abs(b / r - 0.25) < 1e-6, \
        f"lamp colour did not survive export: {radiance['value']}"


def test09_hair_particles_become_curves_with_cycles_own_radius_profile(tmp_path):
    """A PATH hair system is geometry, and it must reach the exported scene.

    `scene_to_dict` instances OBJECT and COLLECTION particle systems and falls off the end of
    that if/elif for PATH with no else, so a groomed carpet exported as bare floor -- silently.
    On Blender's own 4.1 splash scene, whose two 10,000-strand systems carpet the living room,
    Mitsuba came out 1.63x and 1.50x too BRIGHT in the two 256x256 blocks covering it: a flat
    diffuse floor does not self-shadow the way a pile of strands does.

    Every number asserted here is Cycles' own, from `intern/cycles/blender/curves.cpp`:

      * `ren_step = (1 << render_step) + 1` control points per strand;
      * `radius = rad_scale * 0.5`, `root = radius * rad_root`, `tip = radius * rad_tip`;
      * per key, `shaperadius(shape, root, tip, time)` on the ARC-LENGTH parameter, which at
        `shape = 0` is the straight line `(1 - t)(root - tip) + tip`;
      * the last key's radius is 0 when `use_close_tip` is set.

    Checking only that a `linearcurve` appeared would pass on curves of the wrong length, in
    the wrong places, at the wrong thickness -- which is why the file is read back and its
    numbers compared against the formula rather than against themselves.
    """
    _empty_scene()
    # THICK_LINEAR is the one Cycles curve shape `linearcurve` reproduces exactly; the default
    # RIBBONS is a reported loss and is its own test below.
    bpy.context.scene.cycles_curves.shape = 'THICK_LINEAR'
    obj, settings = _add_hair(count=20, render_step=2, child_type='NONE',
                              radius_scale=0.02, root_radius=1.0, tip_radius=0.25,
                              shape=0.0, use_close_tip=True)

    plugin, blocks = _curve_blocks(_to_dict_in(tmp_path), tmp_path)
    n_parents, n_children = _evaluated_counts(obj, settings)
    assert n_children == 0, "this case is deliberately parents-only"
    assert len(blocks) == n_parents, f"{len(blocks)} curves for {n_parents} strands"

    # The strands' BSDF must actually be in the dict. `export_material` re-converts the node
    # graph BEFORE it checks whether the material is already exported, and an object-space
    # Texture Coordinate is refused outside an object export -- so exporting the hair's
    # material after `export_object` closed its window fails and leaves this ref dangling at
    # a name nothing defines. Mitsuba only notices when the scene is built.
    ref = plugin.get('bsdf')
    assert isinstance(ref, dict) and ref.get('type') == 'ref', f"no bsdf reference: {ref!r}"
    scene_data = _to_dict_in(tmp_path)
    assert ref['id'] in scene_data, (
        f"the curves reference {ref['id']!r}, which nothing in the scene defines "
        f"(have: {sorted(k for k in scene_data if 'Fur' in k or 'bsdf' in k)})")

    expected_points = (1 << settings.render_step) + 1
    half = settings.radius_scale * 0.5
    root_r, tip_r = half * settings.root_radius, half * settings.tip_radius

    for i, points in enumerate(blocks):
        assert len(points) == expected_points, (i, len(points), expected_points)
        radii = [p[3] for p in points]
        assert abs(radii[0] - root_r) < 1e-9, (i, radii[0], root_r)
        assert radii[-1] == 0.0, (i, radii[-1])
        # Arc length along the strand is what Cycles parameterises the taper by, so re-derive
        # it here rather than assuming the control points are evenly spaced.
        lengths = [0.0]
        for a, b in zip(points, points[1:]):
            step = sum((a[k] - b[k]) ** 2 for k in range(3)) ** 0.5
            lengths.append(lengths[-1] + step)
        total = lengths[-1]
        assert total > 0.0, f"curve {i} has zero length"
        for j, (length, radius) in enumerate(zip(lengths, radii)):
            if j == len(radii) - 1:
                continue                     # closed tip, asserted above
            t = length / total
            assert abs(radius - ((1.0 - t) * (root_r - tip_r) + tip_r)) < 1e-6, (i, j, radius, t)


def test10_a_hair_system_with_children_draws_ONLY_the_children(tmp_path):
    """Cycles does not draw the parents once a system has children.

        totcurves = totchild
        if (childtype == 0 || totchild == 0) totcurves += totparts
        pa_no = (childtype != 0 && totchild != 0) ? totparts : 0

    Both halves of that are load-bearing and they fail in opposite directions: exporting
    parents as well double-draws the carpet, and exporting only the parents misses 15 of every
    16 strands -- Blender's 4.1 splash scene has 10,000 parents against 150,000 children.
    """
    _empty_scene()
    bpy.context.scene.cycles_curves.shape = 'THICK_LINEAR'
    obj, settings = _add_hair(count=8, render_step=1, child_type='SIMPLE')
    settings.rendered_child_count = 4

    n_parents, n_children = _evaluated_counts(obj, settings)
    assert n_children > 0, "the premise of this test is a system that HAS children"
    _, blocks = _curve_blocks(_to_dict_in(tmp_path), tmp_path)
    assert len(blocks) == n_children, (
        f"{len(blocks)} curves exported; Cycles draws {n_children} children and none of the "
        f"{n_parents} parents (parents+children would be {n_parents + n_children})")


def test11_an_OBJECT_particle_system_is_still_instanced_not_curved(tmp_path):
    """VACUITY CONTROL: hair export must not capture the systems that already worked.

    An OBJECT system instances the referenced object, which this exporter has always handled.
    A hair path that fired on every particle system would replace those instances with tubes
    while every count in test09 still came out right.
    """
    _empty_scene()
    bpy.ops.mesh.primitive_cube_add(size=0.1)
    instanced = bpy.context.active_object
    obj, settings = _add_hair(count=6, render_step=1, child_type='NONE')
    settings.render_type = 'OBJECT'
    settings.instance_object = instanced

    scene_data = _to_dict_in(tmp_path)
    assert _plugins(scene_data, lambda p: p.get('type') == 'linearcurve') == [], \
        "an OBJECT particle system instances geometry; it is not a curve set"


def test12_cycles_default_ribbon_curves_are_reported_not_rendered_over(tmp_path):
    """Cycles' default curve shape is a flat camera-facing ribbon; `linearcurve` is a tube.

    The strands land in the right places at the right radii, but a ribbon presents a sheet to
    every ray that is not a camera ray, so it shadows and bounces differently. That is a real
    divergence between the two scenes and it is refused rather than dropped -- the same rule
    the rest of this exporter follows.
    """
    _empty_scene()
    assert bpy.context.scene.cycles_curves.shape == 'RIBBONS', \
        "this test asserts the behaviour on Cycles' DEFAULT; the default changed"
    _add_hair(count=4, render_step=1, child_type='NONE')

    exporter = _module("mitsuba-blender.io.exporter")
    with pytest.raises(exporter.export_context.ExportLoss) as excinfo:
        _to_dict_in(tmp_path)
    assert 'hair_curve_shape' in str(excinfo.value)

def test13_hair_shaded_by_a_Generated_coordinate_is_refused(tmp_path):
    """Cycles' hair Generated coordinate is per-CURVE; a Mitsuba curve carries no attributes.

    `intern/cycles/blender/curves.cpp` gives each strand one value taken from its root --
    `generated[i] = first_key_position * size - loc` -- while the mesh form is per-vertex and
    is baked into the PLY. `linearcurve` has no attribute buffer of either shape (the base
    `Shape::has_attribute` answers false for it), so a material reading Generated would fail
    INSIDE the renderer on an unknown attribute name. Refused at export instead, and the
    strands fall back to `default-bsdf` only once the loss is accepted.

    This is the exact material the splash-scene carpet uses, which is why it is a test and not
    a hypothetical.
    """
    _empty_scene()
    bpy.context.scene.cycles_curves.shape = 'THICK_LINEAR'
    obj, _ = _add_hair(count=4, render_step=1, child_type='NONE')
    material = obj.data.materials[0]
    material.use_nodes = True
    tree = material.node_tree
    coord = tree.nodes.new('ShaderNodeTexCoord')
    noise = tree.nodes.new('ShaderNodeTexNoise')
    principled = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
    tree.links.new(coord.outputs['Generated'], noise.inputs['Vector'])
    tree.links.new(noise.outputs['Color'], principled.inputs['Base Color'])

    exporter = _module("mitsuba-blender.io.exporter")
    with pytest.raises(exporter.export_context.ExportLoss) as excinfo:
        _to_dict_in(tmp_path)
    assert 'hair_generated_coordinate' in str(excinfo.value)


# ---------------------------------------------------------------------------------------------
# The world's Mapping node. `node.inputs[name]` is NOT a total function over the sockets you can
# SEE, and the world path was written as though it were.
# ---------------------------------------------------------------------------------------------
#
# Measured on Blender 5.2.0 rather than inferred, because the behaviour is genuinely odd:
# a Mapping node in 'Vector' or 'Normal' mode still LISTS 'Location' when you iterate
# `node.inputs` (with `enabled = False`), while `node.inputs["Location"]` raises
# `KeyError: bpy_prop_collection[key]: key "Location" not found`. So a guard that reads
# `inputs["Location"].is_linked` to REFUSE those modes crashes with a raw KeyError before it can
# refuse anything -- and a user sees an exporter traceback instead of "this mode is unsupported".
# `test_the_probe_that_found_this_still_holds` pins the Blender behaviour itself, so that if a
# later Blender makes the subscript total, these tests are re-read rather than silently kept.


def _env_image(tmp_path, size=8):
    """A tiny saved EXR. `convert_world` calls `export_texture` on the image BEFORE it reaches
    the Mapping block, so an unsaved generated image never gets us to the code under test."""
    img = bpy.data.images.new('sky', width=size * 2, height=size, float_buffer=True)
    img.file_format = 'OPEN_EXR'
    img.filepath_raw = str(tmp_path / 'sky.exr')
    img.save()
    return img


def _world_with_mapping(tmp_path, vector_type, location=(0.0, 0.0, 0.0),
                        rotation=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)):
    """TexCoord.Generated -> Mapping(<vector_type>) -> Environment Texture -> Background."""
    scene = _empty_scene()
    world = bpy.data.worlds.new('W')
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld')
    bg = nt.nodes.new('ShaderNodeBackground')
    env = nt.nodes.new('ShaderNodeTexEnvironment')
    mapping = nt.nodes.new('ShaderNodeMapping')
    texco = nt.nodes.new('ShaderNodeTexCoord')
    env.image = _env_image(tmp_path)
    mapping.vector_type = vector_type
    # Set through `.get`, for the same reason the exporter now reads through it: assigning
    # `inputs["Location"]` on a VECTOR-mode node would raise here and the fixture would fail
    # for the very reason it is testing.
    for name, value in (('Location', location), ('Rotation', rotation), ('Scale', scale)):
        sock = mapping.inputs.get(name)
        if sock is not None:
            sock.default_value = value
    nt.links.new(texco.outputs['Generated'], mapping.inputs['Vector'])
    nt.links.new(mapping.outputs['Vector'], env.inputs['Vector'])
    nt.links.new(env.outputs['Color'], bg.inputs['Color'])
    nt.links.new(bg.outputs['Background'], out.inputs['Surface'])
    return scene


def _the_envmap(scene_data):
    found = _plugins(scene_data, lambda p: p.get('type') == 'envmap')
    assert len(found) == 1, f"expected exactly one envmap, got {len(found)}"
    return found[0]


def test_the_probe_that_found_this_still_holds() -> None:
    """The Blender behaviour the fix is shaped around, asserted directly.

    If a future Blender makes `inputs[name]` total over hidden sockets this fails, and the
    right response is to re-read the world path -- not to delete this test. A fix whose reason
    has silently stopped being true is how the next defect gets introduced.
    """
    world = bpy.data.worlds.new('probe')
    world.use_nodes = True
    m = world.node_tree.nodes.new('ShaderNodeMapping')
    for mode in ('POINT', 'TEXTURE'):
        m.vector_type = mode
        assert m.inputs['Location'].enabled, mode
    for mode in ('VECTOR', 'NORMAL'):
        m.vector_type = mode
        assert 'Location' in [s.name for s in m.inputs], (
            f"{mode}: iteration no longer lists the hidden socket, so `.get` may behave differently"
        )
        assert not [s for s in m.inputs if s.name == 'Location'][0].enabled, mode
        with pytest.raises(KeyError):
            m.inputs['Location']
        assert m.inputs.get('Location') is None, f"{mode}: `.get` must be the safe reader"


@pytest.mark.parametrize('vector_type', ['POINT', 'TEXTURE', 'VECTOR'])
def test_an_identity_mapping_exports_an_identity_world_transform(vector_type, tmp_path) -> None:
    """At the identity, 'Point', 'Vector' and 'Texture' all compute the same thing, so all three
    must reach the same `to_world`. VECTOR is the case that used to raise KeyError.

    The assertion is on the TRANSFORM, not merely on "it did not raise": an exporter that
    swallowed the hidden socket and left `location` uninitialised would also not raise.
    """
    _world_with_mapping(tmp_path, vector_type)
    envmap = _the_envmap(_to_dict_in(tmp_path))
    expected = mi.ScalarTransform4f(
        [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert envmap['to_world'] == expected, (
        f"{vector_type} at the identity must export the bare coordinate change, got "
        f"{envmap['to_world']}"
    )


@pytest.mark.parametrize('vector_type', ['POINT', 'VECTOR'])
def test_a_non_identity_unsupported_mode_is_REFUSED_not_crashed(vector_type, tmp_path) -> None:
    """The mode gate must speak before any transform socket is read. A KeyError here is the
    bug: it is indistinguishable, to the person running the export, from the exporter being
    broken rather than from the graph being unsupported.

    'Vector' ignores Location, so its non-identity has to come from Scale -- a Location-only
    perturbation is genuinely an identity in that mode and must NOT raise.
    """
    exporter = _module("mitsuba-blender.io.exporter")
    _world_with_mapping(tmp_path, vector_type, scale=(2.0, 2.0, 2.0))
    with pytest.raises(exporter.export_context.ExportLoss) as excinfo:
        _to_dict_in(tmp_path)
    # ExportLoss is the channel a USER meets -- `convert_world` runs behind the exporter's
    # declared-loss `log(..., 'WARN', key=...)`, so the bare NotImplementedError never escapes.
    # The message is asserted because "it raised something" is exactly what the KeyError did.
    assert 'identity transform' in str(excinfo.value)
    assert 'KeyError' not in str(excinfo.value)


def test_a_vector_mode_mapping_with_only_a_location_is_still_an_identity(tmp_path) -> None:
    """A hidden socket is not a violation. Blender hides Location in 'Vector' BECAUSE the mode
    does not apply it, so "no location" and "location 0" are the same picture -- refusing this
    graph would drop a world that is exactly representable.

    The location is set on the node while it is still in POINT mode and the mode flipped after,
    so the value really is sitting there unused; a fixture that could not set it would be
    symmetric under the thing this tests for.
    """
    scene = _world_with_mapping(tmp_path, 'POINT', location=(5.0, -3.0, 1.0))
    mapping = next(n for n in scene.world.node_tree.nodes if n.type == 'MAPPING')
    assert tuple(mapping.inputs['Location'].default_value) == (5.0, -3.0, 1.0)
    mapping.vector_type = 'VECTOR'
    envmap = _the_envmap(_to_dict_in(tmp_path))
    expected = mi.ScalarTransform4f(
        [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert envmap['to_world'] == expected


def test_normal_mode_is_refused_by_name(tmp_path) -> None:
    """'Normal' NORMALISES, so it is not a pass-through even at an identity transform. It must
    be refused whatever its sockets say -- and refused cleanly, which is the whole point: it is
    the mode that hides two sockets rather than one."""
    exporter = _module("mitsuba-blender.io.exporter")
    _world_with_mapping(tmp_path, 'NORMAL')
    with pytest.raises(exporter.export_context.ExportLoss) as excinfo:
        _to_dict_in(tmp_path)
    # And it must be refused for the RIGHT REASON. Falling through to the identity test would
    # report "this node has a non-identity transform" on a node whose transform IS the
    # identity, which sends the reader to zero a transform that is already zero.
    assert 'normalizes its input' in str(excinfo.value)
    assert 'non-identity transform' not in str(excinfo.value)

def test20_a_spot_with_radius_is_a_sphere_carrying_a_blender_lamp_emitter():
    """Cycles' spot with `shadow_soft_size > 0` IS a sphere with the cone attenuation
    applied per sampled point. The export used to spell that as `area` + the
    `blender_light_attenuation` radiance texture (which needed `si.wi` patched into
    `area.cpp` at every texture-eval site); the attenuation is now OWNED by the
    `blender_lamp` emitter, so the dict must carry that emitter -- with the cone
    parameters spelled exactly as Cycles computes them."""
    import math as _math
    _empty_scene()
    # Soft Falloff (Blender's default) + a radius is Cycles' ad-hoc oriented-disk model,
    # which the exporter refuses; the sphere model needs it OFF.
    lamp = _add_lamp('SPOT', shadow_soft_size=0.1, spot_size=_math.radians(60.0),
                     spot_blend=0.4, use_soft_falloff=False)

    spheres = _plugins(_to_dict(), lambda p: p.get('type') == 'sphere')
    assert len(spheres) == 1
    emitter = spheres[0]['emitter']
    assert emitter['type'] == 'blender_lamp'
    assert emitter['mode'] == 'SPOT'
    cos_half = _math.cos(_math.radians(30.0))
    assert abs(emitter['cos_half_spot_angle'] - cos_half) < 1e-6
    assert abs(emitter['spot_smooth'] - 1.0 / ((1.0 - cos_half) * 0.4)) < 1e-4
    assert 'to_object' in emitter
    # The retired spelling must be GONE, not merely accompanied.
    assert emitter.get('radiance', {}).get('type') != 'blender_light_attenuation'


def test21_an_area_lamp_with_spread_carries_a_blender_lamp_emitter():
    """A non-default `spread` becomes the `blender_lamp` AREA_SPREAD emitter; the default
    180-degree spread stays a plain `area` (Cycles' own constants for it are FLT_MAX and
    1/FLT_MAX, whose product is numerically fragile, so no attenuation is emitted at all).
    The second half is the negative control: without it, an exporter that wrapped EVERY
    area lamp would pass the first."""
    import math as _math
    _empty_scene()
    _add_lamp('AREA', shape='SQUARE', size=1.0, spread=_math.radians(45.0))
    lamps = _plugins(_to_dict(), lambda p: 'emitter' in p and p.get('type') == 'rectangle')
    assert len(lamps) == 1
    emitter = lamps[0]['emitter']
    assert emitter['type'] == 'blender_lamp'
    assert emitter['mode'] == 'AREA_SPREAD'
    half = _math.radians(22.5)
    assert abs(emitter['tan_half_spread'] - _math.tan(half)) < 1e-6
    assert abs(emitter['normalize_spread'] - 1.0 / (_math.tan(half) - half)) < 1e-4

    _empty_scene()
    _add_lamp('AREA', shape='SQUARE', size=1.0)      # default spread = 180 degrees
    lamps = _plugins(_to_dict(), lambda p: 'emitter' in p and p.get('type') == 'rectangle')
    assert len(lamps) == 1
    assert lamps[0]['emitter']['type'] == 'area', \
        "the default spread must stay a plain area emitter, with no attenuation at all"
