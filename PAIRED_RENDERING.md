# Blender 5.3.1 paired rendering

Use matching Blender, Mitsuba and Dr.Jit source builds for the same Python
ABI. F12 requires CUDA. Select **Mitsuba** and **cuda_ad_rgb**, the default
variant after enabling the add-on or importing render settings. Enable **Use Cycles
Path Settings** for bounce budgets, clamps and glossy filtering, and **Use
Cycles Surface Model** for paired RGB closures. Both default to off. Custom
integrators take precedence. Set border, crop, transparency, motion and view
layer overrides in Blender. F12 places the render region. Direct and XML
outputs use `pad_crop` only for a full canvas.

With both Cycles path settings and paired surfaces enabled, constant
worlds illuminate through scattering rays. As in Cycles 5.3, a manual
map size alone leaves a uniform world out of direct light sampling.
Exported portals enable sampling again. The world’s None setting uses
only visible portals, falling back to uniform directions if none face
the shading point. Environment textures keep their existing sampling.

F12, source and XML exports use Blender’s corner triangles by default.
Triangle-only meshes avoid the split. For a timing or geometry comparison,
set `converter.export_ctx.blender_triangulation = False` before export or
disable **Triangulate non-triangular faces in Blender**. That faster fan can
fill openings in concave faces. Both surface models support either split.

For spectral research, source callers can pass
`reconstruct_rgb_spectra=True` to `SceneConverter`. This requires the paired
renderer’s `blender_rgb_reflectance` and `blender_rgb_radiance` fields.
Run the exporter with a JIT RGB variant and load the output XML with a
spectral variant. This covers Principled, Glossy, Glass, thin-wall glass
and Refraction color graphs, area emitters, paired lamps and unpolarized
OpenPBR surfaces. Set the option before `scene_to_dict` for MaterialX.
The adapter identifies Color3 graphs while their socket types are known.
Emission below Cycles coats and sheen or OpenPBR fuzz is reconstructed
before angular attenuation. Material IORs remain scalar. Standalone Metallic and the Cycles RGB thin-film model
require separate spectral formulations.
The XML and in-memory paths evaluate Blender color graphs in RGB, then
reconstruct reflectance or D65-modulated emission. Native spectral data
retain their original representation. Reconstruction assumes linear sRGB
primaries and cannot recover a measured emission or reflectance spectrum.
The default leaves RGB export unchanged.

For standalone isotropic Glossy and Metallic with no normal or bump
wrapper, the paired exporter forwards Cycles' material setting for bump
correction to renderers that support it. This keeps reflections above
the geometric horizon on smooth meshes. Mixed materials share one setting
in Blender. Importing conflicting explicit flags emits a warning and
disables correction.

To supply calibrated spectra, set `scene_units_per_meter` and pass
`measured_sources={original_object: table}` before conversion. Each table
contains `wavelengths_nm`, `values` and an explicit `quantity`. The spectral
output uses the measured values directly. The Blender RGB preview retains
its original power and color. Unmeasured lights can still contribute
uncalibrated illumination.

| Blender source | Quantity | Units per nm |
|---|---|---|
| Point or Spot with zero radius | `radiant_intensity` on axis | W/sr |
| Lambertian Area or uniform World | `radiance` | W/(m² sr) |
| Sun | `irradiance` normal to the central direction | W/m² |

Use exact original local light objects or the World datablock. The unit
conversion accounts for squared distance on Point and Spot and the mean
cosine of a finite Sun. An increasing table should cover the sensor range.
Use a visible nonzero preview and a single placement. Linked instances,
IES, angular area spread and textured backgrounds require separate models.

For measured homogeneous media, select `volpathmis` with spectral MIS enabled.
Pass `reconstruct_rgb_spectra=True`, the geometry scale `scene_units_per_meter`
and `measured_media={material: table}` to `SceneConverter` before conversion.
Use the original Blender material datablock as the key. Supply a table of
`wavelengths_nm`, scattering `sigma_s` and total extinction `sigma_t` in
inverse metres, with optional scalar anisotropy `g`. The grid should cover
the detector. Both coefficients vanish outside its support. A measured table
replaces the constant coefficients of a directly connected Henyey–Greenstein
Volume Coefficients node. Boundaries must be disjoint. World volumes,
emitting media and view-layer material overrides are unsupported in this mode.
Load the resulting dictionary or XML in `cuda_ad_spectral`.

Paired Principled evaluates linked IOR and Specular IOR Level independently.
The native model uses one IOR for transmission and reflection. Strict export
reports `principled_specular_transmission` if those controls conflict.

The paired surface model converts **Bump Only** from a scalar Displacement
node. Height, Scale, Midlevel and direction may use mapped fields. Bump
changes shading only. Object space needs a known placement. Vector
Displacement, nested bump directions and missing instance transforms raise
losses. **Displacement and Bump** needs captured Cycles triangles with
undisplaced positions and normals. Its displacement normal must be unmapped.

```python
from pathlib import Path
import bpy
import mitsuba as mi
from mitsuba_blender.io.exporter import SceneConverter

mi.set_variant("cuda_ad_rgb")
directory = Path("/tmp/export-example")
directory.mkdir(parents=True, exist_ok=True)
converter = SceneConverter(render=True, fail_on_scene_loss=True, use_cycles_surface=True)
converter.set_path(str(directory / "scene.xml"))
converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
with converter.bound_scene() as scene:
    result = mi.render(scene, spp=16, seed=1)
```

Use one directory per retained export. Keep meshes, textures and lookup
tables alongside XML. Scene binding keeps ambient occlusion valid. For a
controlled diagnostic, allow exact comma-separated keys from `ExportLoss`
in `MITSUBA_BLENDER_ALLOW_LOSS` and inspect `converter.export_ctx.accepted_losses`.
Clear that variable before a strict run. Unsupported effects include mesh
deformation, transparent glass compositing and spectral dispersion.

**MaterialX File** replaces the selected material's exported surface.
Use native MaterialX 1.39.4–1.39.6 with its standard definitions. In multi-material
files choose a material by name or specify a MaterialX geometry path and
look. Named looks apply inherited assignments first and the last matching
assignment wins. Look groups use their active or default member. Leave the
look blank only for a unique binding. OpenPBR supports maps for IOR and
specular weight. Enable Standard Surface translation separately. For
active layers select **Use OpenPBR Coat and Fuzz** for fuzz, anisotropy
and darkening on opaque bases, or **Use Cycles Coat and Fuzz**
for Cycles attenuation. Bulk OpenPBR emission faces outward and needs
a positive radiance per nit. Thin sheets and Cycles Principled emit on both faces.
The renderer's `PAIRED_SURFACES.md` lists graph limits.

For solid MaterialX interiors set **Scene Units per Meter** to 1 for
meter coordinates or 100 for centimeters. Zero disables the option.
Use closed static meshes without displacement or a Blender Volume link.
Untagged distances use centimeters. Enable the view layer's Volumes switch
and allow enough volume and transmission bounces for the light to exit.
The spectral route supports pure absorption using the reconstructed
transmittance at the specified physical depth. Bulk scattering and
subsurface radii remain RGB-only MaterialX options.
**Use OpenPBR Subsurface** selects the van de Hulst albedo approximation
for uncoated dielectrics with full subsurface weight and a uniform medium.
Principled **Thin Wall** and uncoated OpenPBR sheets split subsurface
scattering between diffuse reflection and transmission without a volume.

The paired CUDA RGB surface path also accepts **Random Walk Skin** on one
static, directly placed, closed mesh owner in a vacuum. The Skin slot needs a
direct Principled surface with full subsurface weight, zero specular IOR level,
zero anisotropy, and constant radius, scale, and Skin IOR. Linked base color
and bump fields are supported, and ordinary opaque slots remain separate.
Mixed specular and Skin closures, layered materials, volumetric scenes,
instanced or deforming owners, and spectral or polarized Skin exports produce
strict diagnostics.

On a 224 × 288 authored mixed-material panel at 1,024 samples, median warm
Mitsuba wall time was about 1.95 s and Cycles OptiX including EXR output about
0.55 s. This gate verifies transport fidelity and light-bounce controls.

## Volumes and procedural fields

Volume Scatter and Volume Coefficients accept constant Henyey-Greenstein,
Rayleigh, Draine, Fournier-Forand and fitted water-droplet phases. Use
a paired volume path integrator. The Mie setting evaluates the
[NVIDIA water-droplet fit](https://research.nvidia.com/labs/rtr/approximate-mie/)
with diameter in micrometers. It does not model wavelength-dependent Mie
scattering. Fournier-Forand keeps the energy of the forward cone within
0.48 microradians and refuses a zero-backscatter delta. The phase inputs
must be constant. The density-grid route still requires Principled Volume.

Brick, Magic and Wave expose both Factor and Color on the paired RGB
renderer. Their stored texture transforms apply after the input vector.
The default is the object's generated coordinate. Object Info resolves
per evaluated placement. Camera Data uses the optical pose. Vector
Transform handles static point, direction and normal frames and refuses
per-light frames.

## Shader coverage

[Filter the shader table](shader_coverage.tsv) for the [Blender 5.3
API](https://docs.blender.org/api/5.3/bpy.types.ShaderNode.html). Columns
03 and 04 describe paired RGB builds `9822307` and `bd237b6`. The current
column includes the 06 and 07 integrations (`4b92e0d` and `f1f949d`) plus
later shader changes. Some routes need companion volume and projection changes.
`mapped` means a converter covers the stated controls, `partial` marks
restrictions, `context` requires a specific graph, `loss` marks a reported
substitution or refusal, and `absent` means no mapping. Probe names refer
to `tests/unit/test_<name>.py`. A leading `!` marks a negative probe.
A dash means no identified probe. The table describes source coverage.
Separate runtime checks are necessary for numerical agreement.

```bash
blender --background --factory-startup --python scripts/audit_shader_coverage.py -- --capture /tmp/shaders.json
python3 scripts/audit_shader_coverage.py --rna /tmp/shaders.json --blender-source "$BLENDER_SOURCE" --out /tmp/coverage.json
```

The script verifies row coverage, reads Blender source registrations and
lists socket identifiers, controls and decorated converters. Use repeated
`--rev` arguments with `--repo` to compare checkouts with shared history.

Inspect one file's active Cycles shader connections without rendering.

```bash
blender --background --factory-startup --disable-autoexec scene.blend --python-exit-code 1 --python scripts/audit_scene_materials.py -- --out /tmp/scene.json
```

The inventory includes material slots, light settings, modifiers and camera
bounds. It follows linked branches even at zero weight. Bounds use the
lower-left origin and omit render-time displacement, instancing and occlusion.
