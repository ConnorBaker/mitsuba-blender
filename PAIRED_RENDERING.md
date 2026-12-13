# Blender 5.3.1 paired rendering

This branch adds a Cycles-oriented export path for a matching Mitsuba source
build. Use Blender 5.3.1, Dr.Jit and Mitsuba built for the same Python ABI.
The comparison configuration uses Nix builds with CUDA, OptiX and
`cuda_ad_rgb`. A stock renderer can lack the sensor, path, film, Field or
BSDF options described here. In particular, an XML file naming Python plugins
requires a matching Mitsuba Python environment when loaded.

## Render from Blender

1. Select **Mitsuba** as the render engine and **cuda_ad_rgb** as the variant.
2. Enable **Use Cycles Path Settings** to apply the scene's bounce budgets,
   clamps and glossy filtering to the built-in path tracer. A custom
   integrator dictionary takes precedence.
3. Enable **Use Cycles Surface Model** for the paired Principled and standalone
   closures. This is an independent choice from path settings. Both switches
   default to off so that changing versions leaves the generic exporter
   available.
4. Set the camera, render region, transparency and motion blur on the scene.
   Set material overrides and motion visibility on the view layer. Press F12.
   Each rendered layer has its own temporary resource directory.

| Control | Behavior and limits |
| --- | --- |
| Border and crop | Uses Blender's integer rectangle, full-film projection and pixel aspect. F12 gives Blender the region to place. Direct and XML renders use `pad_crop` only when Blender would restore a full frame. |
| Shift and depth of field | Perspective, thin-lens and orthographic cameras support sensor offsets, blade count, aperture rotation and ratio on paired sensors. Panorama and multiview need separate mappings. |
| View layer | The material override applies even to geometry with no material slots. Visibility and the world follow the evaluated layer. |
| Bounces | The Cycles export path retains the global-depth conversion. When a lobe limit can bind, `cycles_lobe_limits` enables the paired path semantics and sends diffuse, glossy and transmission limits including zero. Transparent crossings have their own budget. |
| Transparent film | Requires a path integrator and RGBA film. Transparent glass compositing and exact alpha from colored null transmission remain unsupported. |
| Motion | Samples rigid transforms, camera lens endpoints and a 256-entry shutter profile. Shutter times are relative seconds. The camera can use discrete rolling rows. The exporter restores the original frame and subframe on exit. Deforming meshes, changing instance membership, moving mesh emitters and some animated camera properties require explicit handling. |

## Export from a source checkout

For a source-only integration, install the add-on's import package and
register the renderer plugins for the active variant. The constructor below
also works without registering Blender UI settings. Replace the import
prefix if the extension is installed under a Blender namespace.

```python
from pathlib import Path

import bpy
import mitsuba as mi
from mitsuba_blender.io.exporter import SceneConverter

mi.set_variant("cuda_ad_rgb")
directory = Path("/tmp/export-example")
directory.mkdir(parents=True, exist_ok=True)
converter = SceneConverter(render=True, fail_on_scene_loss=True,
                           use_cycles_surface=True)
converter.set_path(str(directory / "scene.xml"))
converter.scene_to_dict(bpy.context.evaluated_depsgraph_get())
with converter.bound_scene() as scene:
    result = mi.render(scene, spp=16, seed=1)
```

A Cycles scene supplies its own path settings. For a Mitsuba scene use the
path switch above. `bound_scene()` keeps ambient-occlusion queries attached to
the relevant scene for the render and releases those references on exit.
Use a distinct directory per retained export. `scene_dict()` adds a resource
root for direct loading. `dict_to_xml()` writes files with relative mesh,
texture and lookup references. Preserve those resources alongside the XML.
The render callback supplies its own frame setter and handles the border.
Source callers should leave `render_engine` unset.

## Conversion losses

`fail_on_scene_loss=True` raises `ExportLoss` for known losses. The exception
contains a stable key and a description. The exporting mode decides whether
a permitted material substitution is diagnostic pink or neutral. The scene
guard independently controls permission to make a substitution.

For a controlled comparison, copy the exact reported key into
`MITSUBA_BLENDER_ALLOW_LOSS` for that process. Multiple keys are separated by
commas. A wildcard grants no permissions. Material-specific keys contain
percent-escaped names. Inspect `converter.export_ctx.accepted_losses` and
`converter.export_ctx.warnings` for the current conversion, then clear the
variable before measuring strict behavior. Passing the guard alone cannot
establish pixel-level parity.

## Surface materials

The paired model maps Blender's Principled controls directly. It keeps
colored Specular Tint distinct from Specular IOR Level and supports
rough diffuse, independent coat normals, F82 metal edges, microfiber sheen,
geometry opacity and thick glass. Uncoated sheets without mapped normals
can use the Blender 5.3 **Thin Wall** switch. A smooth sheet transmits
camera rays without bending and uses transparent crossings for indirect and
shadow rays. Subsurface transport, dispersion, interference, custom tangents,
legacy Ashikhmin sheen and layered thin walls remain outside this model.

Standalone Glass and Glossy use signed anisotropy and rotation. Metallic
supports F82 Tint or physical conductor coefficients, including values
above one. Glass uses ordinary Fresnel splitting and tints both directions.
Refraction is a transmission-only closure. A Transparent shader uses a null
event. Standalone closures use the renderer's normal-map wrapper. Strong
grazing perturbations can diverge from Cycles' correction.

### MaterialX substitution

Choose a material and set **MaterialX File**. A nonempty filename replaces
only that material's Mitsuba surface. The Blender graph remains intact.
Select **Material Name** in documents with multiple materials. The optional
native MaterialX 1.39.4 library and standard definitions are needed when
converting the document. Referenced images are copied under content-derived
names into the export directory.

* The supported OpenPBR 1.1 subset covers RGB reflection, surface transmission,
  opacity, roughness, anisotropy, tangent normal maps and selected image and
  math nodes. Images use primary UVs and affine placement.
* **Translate Standard Surface** runs the official approximate translator.
  **Use Cycles Coat and Fuzz** explicitly chooses Cycles attenuation for
  those layers.
* Emission requires **Radiance per Nit** above zero. The scene supplies this
  radiometric convention. Layered emission requires additional attenuation.
* Active displacement, volume, thin-film, subsurface and unsupported
  direction or thickness inputs cannot be silently folded into a surface.

## Verification and provenance

Blender checks live under [tests/unit](tests/unit). The focused suites are
`test_hsr_render_features.py`, `test_hsr_motion.py`,
`test_hsr_scene_losses.py`, `test_hsr_surfaces.py`,
`test_hsr_material_losses.py`, `test_hsr_material_fields.py`,
`test_hsr_shader_graphs.py`, `test_hsr_reflective.py` and
`test_hsr_paired_import.py`. Run the checkout's [bootstrap](tests/_bootstrap.py)
under a fresh Blender factory profile with the paired renderer on the Python
path, preselect CUDA and provide the native MaterialX package. The suites
exercise direct scene loading, file export and F12 where applicable.

The [Blender 5.3 Python API](https://docs.blender.org/api/5.3/),
[release notes](https://developer.blender.org/docs/release_notes/5.3/python_api/)
and [5.3.1 source](https://download.blender.org/source/blender-5.3.1.tar.xz)
define the host behavior. The modern exporter already incorporates lens
shift work from [the upstream project](https://github.com/mitsuba-renderer/mitsuba-blender/commit/9333bc90d8a99888a8d8aa911b1f779f0d572d49).
[PR 157](https://github.com/mitsuba-renderer/mitsuba-blender/pull/157)
provided the independent export-mode fix. Its procedural background baking
and the baking in [PR 87](https://github.com/mitsuba-renderer/mitsuba-blender/pull/87)
depend on additional Blender render operators and are unsuitable for this
F12 callback. The paired renderer builds on the existing ports of
[Principled](https://github.com/mitsuba-renderer/mitsuba3/pull/1822) and
[shader node plugins](https://github.com/mitsuba-renderer/mitsuba3/pull/1732).
