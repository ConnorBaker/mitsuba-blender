import glob
import mitsuba as mi
import re
import os

PLUGINS_DIR = os.path.dirname(os.path.abspath(__file__))


def module_files():
    '''
    Files of the modules in the subfolders of this package, each defining a
    ``register(mi, dr)`` function. The exporter copies a subset of this
    package next to a scene (see io/exporter/plugin_bundle.py).
    '''
    return [path for path in sorted(glob.glob(os.path.join(PLUGINS_DIR, '*', '*.py')))
            if not os.path.basename(path).startswith('_')]


_REGISTER = re.compile(r'''\bmi\.register_\w+\(\s*['"]([^'"]+)['"]''')


def _read(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


def plugin_files():
    '''Map the name of every plugin that the addon registers to its file.'''
    return {name: path for path in module_files()
            for name in _REGISTER.findall(_read(path))}


# A bundled scene carries only the modules it uses. Scan the same set
# as the exporter so the collision report also works in a partial bundle.
PLUGIN_NAMES = tuple(sorted(plugin_files()))
shadowed_names = []
_registered_here = globals().get('_registered_here', set())


def already_registered(mi, name):
    pm = getattr(mi, 'PluginManager', None)
    return pm is not None and pm.instance().plugin_type(name) != mi.ObjectType.Unknown


def _register_all():
    import importlib
    import mitsuba as mi
    import drjit as dr

    variant = mi.variant()
    shadowed_names[:] = [n for n in PLUGIN_NAMES
                         if (variant, n) not in _registered_here and already_registered(mi, n)]
    for path in module_files():
        name = os.path.relpath(path, PLUGINS_DIR)[:-3].replace(os.sep, '.')
        importlib.import_module('.' + name, __name__).register(mi, dr)
    _registered_here.update((variant, n) for n in PLUGIN_NAMES)


def _on_variant_change(old_variant, new_variant):
    """Re-register this package's plugins for the variant that just became
    active. Installed by `_install_variant_callback`; Mitsuba calls it from
    inside `set_variant`.

    WHAT THIS FIXES. Mitsuba's plugin registry is keyed on `(name, variant)`,
    so `mi.register_field(...)` binds into the variant current at the moment
    of the call and into no other. Mitsuba's own answer to that is the
    `[project.entry-points.mitsuba]` group -- `detail.load_plugins()` imports
    such a module when a variant first becomes active and RELOADS it after
    every subsequent change -- and this package declares that entry point in
    `pyproject.toml`.

    That answer does not reach us, because a Blender extension is a DIRECTORY
    on `sys.path`, not an installed distribution: no `.dist-info` is ever
    written, `importlib.metadata.entry_points(group='mitsuba')` returns an
    empty list, and `load_plugins` therefore has nothing to reload. Measured
    in the devshell this addon is developed against, and again inside
    Blender. So the only thing that kept registration in step with the variant
    was ONE hand-placed `register_plugins()` call in `engine/final.py`, and
    every other route to a variant change -- an importer, a script, an
    add-on, a second render engine -- silently got an EMPTY registry.

    Measured on the pre-fix bytes with the entry point absent: after
    `set_variant` moved off the variant the addon was enabled under, 0 of the
    14 names resolved; on `cuda_ad_rgb` 7 resolved, all of them the FORK's
    implementation rather than this package's, and this package's own 7
    exclusive names -- combine_xyz, constant_vector, mix, separate_color,
    separate_xyz, tex_noise, vect_math -- resolved not at all.

    WHY A VARIANT CALLBACK and not the alternatives:

      * registering into EVERY variant at import would have to `set_variant`
        each of them, which initialises the CUDA backend and takes a GPU
        context at add-on-enable time -- on a box that renders on the CPU, or
        has no card free, that is a hard failure for no benefit;
      * registering lazily at scene-build time is what `engine/final.py`
        already does, and is precisely the defect: it covers the one call site
        somebody remembered;
      * hooking wherever the render variant is chosen has the same flaw one
        level up -- there is more than one such place, and the next one added
        will not know it has to call us.

    A callback is the only option that is indifferent to WHO changes the
    variant.

    AND IT IS THE LOUD DOOR, which is the second reason to prefer it.
    `detail.load_plugins()` wraps both the import and the reload in
    `except Exception: warnings.warn(...)`, so a registration failure on the
    autoload path is downgraded to a `UserWarning` and the caller is told
    nothing -- a guard the library turns into a comment. The callback loop in
    `set_variant` is NOT wrapped, so an exception raised here propagates out
    of `mi.set_variant(...)` to whoever called it. Both halves measured, in
    one process, against each other. That is why
    `_install_variant_callback()` runs BEFORE the module-level
    `_register_all()` below: a failure in that first registration is
    swallowed by `load_plugins`, but the callback is already installed by
    then and Mitsuba runs it moments later in the same `set_variant`, where
    the same failure is not swallowed.
    """
    _register_all()


def _install_variant_callback():
    """Idempotently install `_on_variant_change`, across reloads.

    `detail.add_variant_callback` de-duplicates by object IDENTITY, and
    `importlib.reload` rebinds `_on_variant_change` to a NEW function object
    every time -- so on the autoload path the callbacks would otherwise
    accumulate, one more per variant change, each holding a dead module's
    globals. Matching on the qualified name instead removes the stale entry
    and leaves exactly one, bound to the module that is live now.

    `_variant_callbacks` is private, and only the enumeration uses it; adding
    and removing go through the public calls. A Mitsuba without it degrades
    to plain `add_variant_callback`, which is correct whenever this module is
    never reloaded.
    """
    detail = getattr(mi, 'detail', None)
    if detail is None or not hasattr(detail, 'add_variant_callback'):
        return False
    for cb in list(getattr(detail, '_variant_callbacks', ())):
        if (getattr(cb, '__module__', None) == __name__
                and getattr(cb, '__qualname__', None)
                == _on_variant_change.__qualname__):
            detail.remove_variant_callback(cb)
    detail.add_variant_callback(_on_variant_change)
    return True


def register_plugins():
    '''Called by the Blender addon after set_variant.'''
    _install_variant_callback()
    _register_all()


def unregister_plugins():
    """Stop following the variant. Called from the addon's `unregister()`.

    Disabling the add-on purges `mitsuba_blender*` from `sys.modules` but
    cannot purge the callback Mitsuba is holding, and that callback closes
    over the disabled module's globals -- so without this, a later
    `set_variant` re-registers the bytes the user just switched off. The C++
    registry keeps whatever was already registered either way; there is no
    unregister, and this does not pretend to be one.
    """
    detail = getattr(mi, 'detail', None)
    if detail is None or not hasattr(detail, 'remove_variant_callback'):
        return
    for cb in list(getattr(detail, '_variant_callbacks', ())):
        if (getattr(cb, '__module__', None) == __name__
                and getattr(cb, '__qualname__', None)
                == _on_variant_change.__qualname__):
            detail.remove_variant_callback(cb)


# Entry-point auto-discovery: Mitsuba imports this module after set_variant
# and reloads it on every variant change -- but only when this package is an
# INSTALLED DISTRIBUTION. It is not one when it is a Blender extension, which
# is why the callback is installed first and why it, not this call, is what
# keeps registration matched to the active variant. See `_on_variant_change`.
_install_variant_callback()
if mi.variant() is not None:
    _register_all()
