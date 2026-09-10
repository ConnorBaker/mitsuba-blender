import glob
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
            if os.path.basename(path) != '__init__.py']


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


def register_plugins():
    '''Called by the Blender addon after set_variant.'''
    _register_all()


# Entry-point auto-discovery: Mitsuba imports this module after
# set_variant and reloads it on every variant change.
import mitsuba as mi
if mi.variant() is not None:
    _register_all()
