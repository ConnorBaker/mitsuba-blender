'''
Copies the Python plugins that an exported scene uses next to the scene.

The export directory receives a partial copy of the ``mitsuba_blender.plugins``
package in ``plugins/`` with a one-shot registrar, the plugin modules
of the scene, and the modules these import. The scene imports the package via
``<import filename="plugins/__init__.py"/>``, which registers the plugins of
all copied modules. Exported scenes thereby keep working when the addon's
plugins change.
'''

import ast
import os
import shutil

from ... import plugins

# Subfolder of the export directory receiving the plugins
FOLDER = 'plugins'

def _read(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


def plugin_files():
    return plugins.plugin_files()


def _add_with_imports(path, files):
    '''Add ``path`` and the modules it imports relatively to ``files``.'''
    if path in files:
        return
    files.add(path)
    for node in ast.walk(ast.parse(_read(path))):
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            module = os.path.join(os.path.dirname(path), *node.module.split('.'))
            _add_with_imports(module + '.py', files)


def bundle_plugins(state, directory):
    '''
    Copy the plugin modules that the parsed scene ``state`` uses to
    ``directory/plugins`` and make the scene import them. An existing
    ``plugins`` folder is replaced.
    '''
    folder = os.path.join(directory, FOLDER)
    shutil.rmtree(folder, ignore_errors=True)

    registry = plugin_files()
    files = set()
    for node in state.nodes:
        path = registry.get(node.props.plugin_name())
        if path is not None:
            _add_with_imports(path, files)
    if not files:
        return

    for path in files:
        target = os.path.join(folder, os.path.relpath(path, plugins.PLUGINS_DIR))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(path, target)
    # Scene imports are transient packages. Mitsuba removes their modules
    # after loading, so they must never install a variant callback. Generate
    # a one-shot registrar for the selected plugins and their dependencies.
    with open(os.path.join(folder, '__init__.py'), 'w', encoding='utf-8') as f:
        f.write('import importlib\nimport drjit as dr\nimport mitsuba as mi\n')
        for path in sorted(files.intersection(plugins.module_files())):
            name = os.path.relpath(path, plugins.PLUGINS_DIR)[:-3].replace(os.sep, '.')
            f.write(f"importlib.import_module('.{name}', __name__).register(mi, dr)\n")
    state.imports += [f'{FOLDER}/__init__.py']
