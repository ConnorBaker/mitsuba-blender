"""Compare a Blender shader inventory to exporter source without importing it.

For capture, run with Blender's --python switch followed by -- --capture FILE.
For analysis, run python3 scripts/audit_shader_coverage.py --help.
"""
import argparse
import ast
from collections import Counter
import csv
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
MATERIALS = 'mitsuba_blender/convert/export/materials'
PREFIX = 'ShaderNode'
MODE_TABLES = {
    '_MATH_EXPRESSIONS': ('ShaderNodeMath', 'operation'),
    '_MIX_EXPRESSIONS': ('ShaderNodeMix', 'blend_type'),
    '_VECT_MATH_EXPRESSIONS': ('ShaderNodeVectorMath', 'operation'),
}


def capture(path):
    """Construct the registered classes on an isolated shader tree."""
    import bpy

    data = {'version': bpy.app.version_string, 'types': {}, 'nodes': {}, 'errors': {}}
    tree = bpy.data.node_groups.new('Shader inventory', 'ShaderNodeTree')

    def sockets(items):
        return [[s.identifier, s.bl_idname, s.name] for s in items]

    try:
        for name in sorted(n for n in dir(bpy.types) if n.startswith(PREFIX)):
            cls = getattr(bpy.types, name)
            data['types'][name] = {
                p.identifier: [p.type, [e.identifier for e in p.enum_items]
                               if p.type == 'ENUM' else []]
                for p in cls.bl_rna.properties
                if p.identifier not in {'rna_type', 'bl_icon'}
            }
            try:
                n = tree.nodes.new(name)
            except RuntimeError as exc:
                data['errors'][name] = str(exc)
                continue
            data['nodes'][name] = {'in': sockets(n.inputs), 'out': sockets(n.outputs)}
            tree.nodes.remove(n)
    finally:
        bpy.data.node_groups.remove(tree)
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + '\n')


def source_types(source):
    """Read node.type from registration, including the Glossy RNA alias."""
    result = {}
    for path in sorted((source / 'source/blender/nodes/shader/nodes').glob('*.cc')):
        text = path.read_text()
        for m in re.finditer(r'"(ShaderNode\w+)"_ustr[\s\S]{0,1400}?'
                             r'ntype.enum_name_legacy\s*=\s*"(\w+)"', text):
            result[m[1]] = (m[2], path.name)
        for m in re.finditer(r'node_type_base_custom\(ntype, "(ShaderNode\w+)",'
                             r' "[^"]+", "(\w+)"', text):
            result[m[1]] = (m[2], path.name)
        for m in re.finditer(r'common_node_type_base\(&ntype, "(ShaderNode\w+)"_ustr\)', text):
            result.setdefault(m[1], (None, path.name))
    return result


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True)


def registrations(repo, revision):
    """Find decorator dispatch and expression tables. Special paths need review."""
    paths = git(repo, 'ls-tree', '-r', '--name-only', revision, MATERIALS).splitlines()
    routes, tables = {}, {}
    for path in paths:
        if not path.endswith('.py'):
            continue
        tree = ast.parse(git(repo, 'show', f'{revision}:{path}'))
        for item in tree.body:
            if isinstance(item, ast.Assign):
                key = getattr(item.targets[0], 'id', None)
                if key in MODE_TABLES:
                    tables[MODE_TABLES[key]] = {ast.literal_eval(k) for k in item.value.keys}
                continue
            for dec in getattr(item, 'decorator_list', []):
                if not isinstance(dec, ast.Call):
                    continue
                if getattr(dec.func, 'id', '') not in {'texture_converter', 'node_converter'}:
                    continue
                for arg in dec.args:
                    key = ast.literal_eval(arg)
                    if key in routes:
                        raise ValueError(f'Duplicate {key!r} converter in {revision}')
                    routes[key] = f'{path}:{item.lineno}'
    if not routes:
        raise ValueError(f'No converter registrations at {revision}')
    return routes, tables


def table_rows(path):
    result = {}
    with path.open(newline='') as source:
        for row in csv.DictReader(source, delimiter='\t'):
            name = row['class']
            if name in result:
                raise ValueError(f'Duplicate table row for {name}')
            if not row['controls'] or not row['limits']:
                raise ValueError(f'Missing controls or limits for {name}')
            result[name] = (row['03'], row['04'], row['current'])
    return result


def compare(args):
    data = json.loads(args.rna.read_text())
    nodes = {k: v for k, v in data['nodes'].items() if k.startswith(PREFIX)}
    types = data['types']
    cpp = source_types(args.blender_source)
    rows = table_rows(args.table)
    if set(nodes) != set(rows):
        raise ValueError(f'Inventory and table disagree on {sorted(set(nodes) ^ set(rows))}')
    if not nodes or not nodes.keys() <= cpp.keys():
        raise ValueError(f'Missing Blender registration for {sorted(nodes.keys() - cpp.keys())}')
    facts = {}
    for name in sorted(nodes):
        enum, source = cpp[name]
        facts[name] = {
            'type': enum, 'source': source, 'sockets': nodes[name],
            'properties': {p: v for p, v in types[name].items() if p not in types[PREFIX]},
            'revisions': {},
        }
    print('Blender', data['version'], len(nodes), 'shader classes')
    for index, column in enumerate(('03', '04', 'current')):
        print(column, dict(Counter(v[index] for v in rows.values())))
    for rev in args.rev or ['HEAD']:
        routes, expressions = registrations(args.repo, rev)
        unmatched = routes.keys() - facts.keys() - {record['type'] for record in facts.values()}
        if unmatched:
            raise ValueError(f'Unmatched converter names at {rev} {sorted(unmatched)}')
        print(rev, len(routes), 'decorated node types')
        for name, record in facts.items():
            converter = routes.get(name) or routes.get(record['type'])
            record['revisions'][rev] = {'converter': converter}
        for (name, prop), values in sorted(expressions.items()):
            modes = set(types[name][prop][1])
            missing = sorted(modes - values)
            facts[name]['revisions'][rev]['expression_omissions'] = missing
            print(name, f'{len(modes & values)}/{len(modes)} expressions', ', '.join(missing))
    if args.out:
        args.out.write_text(json.dumps(facts, indent=2, sort_keys=True) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, help='Write runtime shader RNA inside Blender')
    parser.add_argument('--rna', type=Path, help='Blender inventory JSON')
    parser.add_argument('--blender-source', type=Path, help='Matching Blender source root')
    parser.add_argument('--repo', type=Path, default=ROOT, help='Add-on Git checkout')
    parser.add_argument('--rev', action='append', help='Revision to inspect, repeatable')
    parser.add_argument('--table', type=Path, default=ROOT / 'shader_coverage.tsv')
    parser.add_argument('--out', type=Path, help='Detailed JSON with sockets, controls and routes')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else None)
    if args.capture:
        capture(args.capture)
    elif args.blender_source and args.rna:
        compare(args)
    else:
        parser.error('Provide --capture or both --rna and --blender-source.')


if __name__ == '__main__':
    main()
