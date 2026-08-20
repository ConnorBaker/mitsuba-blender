'''
Transparent traversal of Blender node GROUPs and reroutes during export.

WHY THIS EXISTS. Every converter in `materials.py` walks the shader graph the same way --
`socket.links[0].from_node` -- and that walk stops dead at a group boundary: it reports the
`GROUP` node itself, which is not a shader type, so `cycles_material_to_dict` raises and the
whole material is replaced by `get_dummy_material`. Node groups are not exotic; Blender 4.1's
own splash scene uses one in 6 of its 76 materials, and those groups contain ordinary nodes
(MATH, MIX, CURVE_RGB, BSDF_PRINCIPLED, NORMAL_MAP, BUMP...) that the exporter already knows
how to convert. The gap is the boundary, not the contents.

WHY A PROXY RATHER THAN FLATTENING THE TREE. Blender's own `node.group_ungroup` operator
needs a node-editor context, which does not exist under `--background`; and mutating the
user's material to export it is not acceptable. So the graph is left alone and the WALK is
made group-aware instead: `NodeProxy` forwards every attribute to the real node, and only
`inputs`/`outputs`/`links` are intercepted, so no converter needs to change.

WHY THE GROUP STACK IS NOT OPTIONAL. A group's `node_tree` can be instanced by several GROUP
nodes at once, so `GROUP_INPUT` alone does not say which outer node to climb back to --
`node.id_data` gives the tree, and the tree does not know its instances. The stack records
the descent, so the ascent is unambiguous.

THREE BOUNDARY CASES, EACH RESOLVED EXACTLY:
  - REROUTE      -- pass through to its own input.
  - GROUP        -- descend: the group's active GROUP_OUTPUT node, at the socket of the same
                    NAME as the one being read, pushing this GROUP node on the stack.
  - GROUP_INPUT  -- ascend: pop the stack and continue from the outer GROUP node's input of
                    the same name. If that outer socket is NOT linked, the value is the group
                    node's own default: the proxy then reports `is_linked == False` and
                    serves that default as `default_value`, which is what an unlinked socket
                    means everywhere else in the exporter.
Sockets are matched by NAME rather than index because a GROUP_INPUT node carries a trailing
virtual socket and a GROUP_OUTPUT node carries a trailing virtual input, so the indices do not
line up with the outer node's.
'''


def _active_group_output(tree):
    outs = [n for n in tree.nodes if n.type == 'GROUP_OUTPUT']
    if not outs:
        raise NotImplementedError(
            "Node group '%s' has no Group Output node." % tree.name)
    for n in outs:
        if getattr(n, 'is_active_output', False):
            return n
    return outs[0]


def _socket_by_name(collection, name):
    for s in collection:
        if s.name == name:
            return s
    return None


def _resolve_up(socket, stack, seen=None):
    '''Follow an INPUT socket upstream, crossing group boundaries.

    Returns (node, from_socket, stack) for a real producer, or ('DEFAULT', socket, stack)
    when the chain ends at an unlinked group input -- whose value is that socket's default --
    or None when nothing drives it at all.
    '''
    if seen is None:
        seen = set()
    if not socket.is_linked:
        return None
    link = socket.links[0]
    node, from_socket = link.from_node, link.from_socket
    while True:
        key = (id(node), from_socket.name, len(stack))
        if key in seen:
            raise NotImplementedError(
                "Cycle through node group boundaries at node '%s'." % node.name)
        seen.add(key)

        if node.type == 'REROUTE':
            inp = node.inputs[0]
            if not inp.is_linked:
                return None
            link = inp.links[0]
            node, from_socket = link.from_node, link.from_socket
            continue

        if node.type == 'GROUP':
            if node.node_tree is None:
                raise NotImplementedError(
                    "Node group '%s' has no node tree." % node.name)
            out_node = _active_group_output(node.node_tree)
            inner = _socket_by_name(out_node.inputs, from_socket.name)
            if inner is None:
                raise NotImplementedError(
                    "Node group '%s' has no output named '%s'."
                    % (node.node_tree.name, from_socket.name))
            if not inner.is_linked:
                return ('DEFAULT', inner, stack)
            stack = stack + (node,)
            link = inner.links[0]
            node, from_socket = link.from_node, link.from_socket
            continue

        if node.type == 'GROUP_INPUT':
            if not stack:
                raise NotImplementedError(
                    "Group Input node '%s' outside of any node group." % node.name)
            outer = _socket_by_name(stack[-1].inputs, from_socket.name)
            stack = stack[:-1]
            if outer is None:
                raise NotImplementedError(
                    "Node group instance has no input named '%s'." % from_socket.name)
            if not outer.is_linked:
                return ('DEFAULT', outer, stack)
            link = outer.links[0]
            node, from_socket = link.from_node, link.from_socket
            continue

        return (node, from_socket, stack)


def _resolve_down(socket, stack):
    '''Follow an OUTPUT socket downstream, crossing group boundaries.

    Only one caller needs this -- the Add Shader converter checks that it sits directly
    behind the Material Output -- but inside a group that consumer is the GROUP_OUTPUT node,
    so without this the check misfires on every grouped Add Shader.
    '''
    if not socket.is_linked:
        return None
    link = socket.links[0]
    node, to_socket = link.to_node, link.to_socket
    while True:
        if node.type == 'REROUTE':
            out = node.outputs[0]
            if not out.is_linked:
                return None
            link = out.links[0]
            node, to_socket = link.to_node, link.to_socket
            continue
        if node.type == 'GROUP_OUTPUT':
            if not stack:
                return None
            outer = _socket_by_name(stack[-1].outputs, to_socket.name)
            stack = stack[:-1]
            if outer is None or not outer.is_linked:
                return None
            link = outer.links[0]
            node, to_socket = link.to_node, link.to_socket
            continue
        return (node, to_socket, stack)


class _Link:
    __slots__ = ('from_node', 'from_socket', 'to_node', 'to_socket')

    def __init__(self, from_node=None, from_socket=None, to_node=None, to_socket=None):
        self.from_node = from_node
        self.from_socket = from_socket
        self.to_node = to_node
        self.to_socket = to_socket


class SocketProxy:
    __slots__ = ('_s', '_stack', '_is_output')

    def __init__(self, socket, stack, is_output):
        object.__setattr__(self, '_s', socket)
        object.__setattr__(self, '_stack', stack)
        object.__setattr__(self, '_is_output', is_output)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_s'), name)

    def _resolved(self):
        s = object.__getattribute__(self, '_s')
        st = object.__getattribute__(self, '_stack')
        if object.__getattribute__(self, '_is_output'):
            return _resolve_down(s, st)
        return _resolve_up(s, st)

    @property
    def is_linked(self):
        r = self._resolved()
        return bool(r) and r[0] != 'DEFAULT'

    @property
    def default_value(self):
        r = self._resolved()
        if r and r[0] == 'DEFAULT':
            # The chain ended at a group socket nobody drives from outside, so the group
            # node's own value IS the value. Returning the INNER default here instead would
            # silently ignore whatever the user typed on the group node.
            return r[1].default_value
        return object.__getattribute__(self, '_s').default_value

    @property
    def links(self):
        r = self._resolved()
        if not r or r[0] == 'DEFAULT':
            return ()
        node, sock, st = r
        if object.__getattribute__(self, '_is_output'):
            return (_Link(to_node=NodeProxy(node, st),
                          to_socket=SocketProxy(sock, st, False)),)
        return (_Link(from_node=NodeProxy(node, st),
                      from_socket=SocketProxy(sock, st, True)),)


class _SocketCollection:
    __slots__ = ('_c', '_stack', '_is_output')

    def __init__(self, collection, stack, is_output):
        self._c = collection
        self._stack = stack
        self._is_output = is_output

    def __getitem__(self, key):
        return SocketProxy(self._c[key], self._stack, self._is_output)

    def __len__(self):
        return len(self._c)

    def __iter__(self):
        for s in self._c:
            yield SocketProxy(s, self._stack, self._is_output)

    def __contains__(self, key):
        if isinstance(key, str):
            return _socket_by_name(self._c, key) is not None
        return key in self._c

    def get(self, key, default=None):
        s = _socket_by_name(self._c, key) if isinstance(key, str) else None
        return SocketProxy(s, self._stack, self._is_output) if s is not None else default

    def keys(self):
        return [s.name for s in self._c]


class NodeProxy:
    __slots__ = ('_n', '_stack')

    def __init__(self, node, stack=()):
        object.__setattr__(self, '_n', node)
        object.__setattr__(self, '_stack', stack)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_n'), name)

    @property
    def inputs(self):
        n = object.__getattribute__(self, '_n')
        return _SocketCollection(n.inputs, object.__getattribute__(self, '_stack'), False)

    @property
    def outputs(self):
        n = object.__getattribute__(self, '_n')
        return _SocketCollection(n.outputs, object.__getattribute__(self, '_stack'), True)

    def __repr__(self):
        n = object.__getattribute__(self, '_n')
        return "<NodeProxy %s type=%s depth=%d>" % (
            n.name, n.type, len(object.__getattribute__(self, '_stack')))
