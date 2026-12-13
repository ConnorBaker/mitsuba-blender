"""Does plugin registration follow the variant that actually renders?

WHY THIS EXISTS. Mitsuba's plugin registry is keyed on `(name, variant)`:
`mi.register_field(...)` binds into the variant current at the moment of the
call and into NO other. The library's own answer is the
`[project.entry-points.mitsuba]` group -- `mitsuba.detail.load_plugins()`
imports such a module when a variant first becomes active and RELOADS it after
every subsequent change -- and `pyproject.toml` declares that entry point for
`mitsuba_blender.plugins`.

That answer does not reach a Blender EXTENSION, which is a directory on
`sys.path` and not an installed distribution: no `.dist-info` exists, so
`importlib.metadata.entry_points(group='mitsuba')` is empty and `load_plugins`
has nothing to reload. Before the fix, the only thing keeping registration
matched to the render variant was one hand-placed `register_plugins()` call in
`engine/final.py`; every other route to a variant change got an EMPTY registry
for all fourteen names.

Measured on the pre-fix bytes: 0 of 14 resolved after a variant change, and on
`cuda_ad_rgb` the seven names our mitsuba3 fork also owns resolved to the
FORK's implementation while this package's seven EXCLUSIVE names --
combine_xyz, constant_vector, mix, separate_color, separate_xyz, tex_noise,
vect_math -- resolved not at all.

These tests run on two SCALAR variants on purpose. The variant question is the
same between any two, the fork registers nothing under either (it guards on
`not variant().startswith('scalar')`), so a name that resolves here resolves
because THIS package put it there and for no other reason -- and the suite does
not need a GPU.
"""

import pytest

pytestmark = pytest.mark.usefixtures('scalar_plugin_metadata')

SECOND_VARIANT = 'scalar_spectral_polarized'


def _plugins(mi_addon):
    from bl_ext.user_default.mitsuba_blender import plugins
    return plugins


@pytest.fixture
def variant_restored(mi_addon):
    """Return to `scalar_rgb` with everything registered, whatever the test did.

    The session is shared, so a test that moves the variant has to put it back
    -- and `set_variant` flips the active variant BEFORE it runs the callbacks,
    so it can raise having already moved. Restoring unconditionally rather than
    on the success path is not tidiness; it is the case these tests provoke.
    """
    import mitsuba as mi
    if SECOND_VARIANT not in mi.variants():
        pytest.skip(f'{SECOND_VARIANT} is not built into this Mitsuba')
    start = mi.variant()
    try:
        yield
    finally:
        try:
            mi.set_variant(start)
        except Exception:
            pass
        _plugins(mi_addon).register_plugins()


def test_registration_follows_a_variant_change(mi_addon, variant_restored):
    """THE DEFECT. Change the variant and touch nothing else: every name this
    package claims must still resolve.

    No `register_plugins()` call anywhere in this test -- that is the point.
    `engine/final.py` makes one, and this is the measurement of what happens to
    every caller that does not.
    """
    import mitsuba as mi
    plugins = _plugins(mi_addon)

    # CONTROL: they resolve HERE, so a failure below is about the variant
    # change and not about the addon having failed to register at all.
    before = [n for n in plugins.PLUGIN_NAMES if plugins.already_registered(mi, n)]
    assert sorted(before) == sorted(plugins.PLUGIN_NAMES), before

    mi.set_variant(SECOND_VARIANT)

    after = [n for n in plugins.PLUGIN_NAMES if plugins.already_registered(mi, n)]
    missing = sorted(set(plugins.PLUGIN_NAMES) - set(after))
    assert missing == [], (
        f'{len(missing)} of {len(plugins.PLUGIN_NAMES)} plugin names stopped '
        f'resolving when the variant became {mi.variant()!r}: {missing}. '
        'Registration is keyed on (name, variant) and nothing re-registered.')


def test_a_registration_failure_reaches_the_set_variant_caller(
        mi_addon, variant_restored):
    """THE LOUDNESS HALF. A registration that fails during a variant change must
    not be swallowed.

    `detail.load_plugins()` wraps the entry-point import AND the per-variant
    reload in `except Exception: warnings.warn(...)`, so on that path a failure
    is downgraded to a `UserWarning` and the caller is told nothing. The
    callback loop in `set_variant` is not wrapped. The control below is what
    makes this a claim about the DOOR rather than about the exception.
    """
    import importlib
    import mitsuba as mi
    plugins = _plugins(mi_addon)

    tex = importlib.import_module(
        f'{mi_addon}.plugins.textures.tex_noise')
    good = tex.register

    def broken(mi_, dr_):
        raise RuntimeError('injected: tex_noise.register is broken')

    tex.register = broken
    try:
        with pytest.raises(RuntimeError) as excinfo:
            mi.set_variant(SECOND_VARIANT)
        assert 'injected' in str(excinfo.value)
    finally:
        tex.register = good


def test_the_autoload_door_would_have_swallowed_it(mi_addon):
    """THE CONTROL for the test above, and the reason the fix is a callback.

    The SAME exception routed through `detail.load_plugins()` does not reach the
    caller -- it becomes a `UserWarning`. Without this, the test above would
    read as "exceptions propagate", which proves nothing: they propagate
    everywhere except the one path the addon was actually using.

    This is a fact about the installed Mitsuba, not about the addon, so it
    holds on the pre-fix bytes too. It is here because it is the premise the
    fix rests on, and a premise nobody re-runs is a premise that rots.
    """
    import importlib
    import sys
    import types
    import warnings
    import mitsuba as mi

    saved = mi.detail._plugin_modules
    mod = types.ModuleType('mi_blender_autoload_control')
    mod.__file__ = __file__
    mod.__spec__ = importlib.util.spec_from_loader(mod.__name__, loader=None)
    sys.modules[mod.__name__] = mod

    class Exploding(dict):
        pass

    def exploding_reload(_m):
        raise RuntimeError('injected: reload of a plugin module failed')

    real_reload = importlib.reload
    importlib.reload = exploding_reload
    mi.detail._plugin_modules = [mod]
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            mi.detail.load_plugins()          # must NOT raise
        assert any(issubclass(w.category, UserWarning) for w in caught), (
            'load_plugins neither raised nor warned -- the premise this fix '
            'rests on no longer holds; re-derive it')
        assert any('injected' in str(w.message) for w in caught)
    finally:
        importlib.reload = real_reload
        mi.detail._plugin_modules = saved
        sys.modules.pop(mod.__name__, None)


def test_exactly_one_variant_callback_is_installed(mi_addon):
    """`add_variant_callback` de-duplicates by object IDENTITY, and
    `importlib.reload` rebinds the function to a NEW object every time -- so on
    the autoload path the callbacks would accumulate, one more per variant
    change, each holding a dead module's globals. `_install_variant_callback`
    matches on the qualified name instead; calling it repeatedly must leave one.
    """
    import mitsuba as mi
    plugins = _plugins(mi_addon)

    def ours():
        return [c for c in mi.detail._variant_callbacks
                if getattr(c, '__module__', None) == plugins.__name__
                and getattr(c, '__qualname__', None) == '_on_variant_change']

    assert len(ours()) == 1, ours()
    for _ in range(3):
        plugins._install_variant_callback()
    assert len(ours()) == 1, ours()


def test_unregister_takes_the_callback_back(mi_addon):
    """Disabling the addon purges `mitsuba_blender*` from `sys.modules` but
    cannot purge a callback Mitsuba is holding, and that callback closes over
    the disabled module's globals -- so a later `set_variant` would re-register
    the bytes the user just switched off. Restored afterwards, because the
    session fixture keeps the addon enabled for everyone else.
    """
    import mitsuba as mi
    plugins = _plugins(mi_addon)

    def ours():
        return [c for c in mi.detail._variant_callbacks
                if getattr(c, '__module__', None) == plugins.__name__
                and getattr(c, '__qualname__', None) == '_on_variant_change']

    assert len(ours()) == 1
    try:
        plugins.unregister_plugins()
        assert ours() == []
    finally:
        plugins._install_variant_callback()
    assert len(ours()) == 1


def test_noise_wraps_at_32_bits(mi_addon):
    """Scalar integers must give the same result as the UInt32 JIT program."""
    import mitsuba as mi
    import drjit as dr

    assert mi.variant() == 'scalar_rgb'
    noise = mi.load_dict({'type': 'tex_noise'})
    si = dr.zeros(mi.SurfaceInteraction3f)
    si.p = mi.Point3f(.12, .36, .51)
    assert noise.eval_1(si) == pytest.approx(0.58324938, abs=2e-6)
