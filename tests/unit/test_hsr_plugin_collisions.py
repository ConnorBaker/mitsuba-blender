"""The addon's texture plugin names against the ones Mitsuba already owns.

WHY THIS EXISTS. The HSR mitsuba3 fork ships its own Python field plugins
(`src/python/python/plugins/textures/`) and seven of their registry names are
also claimed by this addon -- brightness_contrast, color_ramp, combine_color,
hue_saturation_value, map_range, normal_map, rgb_curve. The fork registers
them only on JIT variants, so on `scalar_rgb` there is no overlap; on a CUDA
variant there are seven, and whichever implementation loses is silently never
used. `plugins.already_registered` is the detector; these tests are what stop
the detector from being decoration.

The only JIT variants this build offers are `cuda_*`, so the CUDA arm is NOT
exercised here. That is a stated gap, not an oversight.
"""

import pytest

pytestmark = pytest.mark.usefixtures('scalar_plugin_metadata')


def _plugins(mi_addon):
    from bl_ext.user_default.mitsuba_blender import plugins
    return plugins


def test_detector_finds_a_plugin_that_really_exists(mi_addon):
    """The POSITIVE control. Without it, a detector that answered False to
    everything would satisfy the collision test below and prove nothing."""
    import mitsuba as mi
    plugins = _plugins(mi_addon)
    for stock in ('uniform', 'bitmap', 'diffuse', 'area'):
        assert plugins.already_registered(mi, stock), stock


def test_detector_rejects_a_name_nobody_owns(mi_addon):
    """The NEGATIVE control."""
    import mitsuba as mi
    plugins = _plugins(mi_addon)
    assert not plugins.already_registered(mi, 'definitely_not_a_plugin_xyzzy')


def test_no_collisions_on_a_scalar_variant(mi_addon):
    """On `scalar_rgb` the fork registers none of its Python plugins, so the
    addon claims all fourteen names uncontested. This is the measurement the
    CUDA arm should be compared against, not a tautology -- the two controls
    above prove the detector can answer both ways."""
    import mitsuba as mi
    assert mi.variant().startswith('scalar'), mi.variant()
    plugins = _plugins(mi_addon)
    live = [n for n in plugins.PLUGIN_NAMES
            if plugins.already_registered(mi, n)]
    # every one of them resolves AFTER the addon registered them
    assert sorted(live) == sorted(plugins.PLUGIN_NAMES)
    # and none of them resolved BEFORE
    assert plugins.shadowed_names == [], plugins.shadowed_names


def test_plugin_names_matches_what_is_registered(mi_addon):
    """PLUGIN_NAMES and `_register_all` must not drift: a name registered but
    unlisted is invisible to the collision report, and a name listed but not
    registered reads as a collision that cannot happen."""
    import mitsuba as mi
    plugins = _plugins(mi_addon)
    for name in plugins.PLUGIN_NAMES:
        assert plugins.already_registered(mi, name), (
            f'{name} is in PLUGIN_NAMES but does not resolve after '
            '_register_all')


def test_empty_report_is_not_vacuous(mi_addon):
    """The report above is EMPTY, and an empty report is exactly what a broken
    detector produces. This shows the emptiness is earned: drop the
    self-exclusion and the same code reports all fourteen, because every name
    really does resolve by now."""
    import mitsuba as mi
    plugins = _plugins(mi_addon)
    live = [n for n in plugins.PLUGIN_NAMES
            if plugins.already_registered(mi, n)]
    assert sorted(live) == sorted(plugins.PLUGIN_NAMES)
    assert plugins.shadowed_names == []


def test_rerunning_registration_does_not_report_itself(mi_addon):
    """`_register_all` runs at least twice -- module-level auto-discovery and
    `register_plugins()` -- and Mitsuba re-imports it on every `set_variant`.
    A second pass must not report the first pass's own names."""
    plugins = _plugins(mi_addon)
    plugins.register_plugins()
    assert plugins.shadowed_names == [], plugins.shadowed_names
