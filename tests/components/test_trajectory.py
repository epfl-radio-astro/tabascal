"""Tests for tabascal.components.trajectory — FixedOrbitFine, PhaseCalculationRFIFine,
NoDragOrbitFine, OrbitFine and OrbitDeviationFine.

TLEs are sourced from IAU CPS SatChecker (no credentials). The SGP4 orbit tests
run fully offline against the bundled TLE cache under tabascal/data/tles/.
"""

import pytest
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import numpyro

from tabascal.components.trajectory import (
    FixedOrbitFine,
    NoDragOrbitFine,
    OrbitDeviationFine,
    OrbitFine,
    PhaseCalculationRFIFine,
    ric_basis,
)
from tabascal.interferometry import get_rfi_phase, get_rfi_phase_numpy

from .conftest import active_precision, make_constants, assert_transform_roundtrip


# ---------------------------------------------------------------------------
# Common TLE strings (ISS, epoch 2008-09-20)
# These are public TLEs that require no Space-Track account to use.
# ---------------------------------------------------------------------------

_ISS_TLE1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
_ISS_TLE2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"

# A second LEO TLE for multi-satellite tests (Envisat, epoch ~2008)
def _tle_record(norad_id, line1, line2):
    """A TLE orbit record, as the resolver hands one to the components."""
    return {
        "RECORD_KIND": "tle",
        "NORAD_CAT_ID": int(norad_id),
        "TLE_LINE1": line1,
        "TLE_LINE2": line2,
    }


_ENVISAT_TLE1 = "1 27386U 02009A   08264.20891862  .00000135  00000-0  87244-4 0  3620"
_ENVISAT_TLE2 = "2 27386  98.1745 271.4088 0001247  86.4921 273.6404 14.37834818337895"

# Epoch JD for the ISS TLE above: year 2008 + day 264.51782528
_EPOCH_JD = 2454467.5 + 264.51782528   # ≈ 2454732.018


# ---------------------------------------------------------------------------
# Mock config helpers
# ---------------------------------------------------------------------------

# Approximate MeerKAT antenna positions in ITRF (metres).
# Extended with synthetic offsets so tests with n_ant > 6 still work.
_MEERKAT_ITRF_BASE = jnp.array([
    [5109360.133, 2006852.586, -3238948.127],
    [5109396.146, 2006858.412, -3238845.401],
    [5109433.965, 2006880.659, -3238746.399],
    [5109453.087, 2006888.908, -3238686.003],
    [5109476.343, 2006904.234, -3238609.113],
    [5109502.877, 2006921.456, -3238524.891],
])


def _build_ants_itrf(n_ant: int) -> jnp.ndarray:
    """Return n_ant ITRF positions, extending the base array with synthetic offsets."""
    if n_ant <= len(_MEERKAT_ITRF_BASE):
        return _MEERKAT_ITRF_BASE[:n_ant]
    extra = jnp.stack([
        _MEERKAT_ITRF_BASE[-1] + jnp.array([i * 60.0, i * 20.0, 0.0])
        for i in range(1, n_ant - len(_MEERKAT_ITRF_BASE) + 1)
    ])
    return jnp.concatenate([_MEERKAT_ITRF_BASE, extra], axis=0)


_PHASE_CENTRE = {"ra": 21.44417, "dec": -30.71278}


def make_trajectory_config(
    n_ant=4,
    n_rfi=1,
    n_freq=2,
    n_time=4,
    n_int_time=2,
    n_int_freq=1,
    orbit_records=None,
    epoch_jd=None,
    precision=None,
):
    """Build a minimal mock TabConfig for trajectory components."""
    precision = precision or active_precision()
    n_freq_fine = n_freq * n_int_freq
    n_time_fine = n_time * n_int_time
    ep = _EPOCH_JD if epoch_jd is None else epoch_jd

    times_jd_fine = jnp.linspace(ep, ep + n_time_fine * 8.0 / 86400, n_time_fine)
    freqs_fine = jnp.linspace(1.4e9, 1.41e9, n_freq_fine)
    freqs = jnp.linspace(1.4e9, 1.41e9, n_freq)
    times = jnp.linspace(0.0, n_time * 8.0, n_time)
    times_fine = jnp.linspace(0.0, n_time * 8.0, n_time_fine)

    if orbit_records is None:
        orbit_records = [_tle_record(25544, _ISS_TLE1, _ISS_TLE2)] * n_rfi

    return SimpleNamespace(
        n_ant=n_ant,
        n_rfi=n_rfi,
        n_freq=n_freq,
        n_time=n_time,
        n_freq_fine=n_freq_fine,
        n_time_fine=n_time_fine,
        n_int_time=n_int_time,
        n_int_freq=n_int_freq,
        orbit_records=orbit_records,
        elements=jnp.zeros((n_rfi, 6)),  # placeholder — not used by FixedOrbitFine forward
        epoch_jd=jnp.full((n_rfi,), ep),
        times_jd=jnp.linspace(ep, ep + n_time * 8.0 / 86400, n_time),
        times_jd_fine=times_jd_fine,
        ants_itrf=_build_ants_itrf(n_ant),
        phase_centre=_PHASE_CENTRE,
        freqs=freqs,
        freqs_fine=freqs_fine,
        times=times,
        times_fine=times_fine,
        int_time=8.0,
        precision=precision,
        # Deliberately empty: the integration sample counts are bound TabConfig
        # attributes, not raw config keys.
        args={"rfi": {}},
    )


# ---------------------------------------------------------------------------
# PhaseCalculationRFIFine
# ---------------------------------------------------------------------------

@pytest.mark.requires_double
class TestPhaseCalculationRFIFine:

    def test_setup_validates_dimensions(self):
        """If the config is self-consistent, _validate_dimensions must not raise."""
        cfg = make_trajectory_config(n_ant=4, n_rfi=2, n_freq=3, n_time=6, n_int_time=2)
        comp = PhaseCalculationRFIFine()
        comp.setup(cfg)
        assert comp.ants_uvw.shape == (cfg.n_ant, cfg.n_time_fine, 3)
        assert comp.ants_xyz.shape == (cfg.n_ant, cfg.n_time_fine, 3)

    def test_set_params_is_identity(self):
        """build_set_params returns a no-op pass-through."""
        cfg = make_trajectory_config()
        comp = PhaseCalculationRFIFine()
        comp.setup(cfg)
        sentinel = {"foo": jnp.array(1.0)}
        out = comp.build_set_params()(sentinel)
        assert out is sentinel

    def test_forward_output_shape(self):
        """Forward pass produces rfi_phase with shape (n_rfi, n_ant, n_freq_fine, n_time_fine)."""
        n_ant, n_rfi, n_freq, n_time, n_int_time = 4, 2, 3, 5, 2
        cfg = make_trajectory_config(
            n_ant=n_ant, n_rfi=n_rfi, n_freq=n_freq,
            n_time=n_time, n_int_time=n_int_time,
        )
        comp = PhaseCalculationRFIFine()
        comp.setup(cfg)

        n_time_fine = n_time * n_int_time
        n_freq_fine = n_freq
        rfi_xyz = jnp.zeros((n_rfi, n_time_fine, 3)) + jnp.array([7e6, 0.0, 0.0])
        state = {"rfi_xyz": rfi_xyz}

        out = comp.build_forward()({}, state, make_constants(comp))

        assert "rfi_phase" in out
        assert out["rfi_phase"].shape == (n_rfi, n_ant, n_freq_fine, n_time_fine)

    def test_forward_phase_varies_across_antennas(self):
        """Different antennas should see different phase delays."""
        n_ant, n_rfi = 4, 1
        cfg = make_trajectory_config(n_ant=n_ant, n_rfi=n_rfi)
        comp = PhaseCalculationRFIFine()
        comp.setup(cfg)

        rfi_xyz = jnp.broadcast_to(
            jnp.array([[6.8e6, 0.0, 0.0]]),
            (n_rfi, cfg.n_time_fine, 3),
        )
        out = comp.build_forward()({}, {"rfi_xyz": rfi_xyz}, make_constants(comp))
        phase = out["rfi_phase"]  # (n_rfi, n_ant, n_freq_fine, n_time_fine)
        assert not jnp.allclose(phase[0, 0], phase[0, 1])

    def test_forward_preserves_rfi_xyz_in_state(self):
        """Forward pass copies rfi_xyz through to the output state unchanged."""
        cfg = make_trajectory_config()
        comp = PhaseCalculationRFIFine()
        comp.setup(cfg)

        rfi_xyz = jnp.zeros((cfg.n_rfi, cfg.n_time_fine, 3)) + 6.8e6
        state = {"rfi_xyz": rfi_xyz}
        out = comp.build_forward()({}, state, make_constants(comp))

        assert "rfi_xyz" in out
        assert jnp.array_equal(out["rfi_xyz"], rfi_xyz)

    @pytest.mark.parametrize("n_ant,n_rfi,n_freq,n_time,n_int_time", [
        (2, 1, 1, 2, 1),
        (4, 2, 4, 8, 2),
        (8, 3, 2, 6, 3),
    ])
    def test_parametric_sizes(self, n_ant, n_rfi, n_freq, n_time, n_int_time):
        """Output shape and finiteness verified across a range of dimension combinations."""
        cfg = make_trajectory_config(
            n_ant=n_ant, n_rfi=n_rfi, n_freq=n_freq,
            n_time=n_time, n_int_time=n_int_time,
        )
        comp = PhaseCalculationRFIFine()
        comp.setup(cfg)

        n_time_fine = n_time * n_int_time
        rfi_xyz = jnp.zeros((n_rfi, n_time_fine, 3)) + jnp.array([6.8e6, 0.0, 0.0])
        out = comp.build_forward()({}, {"rfi_xyz": rfi_xyz}, make_constants(comp))

        assert out["rfi_phase"].shape == (n_rfi, n_ant, n_freq, n_time_fine)
        assert jnp.all(jnp.isfinite(out["rfi_phase"]))

    def test_compute_ant_pos_xyz_earth_radius(self):
        """ants_xyz (GCRF) should be at Earth's surface radius (~6.37e6 m)."""
        cfg = make_trajectory_config(n_ant=4)
        comp = PhaseCalculationRFIFine()
        comp.setup(cfg)
        radii = jnp.linalg.norm(comp.ants_xyz, axis=-1)
        assert jnp.all(radii > 6.35e6), "Antenna radius below Earth surface"
        assert jnp.all(radii < 6.40e6), "Antenna radius too large for ground-based telescope"

    def test_compute_ant_pos_distinct_across_antennas(self):
        """Different antennas must have distinct GCRF positions."""
        cfg = make_trajectory_config(n_ant=4)
        comp = PhaseCalculationRFIFine()
        comp.setup(cfg)
        assert not jnp.allclose(comp.ants_xyz[0, 0], comp.ants_xyz[1, 0])


# ---------------------------------------------------------------------------
# FixedOrbitFine
# ---------------------------------------------------------------------------

class TestFixedOrbitFine:

    def test_rfi_xyz_shape(self):
        """Pre-computed satellite positions stored at setup have shape (n_rfi, n_time_fine, 3)."""
        n_rfi, n_time, n_int_time = 1, 4, 2
        cfg = make_trajectory_config(n_rfi=n_rfi, n_time=n_time, n_int_time=n_int_time)
        comp = FixedOrbitFine()
        comp.setup(cfg)
        n_time_fine = n_time * n_int_time
        assert comp.rfi_xyz.shape == (n_rfi, n_time_fine, 3)

    def test_rfi_phase_shape(self):
        """Pre-computed phase stored at setup has shape (n_rfi, n_ant, n_freq, n_time_fine)."""
        n_rfi, n_ant, n_freq, n_time, n_int_time = 1, 4, 2, 4, 2
        cfg = make_trajectory_config(
            n_rfi=n_rfi, n_ant=n_ant, n_freq=n_freq,
            n_time=n_time, n_int_time=n_int_time,
        )
        comp = FixedOrbitFine()
        comp.setup(cfg)
        n_time_fine = n_time * n_int_time
        assert comp.rfi_phase.shape == (n_rfi, n_ant, n_freq, n_time_fine)

    def test_rfi_xyz_altitude_reasonable(self):
        """ISS is at ~400 km altitude — distance from Earth's centre ≈ 6.8e6 m."""
        cfg = make_trajectory_config(n_rfi=1)
        comp = FixedOrbitFine()
        comp.setup(cfg)
        radii = jnp.linalg.norm(comp.rfi_xyz[0], axis=-1)
        assert jnp.all(radii > 6.0e6)
        assert jnp.all(radii < 8.0e6)

    def test_rfi_phase_finite(self):
        """All pre-computed phase values are finite."""
        cfg = make_trajectory_config(n_rfi=1)
        comp = FixedOrbitFine()
        comp.setup(cfg)
        assert jnp.all(jnp.isfinite(comp.rfi_phase))

    def test_forward_adds_rfi_xyz_and_phase_to_state(self):
        """Forward pass inserts rfi_xyz and rfi_phase into the state dict."""
        cfg = make_trajectory_config(n_rfi=1)
        comp = FixedOrbitFine()
        comp.setup(cfg)
        out = comp.build_forward()({}, {}, make_constants(comp))
        assert "rfi_xyz" in out
        assert "rfi_phase" in out

    def test_forward_output_matches_precomputed(self):
        """Forward pass must return the same pre-computed arrays stored at setup time."""
        cfg = make_trajectory_config(n_rfi=1)
        comp = FixedOrbitFine()
        comp.setup(cfg)
        out = comp.build_forward()({}, {}, make_constants(comp))
        assert jnp.array_equal(out["rfi_xyz"], comp.rfi_xyz)
        assert jnp.array_equal(out["rfi_phase"], comp.rfi_phase)

    def test_two_satellites_shape(self):
        """Two distinct TLEs produce position and phase arrays of the correct shape."""
        n_rfi = 2
        records = [
            _tle_record(25544, _ISS_TLE1, _ISS_TLE2),
            _tle_record(27386, _ENVISAT_TLE1, _ENVISAT_TLE2),
        ]
        n_ant, n_freq, n_time, n_int_time = 4, 2, 4, 2
        cfg = make_trajectory_config(
            n_rfi=n_rfi, n_ant=n_ant, n_freq=n_freq,
            n_time=n_time, n_int_time=n_int_time,
            orbit_records=records,
        )
        comp = FixedOrbitFine()
        comp.setup(cfg)
        n_time_fine = n_time * n_int_time
        assert comp.rfi_xyz.shape == (n_rfi, n_time_fine, 3)
        assert comp.rfi_phase.shape == (n_rfi, n_ant, n_freq, n_time_fine)

    def test_two_satellites_have_different_positions(self):
        """Two distinct TLEs must propagate to distinct positions."""
        records = [
            _tle_record(25544, _ISS_TLE1, _ISS_TLE2),
            _tle_record(27386, _ENVISAT_TLE1, _ENVISAT_TLE2),
        ]
        cfg = make_trajectory_config(n_rfi=2, orbit_records=records)
        comp = FixedOrbitFine()
        comp.setup(cfg)
        assert not jnp.allclose(comp.rfi_xyz[0], comp.rfi_xyz[1])

    def test_build_set_params_is_identity(self):
        """FixedOrbitFine.build_set_params returns a pass-through with no side effects."""
        cfg = make_trajectory_config(n_rfi=1)
        comp = FixedOrbitFine()
        comp.setup(cfg)
        sentinel = {"foo": jnp.array(1.0)}
        assert comp.build_set_params()(sentinel) is sentinel

    def test_compute_rfi_phase_consistent_with_get_rfi_phase(self):
        """Phase stored at setup must equal get_rfi_phase called with the same arrays."""
        cfg = make_trajectory_config(n_rfi=1, n_ant=4, n_freq=2, n_time=4, n_int_time=2)
        comp = FixedOrbitFine()
        comp.setup(cfg)
        expected = get_rfi_phase(comp.rfi_xyz, comp.ants_uvw, comp.ants_xyz, comp.freqs_fine)
        assert jnp.allclose(comp.rfi_phase, expected)

    def test_single_precision_uses_numpy_phase(self):
        """Under single precision, rfi_phase is precomputed in numpy and matches get_rfi_phase_numpy."""
        cfg = make_trajectory_config(
            n_rfi=1, n_ant=4, n_freq=2, n_time=4, n_int_time=2, precision="single"
        )
        comp = FixedOrbitFine()
        comp.setup(cfg)
        assert comp.rfi_phase.shape == (cfg.n_rfi, cfg.n_ant, cfg.n_freq_fine, cfg.n_time_fine)
        assert jnp.all(jnp.isfinite(comp.rfi_phase))
        expected = get_rfi_phase_numpy(
            comp.rfi_xyz, comp.ants_uvw, comp.ants_xyz, comp.freqs_fine
        )
        assert jnp.allclose(comp.rfi_phase, expected)


# ---------------------------------------------------------------------------
# Bundled TLE constants (NAVSTAR 18 / 67, epoch 2023-02-21)
# These match tabascal/data/tles/2023-02-21-navstar.json, which the mock config
# below passes as extra_orbit_dir — the highest-precedence source — so both IDs
# resolve locally and no SatChecker call is made.
# ---------------------------------------------------------------------------

# JD of 2023-02-21 13:55:04.589 UTC — must match the date prefix of the bundled file.
_BUNDLED_TLE_EPOCH_JD = 2459997.079914223  # 2023-02-21 13:55:04.589 UTC => GMSA = 0
_BUNDLED_NORAD_IDS = [20452, 38833]


def _make_sgp4_config(n_params, n_ant=4, n_freq=2, n_time=4, n_int_time=2, n_int_freq=1, precision=None):
    """Build a mock TabConfig for SGP4 orbit components using the bundled TLE cache."""
    precision = precision or active_precision()
    from importlib.resources import files as _res_files
    _bundled_tle_dir = str(_res_files("tabascal").joinpath("data/tles"))

    epoch_jd = _BUNDLED_TLE_EPOCH_JD
    n_rfi = len(_BUNDLED_NORAD_IDS)
    n_time_fine = n_time * n_int_time
    n_freq_fine = n_freq * n_int_freq

    times_jd = jnp.linspace(epoch_jd, epoch_jd + n_time * 8.0 / 86400, n_time)
    times_jd_fine = jnp.linspace(epoch_jd, epoch_jd + n_time_fine * 8.0 / 86400, n_time_fine)

    return SimpleNamespace(
        n_ant=n_ant,
        n_rfi=n_rfi,
        n_freq=n_freq,
        n_time=n_time,
        n_freq_fine=n_freq_fine,
        n_time_fine=n_time_fine,
        n_int_time=n_int_time,
        n_int_freq=n_int_freq,
        tles=None,
        elements=jnp.zeros((n_rfi, n_params)),
        epoch_jd=jnp.full((n_rfi,), epoch_jd),
        times_jd=times_jd,
        times_jd_fine=times_jd_fine,
        ants_itrf=_build_ants_itrf(n_ant),
        phase_centre=_PHASE_CENTRE,
        freqs=jnp.linspace(1.4e9, 1.41e9, n_freq),
        freqs_fine=jnp.linspace(1.4e9, 1.41e9, n_freq_fine),
        times=jnp.linspace(0.0, n_time * 8.0, n_time),
        times_fine=jnp.linspace(0.0, n_time_fine * 8.0, n_time_fine),
        int_time=8.0,
        norad_ids=_BUNDLED_NORAD_IDS,
        extra_orbit_dir=_bundled_tle_dir,
        precision=precision,
        # Deliberately empty: the integration sample counts are bound TabConfig
        # attributes, not raw config keys.
        args={"rfi": {}},
    )


# ---------------------------------------------------------------------------
# Element fetchers — clear error when no TLE resolves
# ---------------------------------------------------------------------------

class TestFetchOrbitalElementsEmpty:
    """When no requested NORAD ID resolves to a TLE, the fetchers must raise a
    clear TLEError naming the IDs — not an opaque pandas KeyError."""

    def _patch_empty(self, monkeypatch):
        import pandas as pd
        from tabascal.components import trajectory as traj_mod
        monkeypatch.setattr(traj_mod, "get_tles_by_id", lambda *a, **k: pd.DataFrame())

    def test_fetch_orbital_elements_raises_tle_error(self, monkeypatch):
        from tabascal.components.trajectory import fetch_orbital_elements
        from tabascal.orbit import TLEError
        self._patch_empty(monkeypatch)
        with pytest.raises(TLEError, match=r"No TLEs could be resolved.*99999"):
            fetch_orbital_elements(2460000.0, [99999])

    def test_fetch_standard_orbital_elements_raises_tle_error(self, monkeypatch):
        from tabascal.components.trajectory import fetch_standard_orbital_elements
        from tabascal.orbit import TLEError
        self._patch_empty(monkeypatch)
        with pytest.raises(TLEError, match="No TLEs could be resolved"):
            fetch_standard_orbital_elements(2460000.0, [99999])


class TestFetchOrbitalElementsNoSatellites:
    """Configuring no satellites is not a resolution failure.

    ``norad_ids: []`` is the shipped default and TabConfig calls the fetcher
    unconditionally, so a model with no TLE trajectory component must build an
    empty RFI model. Treating the empty request as "no TLEs could be resolved"
    made every satellite-free configuration unrunnable.
    """

    def test_empty_request_yields_an_empty_rfi_model(self):
        from tabascal.components.trajectory import fetch_orbital_elements
        from tabascal.orbit import TLEResolution

        resolution = TLEResolution(
            requested=[], obs_epoch_jd=float("nan"), remote_max_age_days=3.0
        )
        elements, epoch_jd, norad_ids, orbit_records, n_rfi_real = (
            fetch_orbital_elements(resolution=resolution)
        )
        assert elements.shape == (0, 6)
        assert epoch_jd.shape == (0,)
        assert norad_ids == []
        assert orbit_records == []
        assert n_rfi_real == 0

    def test_empty_request_without_a_preflight_resolution(self, monkeypatch):
        import pandas as pd
        from tabascal.components import trajectory as traj_mod

        monkeypatch.setattr(traj_mod, "get_tles_by_id", lambda *a, **k: pd.DataFrame())
        _, _, norad_ids, _, n_rfi_real = traj_mod.fetch_orbital_elements(
            2460000.0, []
        )
        assert norad_ids == []
        assert n_rfi_real == 0


class TestFetchOrbitalElementsPartial:
    """A partial resolution must stop the run, naming the excluded NORAD IDs.

    A satellite quietly dropped from the RFI model degrades subtraction with no
    signal in the output, so the element fetchers refuse to build a model from a
    subset of what was configured — even though resolution itself already
    enforces complete coverage upstream.
    """

    def _patch_partial(self, monkeypatch, resolved_ids):
        from tabascal.components import trajectory as traj_mod
        from tabascal.orbit import _add_parsed_elements
        from ..tle_helpers import jd, make_catalogue_df

        df = _add_parsed_elements(
            make_catalogue_df([(nid, jd(2023, 2, 21, 13)) for nid in resolved_ids])
        )
        monkeypatch.setattr(traj_mod, "get_tles_by_id", lambda *a, **k: df)

    def test_partial_resolution_raises_and_names_missing_ids(self, monkeypatch):
        from tabascal.components.trajectory import fetch_orbital_elements
        from tabascal.orbit import TLEError

        self._patch_partial(monkeypatch, [25544])
        with pytest.raises(TLEError, match=r"NORAD IDs \[99999\]"):
            fetch_orbital_elements(2460000.0, [25544, 99999])

    def test_full_resolution_proceeds(self, monkeypatch):
        from tabascal.components.trajectory import fetch_orbital_elements

        self._patch_partial(monkeypatch, [25544, 38833])
        _, _, norad_ids, _, n_rfi_real = fetch_orbital_elements(
            2460000.0, [25544, 38833]
        )
        assert sorted(int(n) for n in norad_ids) == [25544, 38833]
        assert n_rfi_real == 2

    def test_preflight_resolution_is_reused_without_refetching(self, monkeypatch):
        # The normal path: TabConfig hands the fetchers the resolution preflight
        # already made, so no provider work happens here at all.
        from tabascal.components import trajectory as traj_mod
        from tabascal.components.trajectory import fetch_orbital_elements
        from tabascal import orbit as tle
        from ..tle_helpers import jd, make_catalogue_df

        def boom(*args, **kwargs):
            raise AssertionError("the preflight resolution must be reused as-is")

        monkeypatch.setattr(traj_mod, "get_tles_by_id", boom)

        epoch = jd(2023, 2, 21, 13)
        records = make_catalogue_df([(25544, epoch), (38833, epoch)])
        resolution = tle.TLEResolution(
            requested=[25544, 38833],
            obs_epoch_jd=epoch,
            remote_max_age_days=3.0,
            resolved={
                int(row["NORAD_CAT_ID"]): tle.ResolvedTLE(
                    norad_id=int(row["NORAD_CAT_ID"]),
                    record=row.to_dict(),
                    source="managed per-satellite cache",
                    provider="test",
                    epoch_jd=epoch,
                    offset_days=0.0,
                )
                for _, row in records.iterrows()
            },
        )

        _, _, norad_ids, _, n_rfi_real = fetch_orbital_elements(resolution=resolution)
        assert [int(n) for n in norad_ids] == [25544, 38833]
        assert n_rfi_real == 2


# ---------------------------------------------------------------------------
# NoDragOrbitFine and OrbitFine — merged parametrized class
# NoDragOrbitFine: n_params=6 (bstar excluded from learnable params)
# OrbitFine:       n_params=7 (bstar included)
# ---------------------------------------------------------------------------

@pytest.mark.requires_double
@pytest.mark.parametrize("orbit_cls,n_params", [
    pytest.param("NoDragOrbitFine", 6, id="NoDragOrbitFine"),
    pytest.param("OrbitFine", 7, id="OrbitFine"),
])
class TestSGP4Orbits:

    def _get_cls(self, orbit_cls):
        from tabascal.components import trajectory as traj_mod
        return getattr(traj_mod, orbit_cls)

    def test_rfi_xyz_shape(self, orbit_cls, n_params):
        """Initial state_outputs['rfi_xyz'] placeholder has shape (n_rfi, n_time_fine, 3)."""
        cls = self._get_cls(orbit_cls)
        cfg = _make_sgp4_config(n_params)
        comp = cls()
        comp.setup(cfg)
        assert comp.state_outputs["rfi_xyz"].shape == (cfg.n_rfi, cfg.n_time_fine, 3)

    def test_init_params_base_shape(self, orbit_cls, n_params):
        """Initial base orbit parameters have shape (n_rfi, n_params)."""
        cls = self._get_cls(orbit_cls)
        cfg = _make_sgp4_config(n_params)
        comp = cls()
        comp.setup(cfg)
        assert comp.init_params_base["rfi_orbit_base"].shape == (cfg.n_rfi, n_params)

    def test_prior_covariance_positive_definite(self, orbit_cls, n_params):
        """L_rfi_orbit must be lower-triangular with positive diagonal."""
        cls = self._get_cls(orbit_cls)
        cfg = _make_sgp4_config(n_params)
        comp = cls()
        comp.setup(cfg)
        for i in range(cfg.n_rfi):
            diag = jnp.diag(comp.L_rfi_orbit[i])
            assert jnp.all(diag > 0), f"Cholesky diagonal not positive for satellite {i}"


# ---------------------------------------------------------------------------
# Component.require_double — the shared double-precision gate
# ---------------------------------------------------------------------------

def test_require_double_gate():
    """``Component.require_double`` raises for a ``requires_double`` component run
    in any non-double precision, and is a no-op otherwise.

    Reads ``config.precision`` / the ``requires_double`` flag (not the live
    ``jax_enable_x64``), so it behaves the same in either test precision. This
    exercises the raise path that the ``requires_double``-marked component tests
    skip.
    """
    from tabascal.components import Component

    class _NeedsDouble(Component):
        requires_double = True

        def setup(self, config):  # pragma: no cover - not called
            ...

        def build_forward(self):  # pragma: no cover - not called
            return lambda params, state, constants: state

    class _AnyPrecision(_NeedsDouble):
        requires_double = False

    comp = _NeedsDouble()
    comp.require_double(SimpleNamespace(precision="double"))  # must not raise
    for bad in ("single", "half", ""):
        with pytest.raises(ValueError, match="requires double precision"):
            comp.require_double(SimpleNamespace(precision=bad))

    # A component that does not require double is never gated.
    _AnyPrecision().require_double(SimpleNamespace(precision="single"))

    def test_forward_output_shapes(self, orbit_cls, n_params):
        """Forward pass produces rfi_xyz (n_rfi, n_time_fine, 3) and elements (n_rfi, n_params)."""
        cls = self._get_cls(orbit_cls)
        cfg = _make_sgp4_config(n_params)
        comp = cls()
        comp.setup(cfg)

        params = {"rfi_orbit_base": comp.init_params_base["rfi_orbit_base"]}
        out = comp.build_forward()(params, {}, make_constants(comp))

        assert out["rfi_xyz"].shape == (cfg.n_rfi, cfg.n_time_fine, 3)
        assert out["elements"].shape == (cfg.n_rfi, n_params)

    def test_forward_rfi_xyz_finite(self, orbit_cls, n_params):
        """SGP4-propagated satellite positions from the forward pass are all finite."""
        cls = self._get_cls(orbit_cls)
        cfg = _make_sgp4_config(n_params)
        comp = cls()
        comp.setup(cfg)

        params = {"rfi_orbit_base": comp.init_params_base["rfi_orbit_base"]}
        out = comp.build_forward()(params, {}, make_constants(comp))

        assert jnp.all(jnp.isfinite(out["rfi_xyz"]))

    def test_build_set_params_samples_correct_shapes(self, orbit_cls, n_params):
        """build_set_params must sample rfi_orbit_base with shape (n_rfi, n_params) inside a NumPyro trace."""
        cls = self._get_cls(orbit_cls)
        cfg = _make_sgp4_config(n_params)
        comp = cls()
        comp.setup(cfg)

        set_params = comp.build_set_params()
        with numpyro.handlers.seed(rng_seed=0):
            params = set_params({})

        assert "rfi_orbit_base" in params
        assert params["rfi_orbit_base"].shape == (cfg.n_rfi, n_params)

    def test_forward_transform_roundtrips(self, orbit_cls, n_params):
        """inv_transform(forward_transform(x)) == x and forward_transform(inv_transform(x)) == x."""
        cls = self._get_cls(orbit_cls)
        cfg = _make_sgp4_config(n_params)
        comp = cls()
        comp.setup(cfg)

        base = jax.random.normal(jax.random.PRNGKey(0), (cfg.n_rfi, n_params))
        assert_transform_roundtrip(comp, base, comp.L_rfi_orbit, comp.mu_rfi_orbit)

    def test_sats_init_produces_valid_positions(self, orbit_cls, n_params):
        """sats_init output propagated via sgp4jax must yield finite LEO positions."""
        import sgp4jax
        cls = self._get_cls(orbit_cls)
        cfg = _make_sgp4_config(n_params)
        comp = cls()
        comp.setup(cfg)
        sats = comp.sats_init(comp.elements)
        positions, _ = sgp4jax.gcrf_positions_multi_leo(sats, comp.times_jd_fine)
        assert positions.shape == (cfg.n_rfi, cfg.n_time_fine, 3)
        assert jnp.all(jnp.isfinite(positions))


class TestOmmPropagation:
    """An OMM record must propagate to the same orbit its TLE form would.

    FixedOrbitFine propagates through Skyfield, which reads TLE *lines*. An OMM has
    none — that is the whole point of the format — so its elements go straight
    into an sgp4 Satrec via sgp4init. Nothing in that path is checked by a
    checksum or a parser, so a wrong unit (degrees for radians, rev/day for
    rad/min) would produce a plausible-looking orbit that is simply the wrong
    one. Comparing against the TLE path for the same satellite is what catches
    it: the fixture derives the OMM elements from the very TLE it is compared
    with, so the two must agree to numerical noise.
    """

    def _epoch(self):
        from tests.tle_helpers import jd

        return jd(2026, 8, 1)

    def _times(self, epoch):
        return [epoch + minutes / 1440.0 for minutes in (0, 7, 23, 61)]

    def test_an_omm_propagates_identically_to_its_tle_form(self):
        from tabascal.components.trajectory import get_satellite_positions
        from tests.tle_helpers import make_omm, make_tle_record

        epoch = self._epoch()
        times = self._times(epoch)
        from_tle = get_satellite_positions([make_tle_record(25544, epoch)], times)
        from_omm = get_satellite_positions([make_omm(25544, epoch)], times)

        # Sub-millimetre over a 6800 km orbit. Any unit error is kilometres.
        assert np.max(np.abs(from_tle - from_omm)) < 1e-3

    def test_a_mixed_set_propagates_each_record_by_its_own_kind(self):
        from tabascal.components.trajectory import get_satellite_positions
        from tests.tle_helpers import make_omm, make_tle_record

        epoch = self._epoch()
        times = self._times(epoch)
        positions = get_satellite_positions(
            [make_tle_record(25544, epoch), make_omm(27386, epoch)], times
        )
        assert positions.shape == (2, len(times), 3)
        assert np.all(np.isfinite(positions))

    def test_an_omm_orbit_has_a_plausible_altitude(self):
        from tabascal.components.trajectory import get_satellite_positions
        from tests.tle_helpers import make_omm

        epoch = self._epoch()
        radius = np.linalg.norm(
            get_satellite_positions([make_omm(25544, epoch)], self._times(epoch)),
            axis=-1,
        )
        assert np.all((6.6e6 < radius) & (radius < 7.0e6))

    def test_fixed_orbit_runs_on_an_omm_record(self):
        from tests.tle_helpers import jd, make_omm

        epoch = jd(2026, 8, 1)
        cfg = make_trajectory_config(
            n_rfi=1, epoch_jd=epoch, orbit_records=[make_omm(25544, epoch)]
        )
        comp = FixedOrbitFine()
        comp.setup(cfg)
        assert comp.rfi_xyz.shape == (1, cfg.n_time_fine, 3)
        assert jnp.all(jnp.isfinite(comp.rfi_xyz))

    def test_fixed_orbit_agrees_across_kinds(self):
        from tests.tle_helpers import jd, make_omm, make_tle_record

        epoch = jd(2026, 8, 1)
        by_kind = {}
        for kind, record in (
            ("tle", make_tle_record(25544, epoch)),
            ("omm", make_omm(25544, epoch)),
        ):
            cfg = make_trajectory_config(
                n_rfi=1, epoch_jd=epoch, orbit_records=[record]
            )
            comp = FixedOrbitFine()
            comp.setup(cfg)
            by_kind[kind] = np.asarray(comp.rfi_xyz)
        assert np.max(np.abs(by_kind["tle"] - by_kind["omm"])) < 1e-3


class TestSatelliteElevations:
    """``get_satellite_elevations`` drives the ``rfi.min_elevation`` mask.

    It consumes resolved orbit records rather than raw TLE line pairs, so an OMM
    record -- which has no lines for a line parser to read -- works here exactly
    as a TLE does. That is the same record abstraction the propagators use, and
    the OMM case is the one a line-pair signature silently broke.
    """

    def _epoch(self):
        from tests.tle_helpers import jd

        return jd(2026, 8, 1)

    def _times(self, epoch, n=6):
        return np.array([epoch + minutes / 1440.0 for minutes in range(0, 6 * n, 6)])

    def test_elevation_is_bounded_and_shaped(self):
        from tabascal.components.trajectory import get_satellite_elevations
        from tests.tle_helpers import make_tle_record

        epoch = self._epoch()
        times = self._times(epoch)
        el = get_satellite_elevations(
            [make_tle_record(25544, epoch)], times, _build_ants_itrf(4)
        )

        assert el.shape == (1, len(times))
        assert np.all(np.isfinite(el))
        # Elevation is an angle above the horizon, so it cannot leave [-90, 90].
        assert np.all(el >= -90.0) and np.all(el <= 90.0)

    def test_an_omm_gives_the_same_elevations_as_its_tle_form(self):
        from tabascal.components.trajectory import get_satellite_elevations
        from tests.tle_helpers import make_omm, make_tle_record

        epoch = self._epoch()
        times = self._times(epoch)
        ants_itrf = _build_ants_itrf(4)

        from_tle = get_satellite_elevations(
            [make_tle_record(25544, epoch)], times, ants_itrf
        )
        from_omm = get_satellite_elevations([make_omm(25544, epoch)], times, ants_itrf)

        # Same orbit by two routes: the residual is propagation noise, not geometry.
        assert np.max(np.abs(from_tle - from_omm)) < 1e-6

    def test_each_record_gets_its_own_row(self):
        from tabascal.components.trajectory import get_satellite_elevations
        from tests.tle_helpers import make_omm, make_tle_record

        epoch = self._epoch()
        times = self._times(epoch)
        ants_itrf = _build_ants_itrf(4)

        both = get_satellite_elevations(
            [make_tle_record(25544, epoch), make_omm(27386, epoch)], times, ants_itrf
        )
        assert both.shape == (2, len(times))

        for i, record in enumerate(
            [make_tle_record(25544, epoch), make_omm(27386, epoch)]
        ):
            alone = get_satellite_elevations([record], times, ants_itrf)
            np.testing.assert_allclose(both[i], alone[0], rtol=1e-10)

    def test_site_is_geodetic_not_geocentric(self):
        """The site must be the WGS84 geodetic position, not the geocentric one.

        The two latitudes differ by up to ~0.19 deg at mid-latitudes, which lands
        directly on the elevation and so on which integrations a cut keeps. This
        pins the geodetic choice by comparing against an explicitly geocentric
        site, which must differ.
        """
        from tabascal.components.trajectory import get_satellite_elevations
        from tests.tle_helpers import make_tle_record
        from skyfield.api import load, wgs84
        from skyfield.positionlib import Geocentric
        from skyfield.toposlib import ITRSPosition
        from skyfield.units import Distance

        epoch = self._epoch()
        times = self._times(epoch)
        ants_itrf = _build_ants_itrf(4)
        centre = np.mean(np.asarray(ants_itrf), axis=0)

        geodetic = get_satellite_elevations(
            [make_tle_record(25544, epoch)], times, ants_itrf
        )

        ts = load.timescale()
        sf_times = ts._utc_jd(np.floor(times), times - np.floor(times))
        icrf = ITRSPosition(Distance(m=centre)).at(sf_times[0])
        geodetic_site = wgs84.geographic_position_of(icrf)

        # Geocentric latitude of the same point, at the same radius.
        x, y, z = centre
        geocentric_lat = np.rad2deg(np.arctan2(z, np.hypot(x, y)))

        assert abs(geodetic_site.latitude.degrees - geocentric_lat) > 0.01, (
            "test site is too close to the equator/pole to distinguish the two "
            "latitude conventions"
        )

        geocentric_site = wgs84.latlon(
            geocentric_lat,
            geodetic_site.longitude.degrees,
            elevation_m=geodetic_site.elevation.m,
        )
        from skyfield.api import EarthSatellite

        sat = EarthSatellite(
            make_tle_record(25544, epoch)["TLE_LINE1"],
            make_tle_record(25544, epoch)["TLE_LINE2"],
            ts=ts,
        )
        geocentric = (sat - geocentric_site).at(sf_times).altaz()[0].degrees

        assert np.max(np.abs(geodetic[0] - geocentric)) > 1e-3, (
            "elevations are identical under both latitude conventions; the "
            "geodetic site is not being used"
        )


# ---------------------------------------------------------------------------
# OrbitDeviationFine
# ---------------------------------------------------------------------------

_DEV = {"std_m": [30.0, 200.0, 70.0], "corr_time_s": [40.0, 90.0, 60.0]}


def _deviation(cfg, **dev):
    comp = OrbitDeviationFine({**_DEV, **dev})
    comp.setup(cfg)
    return comp


@pytest.mark.requires_double
class TestOrbitDeviationFine:

    def test_zero_deviation_is_the_upstream_orbit(self):
        cfg = make_trajectory_config(n_rfi=2)
        orbit, dev = FixedOrbitFine(), _deviation(cfg)
        orbit.setup(cfg)
        state = orbit.build_forward()({}, {}, make_constants(orbit))
        out = dev.build_forward()(dev.init_params_base, state, make_constants(dev))
        assert jnp.array_equal(out["rfi_xyz"], state["rfi_xyz"])
        assert not jnp.any(out["rfi_orbit_dev"])

        # A non-zero one is the RIC offset written in the frame: R^T (xyz - base) gives it back.
        base = jax.random.normal(jax.random.PRNGKey(1), dev.init_params_base["rfi_orbit_dev_base"].shape)
        out = dev.build_forward()({"rfi_orbit_dev_base": base}, state, make_constants(dev))
        basis = ric_basis(state["rfi_xyz"], dev.times_fine)
        moved = jnp.einsum("stji,stj->sti", basis, out["rfi_xyz"] - state["rfi_xyz"])
        assert jnp.allclose(moved, out["rfi_orbit_dev"], atol=1e-6)

    def test_ric_basis_on_an_inclined_circular_orbit(self):
        """Radial along r, in-track along v, cross-track along r x v, and a deviation lands there."""
        t = jnp.linspace(0.0, 600.0, 301)
        w, radius, inc = 2 * jnp.pi / 5400.0, 6.9e6, 0.9
        tilt = jnp.array([[1, 0, 0], [0, jnp.cos(inc), -jnp.sin(inc)], [0, jnp.sin(inc), jnp.cos(inc)]])
        r_hat = jnp.stack([jnp.cos(w * t), jnp.sin(w * t), 0 * t], -1) @ tilt.T
        v_hat = jnp.stack([-jnp.sin(w * t), jnp.cos(w * t), 0 * t], -1) @ tilt.T
        basis = ric_basis((radius * r_hat)[None], t)[0]

        assert jnp.allclose(jnp.swapaxes(basis, 1, 2) @ basis, jnp.eye(3), atol=1e-12)
        assert jnp.allclose(jnp.linalg.det(basis), 1.0)
        # Exact even at the one-sided ends: a difference of in-plane points stays in the
        # plane, and in-track is c x r, so only the plane orients it.
        assert jnp.allclose(basis[..., 0], r_hat, atol=1e-12)
        assert jnp.allclose(basis[..., 1], v_hat, atol=1e-12)
        assert jnp.allclose(basis[..., 2], jnp.broadcast_to(tilt[:, 2], (t.size, 3)), atol=1e-12)

    @pytest.mark.parametrize(
        "n_time, n_int_time, pad", [(30, 3, 2.0), (31, 4, 1.0), (17, 2, 1.5), (1, 5, 2.0)]
    )
    def test_prior_has_the_configured_std_on_each_axis(self, n_time, n_int_time, pad):
        """The forward is linear in the base latents, so its Jacobian gives the prior exactly."""
        from tabascal.fft_gp import domain_ss

        cfg = make_trajectory_config(n_rfi=1, n_time=n_time, n_int_time=n_int_time)
        cfg.times = cfg.int_time * jnp.arange(n_time)
        cfg.times_fine = cfg.int_time * domain_ss([n_time], [1.0], [0.0], [n_int_time], [pad])[0]
        dev = _deviation(cfg, time_pad_factor=pad)
        state = {"rfi_xyz": jnp.zeros((1, cfg.n_time_fine, 3)).at[..., 0].set(7e6)}
        forward, constants = dev.build_forward(), make_constants(dev)
        base = dev.init_params_base["rfi_orbit_dev_base"]
        jac = jax.jacfwd(lambda b: forward({"rfi_orbit_dev_base": b}, state, constants)["rfi_orbit_dev"])(base)
        std = jnp.sqrt(jnp.sum(jac**2, axis=(3, 4, 5)))[0]  # (n_time_fine, 3)
        assert std.shape == (n_time * n_int_time, 3)
        assert jnp.allclose(std, jnp.asarray(_DEV["std_m"]), rtol=1e-9)

        with numpyro.handlers.seed(rng_seed=0):
            assert dev.build_set_params()({})["rfi_orbit_dev_base"].shape == base.shape

    @pytest.mark.parametrize("orbit_cls, n_params", [(NoDragOrbitFine, 6), (OrbitFine, 7)])
    def test_gradient_reaches_the_deviation_and_a_learnable_orbit(self, orbit_cls, n_params):
        """Through the displacement R(t) d(t) alone, so the orbit's gradient is the basis's.

        The base positions pass straight through (see the zero-deviation test).
        """
        cfg = _make_sgp4_config(n_params)
        orbit, dev = orbit_cls(), _deviation(cfg)
        orbit.setup(cfg)
        constants = {**make_constants(orbit), **make_constants(dev)}
        k_dev, k_w, k_step = jax.random.split(jax.random.PRNGKey(2), 3)
        params = {
            "rfi_orbit_base": orbit.init_params_base["rfi_orbit_base"],
            "rfi_orbit_dev_base": jax.random.normal(k_dev, dev.init_params_base["rfi_orbit_dev_base"].shape),
        }
        weights = jax.random.normal(k_w, (cfg.n_rfi, cfg.n_time_fine, 3))

        def loss(params):
            state = orbit.build_forward()(params, {}, constants)
            moved = dev.build_forward()(params, state, constants)["rfi_xyz"] - state["rfi_xyz"]
            return jnp.vdot(weights, moved)

        grads = jax.grad(loss)(params)
        for name in params:
            step = jax.random.normal(k_step, params[name].shape)
            shifted = lambda e: loss({**params, name: params[name] + e * step})
            # A wide step: R d is a difference of ~7e6 m positions, which a narrow one rounds away.
            fd = (shifted(1e-2) - shifted(-1e-2)) / 2e-2
            assert jnp.any(grads[name] != 0), name
            assert jnp.allclose(jnp.vdot(grads[name], step), fd, rtol=1e-4), name

    def test_config_is_validated(self):
        from tabascal.schema import ConfigValidationError

        for bad in ({"std_m": [1.0, 2.0]}, {"std_m": -1.0}, {"amplitude": 1.0}, {"std_m": None},
                    {"std_m": np.ones((1, 3))}, {"std_m": np.ma.array(1.0, mask=True)}):
            with pytest.raises(ConfigValidationError):
                OrbitDeviationFine(bad)
        # One number is all three axes; half_duration is half the observation.
        cfg = make_trajectory_config()
        comp = _deviation(cfg, std_m=5.0, corr_time_s="half_duration")
        assert comp.std == [5.0] * 3
        assert _deviation(cfg, std_m=np.array(5.0)).std == [5.0] * 3
        assert comp.corr_time == [float(cfg.times[-1] - cfg.times[0]) / 2] * 3
