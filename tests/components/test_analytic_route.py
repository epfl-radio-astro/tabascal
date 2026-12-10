"""The data-grid route -- FixedOrbit, ComplexRFIVarAnt/ConstAnt, AnalyticVis -- against
its Fine twins and against a dense Riemann sum of the integral AnalyticVis evaluates."""

from math import factorial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tabascal.components import (
    BASE_STATE_KEYS,
    ComponentOrderError,
    dependency_order,
    in_tree_components,
    validate_component_order,
)
from tabascal.components.rfi_signal import (
    BaseGPRFI,
    ComplexRFIConstAnt,
    ComplexRFIConstAntFine,
    ComplexRFIVarAnt,
    ComplexRFIVarAntFine,
)
from tabascal.components.rfi_vis import AnalyticVis, RiemannVisFine
from tabascal.components.trajectory import (
    FixedOrbit,
    FixedOrbitFine,
    OrbitDeviation,
    OrbitTimeOffset,
    PhaseCalculationRFI,
    get_satellite_positions,
    ric_basis,
)
from tabascal.interferometry import calculate_rfi_vis_blocked
from tabascal.poly_interp import fine_offsets, interp_tables, monomial_tables
from tabascal.time import JulianDate, secs_to_days
from tabascal.schema import ConfigValidationError, validate_config
from tabascal.write import rfi_vis_per_sat
from ri_kernels.jax_api import RFIAnalyticVisOp

from .conftest import active_precision, make_constants
from .test_component_order import check
from .test_rfi_signal import make_rfi_config
from .test_trajectory import _EPOCH_JD, make_trajectory_config

ANALYTIC = {"stencil": 1, "segments": 2, "terms": 6, "cubic_terms": 3, "scratch_mb": 256}
PRECISE = {"segments": 4, "terms": 16, "cubic_terms": 3}
DATA = [FixedOrbit, ComplexRFIVarAnt, AnalyticVis]
SIGNALS = [
    pytest.param(ComplexRFIVarAnt, ComplexRFIVarAntFine, id="VarAnt"),
    pytest.param(ComplexRFIConstAnt, ComplexRFIConstAntFine, id="ConstAnt"),
]


@pytest.fixture(params=[False, True], ids=["float32", "float64"])
def working_precision(request):
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", request.param)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


def make_config(
    n_ant=4, n_rfi=1, n_freq=2, n_time=6, n_int_time=5, n_int_freq=1,
    int_time=8.0, chan_width=1e6, corr_time=200.0, rfi_args=None, rfi_mask=None,
):
    """A mock TabConfig for both routes, with the fine grid where TabConfig puts it."""
    traj = make_trajectory_config(
        n_ant=n_ant, n_rfi=n_rfi, n_freq=n_freq, n_time=n_time,
        n_int_time=n_int_time, n_int_freq=n_int_freq,
    )
    sig = make_rfi_config(
        n_rfi=n_rfi, n_rfi_real=n_rfi, n_ant=n_ant, n_freq=n_freq, n_time=n_time,
        n_int_freq=n_int_freq, n_int_time=n_int_time, corr_time=corr_time, corr_freq=1e9,
        init="sample",
    )
    times = int_time * np.arange(n_time, dtype=np.float64)
    freqs = 1.4e9 + chan_width * np.arange(n_freq, dtype=np.float64)
    a1, a2 = np.triu_indices(n_ant, 1)

    cfg = SimpleNamespace(**{**vars(sig), **vars(traj)})
    cfg.config = sig.config
    # float64 whatever the session precision, as TabConfig keeps them.
    cfg.times, cfg.freqs = times, freqs
    cfg.times_fine = (times[:, None] + fine_offsets(n_int_time, int_time)).ravel()
    cfg.freqs_fine = (freqs[:, None] + fine_offsets(n_int_freq, chan_width)).ravel()
    cfg.times_jd = _EPOCH_JD + times / 86400.0
    cfg.times_jd_fine = _EPOCH_JD + cfg.times_fine / 86400.0
    cfg.int_time, cfg.chan_width = int_time, chan_width
    cfg.a1, cfg.a2, cfg.n_bl = a1.astype("int32"), a2.astype("int32"), len(a1)
    cfg.rfi_mask = rfi_mask
    cfg.rfi_mask_fine = None if rfi_mask is None else np.repeat(rfi_mask, n_int_time, axis=-1)
    rfi_extra = dict(rfi_args or {})
    cfg._traj_kwargs = {
        "path_order": rfi_extra.pop("path_order", 3),
        "path_nodes": rfi_extra.pop("path_nodes", "auto"),
    }
    cfg._analytic_kwargs = {**ANALYTIC, **rfi_extra.pop("analytic", {})}
    cfg._riemann_kwargs = (
        {"backend": "jax", "baseline_block_size": rfi_extra.pop("baseline_block_size")}
        if "baseline_block_size" in rfi_extra
        else {}
    )
    cfg._sig_kwargs = {**sig._rfi_comp_kwargs, **rfi_extra}
    return cfg


def _build_comp(cls, cfg):
    if cls in (FixedOrbit, PhaseCalculationRFI):
        return cls(cfg._traj_kwargs)
    if cls is OrbitDeviation:
        return cls(getattr(cfg, "_dev_kwargs", {}))
    if issubclass(cls, BaseGPRFI):
        return cls(cfg._sig_kwargs)
    if cls is AnalyticVis:
        return cls(cfg._analytic_kwargs)
    if cls is RiemannVisFine:
        return cls(cfg._riemann_kwargs)
    return cls()


def run_route(components, cfg):
    """Set ``components`` up on ``cfg``; return their chained forward and the signal's init."""
    comps = [_build_comp(cls, cfg) for cls in components]
    for comp in comps:
        comp.setup(cfg)
    constants = {k: v for comp in comps for k, v in make_constants(comp).items()}
    forwards = [comp.build_forward() for comp in comps]

    def run(params):
        state = {"vis_rfi": jnp.zeros((cfg.n_bl, cfg.n_freq, cfg.n_time), dtype=complex)}
        for forward in forwards:
            state = forward(params, state, constants)
        return state

    signals = [c for c in comps if isinstance(c, BaseGPRFI)]
    return run, (signals[0].init_params_base if signals else {})


def trajectory_state(cls, cfg):
    comp = _build_comp(cls, cfg)
    comp.setup(cfg)
    return comp.build_forward()({}, {}, make_constants(comp))


def fine_phase(phase, delay, cfg, n_int_time):
    """The phase at ``n_int_time`` samples per cell from the centre phase and the
    delay's Taylor series, ``(r, a, f, n_int_freq, t, n_int_time)``."""
    dt = jnp.asarray(fine_offsets(n_int_time, cfg.int_time), phase.dtype)
    dnu = fine_offsets(cfg.n_int_freq, cfg.chan_width) / 1e6
    nu = jnp.asarray(np.asarray(cfg.freqs)[:, None] / 1e6 + dnu, phase.dtype)
    dnu = jnp.asarray(dnu, phase.dtype)
    dtau = sum(delay[..., k, None] * dt**k / factorial(k) for k in range(1, delay.shape[-1]))
    # MHz times microseconds is cycles.
    cycles = nu[:, :, None, None] * dtau[:, :, None, None] + dnu[:, None, None] * delay[:, :, None, None, :, :1]
    return phase[:, :, :, None, :, None] + 2 * jnp.pi * cycles


def fine_amp(amp, cfg, h, n_int_time):
    """The signal at ``n_int_time`` samples per cell through the ``2h + 1`` stencil."""
    wt, st = interp_tables(cfg.n_time, h, fine_offsets(n_int_time, cfg.int_time) / cfg.int_time)
    wf, sf = interp_tables(cfg.n_freq, h, fine_offsets(cfg.n_int_freq, cfg.chan_width) / cfg.chan_width)
    stencil = amp[:, :, sf[:, None] + np.arange(wf.shape[1])][..., st[:, None] + np.arange(wt.shape[1])]
    real = amp.real.dtype
    return jnp.einsum("rafktl,fku,tlv->rafutv", stencil, jnp.asarray(wf, real), jnp.asarray(wt, real))


def dense_vis(amp, phase, delay, cfg, h, n=2001):
    """Midpoint rule at ``n`` samples per cell of AnalyticVis's time integral."""
    shape = amp.shape[:2] + (cfg.n_freq * cfg.n_int_freq, cfg.n_time * n)
    A = fine_amp(amp, cfg, h, n).reshape(shape)
    P = fine_phase(phase, delay, cfg, n).reshape(shape)
    return calculate_rfi_vis_blocked(A, P, jnp.asarray(cfg.a1), jnp.asarray(cfg.a2), cfg.n_int_freq, n, None)


def op_case(n_int_freq=3, stencil=1, **options):
    """Two sources on six antennas (three unused), a reversed pair and an autocorrelation.

    Across a cell the delay winds up to 1.5 turns linearly, 0.2 quadratically, 0.05 cubically.
    """
    analytic_opts = {**ANALYTIC, "stencil": stencil, "n_int_freq": n_int_freq, **options}
    cfg = SimpleNamespace(
        n_ant=6, n_freq=3, n_time=5, n_int_freq=n_int_freq, int_time=2.0, chan_width=1e6,
        freqs=1.4e9 + 1e6 * np.arange(3.0),
        a1=np.array([2, 0, 4, 1], np.int32), a2=np.array([4, 2, 2, 1], np.int32),
        _analytic_kwargs=analytic_opts,
        config=validate_config({"model": {"components": []}}),
    )
    cfg.n_bl = len(cfg.a1)
    rng = np.random.default_rng(7)
    shape = (2, cfg.n_ant, cfg.n_freq, cfg.n_time)
    half = cfg.int_time / 2
    delay = [rng.uniform(-5.0, 5.0, shape[:2] + (cfg.n_time,))]  # us
    for k, turns in ((1, 1.5), (2, 0.2), (3, 0.05)):
        scale = turns * factorial(k) / (cfg.freqs[0] / 1e6 * half**k)  # us/s^k
        delay.append(rng.uniform(-scale, scale, shape[:2] + (cfg.n_time,)))
    state = {
        "rfi_A": jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape)),
        "rfi_phase": jnp.asarray(rng.uniform(0, 2 * np.pi, shape)),
        "rfi_delay_poly_us": jnp.asarray(np.stack(delay, -1)),
        "vis_rfi": jnp.asarray(rng.normal(size=(cfg.n_bl, 3, 5)) + 1j * rng.normal(size=(cfg.n_bl, 3, 5))),
    }
    return cfg, state


def analytic_call(cfg, state):
    comp = AnalyticVis(cfg._analytic_kwargs)
    comp.setup(cfg)
    forward, constants = comp.build_forward(), make_constants(comp)
    return lambda amp, phase: forward({}, {**state, "rfi_A": amp, "rfi_phase": phase}, constants)["vis_rfi"]


def op_vis(cfg, state, s):
    """Source ``s`` alone and unmasked through the op, with the full-axis tables."""
    options = {k: v for k, v in cfg._analytic_kwargs.items() if k in ANALYTIC}
    h, dtype = options.pop("stencil"), state["rfi_phase"].dtype
    dnu = fine_offsets(cfg.n_int_freq, cfg.chan_width)
    w_freq, start_freq = interp_tables(cfg.n_freq, h, dnu / cfg.chan_width)
    g_time, start_time = monomial_tables(cfg.n_time, h)
    one = lambda key: jnp.swapaxes(state[key][s : s + 1], 0, 1)
    real = lambda x: jnp.asarray(x, dtype)
    return RFIAnalyticVisOp(cfg.n_ant, cfg.a1, cfg.a2).eval(
        one("rfi_A"), one("rfi_phase"), real(one("rfi_delay_poly_us")),
        real(w_freq), jnp.asarray(start_freq, jnp.int32), real(g_time),
        jnp.asarray(start_time, jnp.int32), real(dnu / 1e6), real(cfg.int_time),
        real(cfg.freqs / 1e6), **options,
    )


def rel_err(got, expected):
    return float(jnp.abs(got - expected).max()) / float(jnp.abs(expected).max())


class TestFixedOrbit:

    @pytest.mark.parametrize("order", [0, 3])
    def test_writes_the_data_grid(self, order):
        state = trajectory_state(FixedOrbit, make_config(rfi_args={"path_order": order}))
        assert {k: v.shape for k, v in state.items()} == {
            "rfi_xyz": (1, 6, 3), "rfi_xyz_nodes": (1, 6, 4 * order + 1, 3),
            "rfi_phase": (1, 4, 2, 6), "rfi_delay_poly_us": (1, 4, 6, order + 1),
        }
        np.testing.assert_array_equal(state["rfi_xyz"], state["rfi_xyz_nodes"][:, :, 2 * order])

    def test_the_node_fit_is_the_all_samples_fit(self):
        """The default 13 nodes give the delay a 41-node fit does, at 41 samples per cell."""
        cfg = make_config()
        default = trajectory_state(FixedOrbit, cfg)["rfi_delay_poly_us"]
        cfg._traj_kwargs["path_nodes"] = 41
        full = trajectory_state(FixedOrbit, cfg)["rfi_delay_poly_us"]
        dt = fine_offsets(41, cfg.int_time)
        basis = dt[:, None] ** np.arange(4) / np.array([factorial(k) for k in range(4)])
        # 1e-6 us is 0.3 mm of path.
        assert np.abs((np.asarray(default) - np.asarray(full)) @ basis.T).max() < 1e-6

    def test_the_centre_phase_is_the_fine_grid_phase(self):
        """As a baseline sees it: the absolute phase carries ~20 us of float64 jitter
        in the propagation times, common to every antenna."""
        cfg = make_config(n_int_time=5)
        fine = np.asarray(trajectory_state(FixedOrbitFine, cfg)["rfi_phase"])[..., 2::5]
        state = trajectory_state(FixedOrbit, cfg)
        # relative to the array mean: no antenna carries the range to the satellite
        assert float(jnp.abs(state["rfi_delay_poly_us"][..., 0]).max()) < 20.0
        data, a1, a2 = np.asarray(state["rfi_phase"]), cfg.a1, cfg.a2
        d = (data[:, a1] - data[:, a2]) - (fine[:, a1] - fine[:, a2])
        d = (d + np.pi) % (2 * np.pi) - np.pi
        assert np.abs(d).max() < (1e-4 if active_precision() == "double" else 1e-2)

    @pytest.mark.parametrize("n_int_time, n_int_freq", [(5, 1), (6, 1), (11, 3)])
    def test_rebuilds_the_fine_grid_differential_phase(self, n_int_time, n_int_freq):
        cfg = make_config(n_ant=5, n_int_time=n_int_time, n_int_freq=n_int_freq)
        fine = np.asarray(trajectory_state(FixedOrbitFine, cfg)["rfi_phase"])
        a1, a2 = cfg.a1, cfg.a2
        errors = {}
        for order in (1, 3):
            cfg._traj_kwargs["path_order"] = order
            state = trajectory_state(FixedOrbit, cfg)
            phase = np.asarray(fine_phase(state["rfi_phase"], state["rfi_delay_poly_us"], cfg, n_int_time))
            phase = phase.reshape(fine.shape)
            d = (phase[:, a1] - phase[:, a2]) - (fine[:, a1] - fine[:, a2])
            errors[order] = np.degrees(np.abs((d + np.pi) % (2 * np.pi) - np.pi).max())
        assert errors[3] < (0.05 if active_precision() == "double" else 0.5), errors
        assert errors[1] > errors[3]

    @pytest.mark.parametrize("args, key", [
        *[({"path_order": v}, "path_order") for v in (-1, 1.5, True, 4)],
        *[({"path_nodes": v}, "path_nodes") for v in (3, 0, 2.5, True, 6)],
    ])
    def test_a_bad_path_setting_is_refused(self, args, key):
        with pytest.raises(ConfigValidationError, match=key):
            FixedOrbit(args)


class TestDataGridSignal:

    @pytest.mark.parametrize("signal_type", ["complex", "real"])
    @pytest.mark.parametrize("data_cls, fine_cls", SIGNALS)
    def test_is_the_fine_signal_at_each_cells_own_sample(self, data_cls, fine_cls, signal_type):
        cfg = make_config(n_int_time=5, n_int_freq=3, rfi_args={"signal_type": signal_type})
        data, fine = data_cls(cfg._sig_kwargs), fine_cls(cfg._sig_kwargs)
        data.setup(cfg)
        fine.setup(cfg)
        assert data.signal_type == fine.signal_type == signal_type
        params = fine.init_params_base
        assert {k: v.shape for k, v in data.init_params_base.items()} == {k: v.shape for k, v in params.items()}
        for name in ("mu_rfi_k", "sigma_rfi_k"):
            np.testing.assert_array_equal(getattr(data, name), getattr(fine, name))
        A = data.build_forward()(params, {}, make_constants(data))["rfi_A"]
        A_fine = fine.build_forward()(params, {}, make_constants(fine))["rfi_A"]
        assert A.shape == (1, 4, 2, 6)
        tol = 1e-10 if active_precision() == "double" else 1e-4
        np.testing.assert_allclose(A, A_fine[:, :, 1::3, 2::5], rtol=tol, atol=tol)

    @pytest.mark.parametrize("data_cls", [ComplexRFIVarAnt, ComplexRFIConstAnt])
    def test_the_elevation_mask_leaves_the_signal_whole(self, data_cls):
        """AnalyticVis masks each source's visibility, so rfi_A is the unmasked signal."""
        cfgs = [make_config(rfi_mask=None if mask is None else mask[None]) for mask in (None, np.arange(6) < 4)]
        comps = [data_cls(c._sig_kwargs) for c in cfgs]
        for comp, cfg in zip(comps, cfgs):
            comp.setup(cfg)
        params = comps[0].init_params_base
        A, A_masked = (c.build_forward()(params, {}, make_constants(c))["rfi_A"] for c in comps)
        assert bool(jnp.all(A != 0))
        np.testing.assert_array_equal(A_masked, A)


class TestAnalyticVis:

    @pytest.mark.parametrize("n_int_freq, stencil, options", [(3, 1, PRECISE), (1, 2, PRECISE), (3, 1, {})])
    def test_is_the_dense_riemann_sum(self, working_precision, n_int_freq, stencil, options):
        """Added to the incoming vis_rfi; the reversed pair is the conjugate."""
        cfg, state = op_case(n_int_freq, stencil, **options)
        got = analytic_call(cfg, state)(state["rfi_A"], state["rfi_phase"]) - state["vis_rfi"]
        expected = dense_vis(state["rfi_A"], state["rfi_phase"], state["rfi_delay_poly_us"], cfg, stencil)
        # The default expansion is the measured speed/accuracy trade; the dense
        # sum's own midpoint error is ~2e-6 here.
        tol = (1e-5 if jax.config.x64_enabled else 1e-4) if options else 1e-4
        assert rel_err(got, expected) < tol
        eps = 1e-12 if jax.config.x64_enabled else 1e-5
        np.testing.assert_allclose(got[2], jnp.conj(got[0]), rtol=0, atol=eps * float(jnp.abs(got).max()))

    def test_derivatives_are_the_dense_riemann_sums(self, working_precision):
        """With respect to the signal and the phase, forward and reverse."""
        cfg, state = op_case(**PRECISE)
        call = analytic_call(cfg, state)
        dense = lambda amp, phase: dense_vis(amp, phase, state["rfi_delay_poly_us"], cfg, 1)
        primals = (state["rfi_A"], state["rfi_phase"])
        rng = np.random.default_rng(1)
        amp, phase = primals
        tangents = (
            jnp.asarray(rng.normal(size=amp.shape) + 1j * rng.normal(size=amp.shape), amp.dtype),
            jnp.asarray(rng.normal(size=phase.shape), phase.dtype),
        )
        tol = 1e-5 if jax.config.x64_enabled else 1e-4
        assert rel_err(jax.jvp(call, primals, tangents)[1], jax.jvp(dense, primals, tangents)[1]) < tol
        vis, pullback = jax.vjp(call, *primals)
        _, dense_pullback = jax.vjp(dense, *primals)
        cot = jnp.asarray(rng.normal(size=vis.shape) + 1j * rng.normal(size=vis.shape), vis.dtype)
        for got, expected in zip(pullback(cot), dense_pullback(cot)):
            assert rel_err(got, expected) < tol

    def test_each_source_is_masked_after_interpolation(self):
        """Source 0 in view in two windows, one a single cell; source 1 throughout. A
        visible edge cell's centred stencil reads its masked neighbour's signal."""
        cfg, state = op_case(n_int_freq=1)
        cfg.rfi_mask = np.array([[True, True, False, True, False], [True] * 5])
        state = {**state, "vis_rfi": jnp.zeros_like(state["vis_rfi"])}
        amp, phase = state["rfi_A"], state["rfi_phase"]
        call = analytic_call(cfg, state)
        vis, pullback = jax.vjp(call, amp, phase)
        expected = sum(op_vis(cfg, state, s) * cfg.rfi_mask[s] for s in range(2))
        tol = 1e-12 if jax.config.x64_enabled else 1e-5
        np.testing.assert_allclose(vis, expected, rtol=tol, atol=tol * float(jnp.abs(vis).max()))
        hidden = ~cfg.rfi_mask[0]
        for grad in pullback(jnp.where(hidden, jnp.ones_like(vis), 0)):
            assert bool(jnp.all(grad[0] == 0)) and bool(jnp.any(grad[1] != 0))
        assert bool(jnp.any(pullback(jnp.where(hidden, 0, jnp.ones_like(vis)))[0][0, ..., 2] != 0))
        alone = amp.at[1].set(0)
        vis0, bumped = (call(a, phase) for a in (alone, alone.at[0, ..., 2].add(1)))
        assert bool(jnp.all(vis0[..., hidden] == 0)) and bool(jnp.all(bumped[..., hidden] == 0))
        assert bool(jnp.all(bumped[..., [1, 3]] != vis0[..., [1, 3]]))
        jaxpr = str(jax.make_jaxpr(lambda a, t: jax.jvp(lambda a: call(a, phase), (a,), (t,)))(amp, amp))
        assert "rfi_analytic_jvp_op" in jaxpr and "rfi_analytic_full_jvp_op" not in jaxpr

    @pytest.mark.parametrize("signals, n_int_freq", [
        pytest.param((ComplexRFIVarAntFine, ComplexRFIVarAnt), 1, id="VarAnt-1"),
        pytest.param((ComplexRFIVarAntFine, ComplexRFIVarAnt), 3, id="VarAnt-3"),
        pytest.param((ComplexRFIConstAntFine, ComplexRFIConstAnt), 3, id="ConstAnt-3"),
    ])
    def test_approximates_the_fine_grid_route(self, signals, n_int_freq):
        """The same latent parameters through both routes, and closer than holding each
        cell's value (stencil 0). Cells wind ~4 turns: 101 samples keep the fine route's
        own Riemann error (6e-3 at 31) below the signal interpolation's (9e-4)."""
        cfg = make_config(n_ant=5, n_int_time=101, n_int_freq=n_int_freq, corr_time=80.0)
        # The default GP prior keeps only the DC mode on this short grid: a constant
        # signal, which every stencil interpolates exactly. A shallower roll-off and
        # cutoff let it vary across cells so stencil > 0 is actually exercised.
        cfg._sig_kwargs["gammas"], cfg._sig_kwargs["cutoff"] = [3, 3], 1e-9
        fine, params = run_route([FixedOrbitFine, signals[0], RiemannVisFine], cfg)
        # A fixed latent, not a draw: every kept mode is set, so the signal varies within a cell.
        params = {k: jnp.cos(jnp.arange(v.size, dtype=v.dtype).reshape(v.shape) + i)
                  for i, (k, v) in enumerate(sorted(params.items()))}
        expected = fine(params)["vis_rfi"]
        err = rel_err(run_route([FixedOrbit, signals[1], AnalyticVis], cfg)[0](params)["vis_rfi"], expected)
        cfg._analytic_kwargs["stencil"] = 0
        err_held = rel_err(run_route([FixedOrbit, signals[1], AnalyticVis], cfg)[0](params)["vis_rfi"], expected)
        assert err < 1e-2 and err < err_held / 3, (err, err_held)

    def test_the_route_does_not_read_the_fine_grid(self):
        """One fine sample per cell, as TabConfig sets on this route, changes nothing:
        in particular the path fit keeps its cubic."""
        s1, s41 = [run(p) for run, p in (run_route(DATA, make_config(n_int_time=n)) for n in (1, 41))]
        assert s1["rfi_delay_poly_us"].shape[-1] == 4
        for key in s1:
            np.testing.assert_array_equal(s1[key], s41[key], err_msg=key)

    def test_the_gradient_reaches_the_latent_signal_through_the_signal_only_kernel(self):
        """The fixed orbit's phase is a constant, so its tangent is a symbolic zero."""
        run, params = run_route(DATA, make_config())
        loss = lambda p: jnp.sum(jnp.abs(run(p)["vis_rfi"]) ** 2)
        grads = jax.grad(loss)(params)
        assert set(grads) == {"rfi_k_r_base", "rfi_k_i_base"}
        assert all(bool(jnp.all(jnp.isfinite(g))) and float(jnp.abs(g).max()) > 0 for g in grads.values())
        # Both JVPs share one transpose, so the kernel shows in the JVP.
        jaxpr = str(jax.make_jaxpr(lambda p: jax.jvp(loss, (p,), (p,)))(params))
        assert "rfi_analytic_jvp_op" in jaxpr
        assert "rfi_analytic_full_jvp_op" not in jaxpr

    @pytest.mark.parametrize("key, value", [
        ("stencil", -1), ("stencil", 5), ("stencil", 1.5), ("segments", 0), ("terms", 33),
        ("terms", True), ("cubic_terms", 9), ("scratch_mb", 0), ("stencl", 1),
    ])
    def test_a_bad_analytic_option_is_refused(self, key, value):
        with pytest.raises(ConfigValidationError, match=key):
            AnalyticVis({**ANALYTIC, key: value})

    @pytest.mark.parametrize("backend, ok", [("ffi", True), (None, False), ("jax", False)])
    def test_ffi_is_the_only_backend(self, backend, ok):
        cfg, _ = op_case()
        if ok:
            AnalyticVis({**cfg._analytic_kwargs, "backend": backend}).setup(cfg)
        else:
            with pytest.raises(ConfigValidationError, match="backend"):
                AnalyticVis({**cfg._analytic_kwargs, "backend": backend})

    def test_a_repeated_baseline_is_refused(self):
        cfg, _ = op_case()
        vars(cfg).update({"a1": np.array([0, 0], np.int32), "a2": np.array([1, 1], np.int32), "n_bl": 2})
        with pytest.raises(RuntimeError, match=r"\(0, 1\)"):
            AnalyticVis(cfg._analytic_kwargs).setup(cfg)

    def test_the_per_satellite_split_is_each_source_alone(self):
        cfg, state = op_case()
        cfg.config = validate_config({
            "data": {"save_rfi_per_sat": True},
            "model": {
                "components": [
                    {"trajectory.FixedOrbit": {"norad_ids": [101, 102]}},
                    "rfi_signal.ComplexRFIVarAnt",
                    {"rfi_vis.AnalyticVis": cfg._analytic_kwargs},
                ]
            },
        })
        cfg.n_rfi = cfg.n_rfi_real = 2
        cfg.norad_ids = [101, 102]
        total = analytic_call(cfg, {**state, "vis_rfi": jnp.zeros_like(state["vis_rfi"])})(
            state["rfi_A"], state["rfi_phase"]
        )
        pred = {k: v[None] for k, v in {**state, "vis_rfi": total}.items()}

        vis_src, norad_ids = rfi_vis_per_sat(pred, cfg)

        assert norad_ids == [101, 102]
        tol = 1e-10 if active_precision() == "double" else 1e-4
        for s in range(2):
            np.testing.assert_allclose(vis_src[0, s], op_vis(cfg, state, s), rtol=tol, atol=tol)
        np.testing.assert_allclose(vis_src[0].sum(0), total, rtol=tol, atol=tol)


class TestComponentOrder:

    @pytest.mark.parametrize("signal", ["rfi_signal.ComplexRFIVarAnt", "rfi_signal.ComplexRFIConstAnt"])
    def test_the_data_grid_chain_assembles(self, signal):
        check(["trajectory.FixedOrbit", signal, "rfi_vis.AnalyticVis", "ast_vis.GPVisAst", "gains.UnitaryGains"])

    @pytest.mark.parametrize("refs, consumer, key", [
        (["trajectory.FixedOrbit", "rfi_signal.ComplexRFIVarAnt", "rfi_vis.RiemannVisFine"], "rfi_vis.RiemannVisFine", "rfi_phase"),
        (["trajectory.FixedOrbitFine", "rfi_signal.ComplexRFIConstAnt", "rfi_vis.RiemannVisFine"], "rfi_vis.RiemannVisFine", "rfi_A"),
        (["trajectory.FixedOrbit", "rfi_signal.ComplexRFIVarAntFine", "rfi_vis.AnalyticVis"], "rfi_vis.AnalyticVis", "rfi_A"),
        (["trajectory.FixedOrbit", "trajectory.PhaseCalculationRFIFine"], "trajectory.PhaseCalculationRFIFine", "rfi_xyz"),
    ])
    def test_a_grid_mismatch_is_refused_at_assembly(self, refs, consumer, key):
        with pytest.raises(ComponentOrderError) as excinfo:
            check(refs)
        message = str(excinfo.value)
        for part in (consumer, key, "fine grid", "data grid"):
            assert part in message, (part, message)

    def test_a_missing_producer_is_offered_on_the_right_grid(self):
        with pytest.raises(ComponentOrderError) as excinfo:
            check(["rfi_signal.ComplexRFIVarAnt", "rfi_vis.AnalyticVis"])
        message = str(excinfo.value)
        assert "'trajectory.FixedOrbit'" in message
        assert "FixedOrbitFine" not in message and "PhaseCalculationRFIFine" not in message
        with pytest.raises(ComponentOrderError) as excinfo:
            check(["trajectory.FixedOrbit", "rfi_vis.AnalyticVis", "rfi_signal.ComplexRFIVarAntFine"])
        message = str(excinfo.value)
        assert "'rfi_signal.ComplexRFIVarAntFine' (model.components[2]) writes it, but on the fine grid" in message
        assert "'rfi_signal.ComplexRFIVarAnt'" in message
        assert "add one" not in message and "wrong order" not in message


def circular_nodes(cfg, n_nodes, n_rfi=1):
    """An inclined circular orbit at the node times, ``(n_rfi, n_time, n_nodes, 3)``, and those times."""
    t = (np.asarray(cfg.times)[:, None] + fine_offsets(n_nodes, cfg.int_time)).ravel()
    w, inc = 2 * np.pi / 5400.0, 0.9
    tilt = np.array([[1, 0, 0], [0, np.cos(inc), -np.sin(inc)], [0, np.sin(inc), np.cos(inc)]])
    xyz = 6.9e6 * np.stack([np.cos(w * t), np.sin(w * t), 0 * t], -1) @ tilt.T
    return jnp.asarray(np.broadcast_to(xyz.reshape(cfg.n_time, n_nodes, 3), (n_rfi, cfg.n_time, n_nodes, 3))), t


@pytest.mark.requires_double
class TestDataGridDeviation:

    @pytest.mark.parametrize("order", [0, 3])
    def test_the_phase_calculation_is_the_orbits_own(self, order):
        cfg = make_config(n_ant=5, rfi_args={"path_order": order})
        orbit = trajectory_state(FixedOrbit, cfg)
        calc = PhaseCalculationRFI(cfg._traj_kwargs)
        calc.setup(cfg)
        state = calc.build_forward()({}, {"rfi_xyz_nodes": orbit["rfi_xyz_nodes"]}, make_constants(calc))
        # Across the cell, as a fitted polynomial: 1e-9 us is 0.3 um of path.
        dt = fine_offsets(41, cfg.int_time)
        basis = dt[:, None] ** np.arange(order + 1) / np.array([factorial(k) for k in range(order + 1)])
        diff = np.asarray(state["rfi_delay_poly_us"] - orbit["rfi_delay_poly_us"]) @ basis.T
        assert np.abs(diff).max() < 1e-9
        d = state["rfi_phase"] - orbit["rfi_phase"]
        assert float(jnp.abs((d + jnp.pi) % (2 * jnp.pi) - jnp.pi).max()) < 1e-6

    @pytest.mark.parametrize("n_time, n_nodes, pad", [(6, 13, 2.0), (7, 1, 1.0), (5, 5, 1.5)])
    def test_the_deviation_is_a_ric_offset_with_the_configured_prior(self, n_time, n_nodes, pad):
        """Zero is the orbit exactly; otherwise R^T (xyz - base) is the deviation, linear in
        the latents, so its Jacobian gives the prior std at every node exactly."""
        cfg = make_config(n_rfi=2, n_time=n_time)
        std = [30.0, 200.0, 70.0]
        dev = OrbitDeviation({"std_m": std, "corr_time_s": [40.0, 90.0, 60.0], "time_pad_factor": pad})
        dev.setup(cfg)
        base, t = circular_nodes(cfg, n_nodes, n_rfi=2)
        forward, constants = jax.jit(dev.build_forward()), make_constants(dev)
        zero = forward(dev.init_params_base, {"rfi_xyz_nodes": base}, constants)
        assert jnp.array_equal(zero["rfi_xyz_nodes"], base) and not jnp.any(zero["rfi_orbit_dev"])

        basis = ric_basis(base.reshape(2, -1, 3), jnp.asarray(t))

        def ric(latents):
            out = forward({"rfi_orbit_dev_base": latents}, {"rfi_xyz_nodes": base}, constants)
            moved = out["rfi_xyz_nodes"].reshape(2, -1, 3) - base.reshape(2, -1, 3)
            return jnp.einsum("stji,stj->sti", basis, moved), out

        latents = jax.random.normal(jax.random.PRNGKey(1), dev.init_params_base["rfi_orbit_dev_base"].shape)
        dev_nodes, out = ric(latents)
        centre = dev_nodes.reshape(2, n_time, n_nodes, 3)[:, :, n_nodes // 2]
        np.testing.assert_allclose(out["rfi_orbit_dev"], centre, atol=1e-6)
        np.testing.assert_array_equal(out["rfi_xyz"], out["rfi_xyz_nodes"][:, :, n_nodes // 2])

        jac = jax.jacfwd(lambda b: ric(b)[0])(dev.init_params_base["rfi_orbit_dev_base"])
        prior = jnp.sqrt(jnp.sum(jac**2, axis=(3, 4, 5)))[0]  # (n_time * n_nodes, 3)
        np.testing.assert_allclose(prior, np.broadcast_to(std, prior.shape), rtol=1e-6)

    def test_the_gradient_reaches_the_deviation_through_the_analytic_kernel(self):
        """FixedOrbit -> OrbitDeviation -> PhaseCalculationRFI -> AnalyticVis, against central
        differences of the phase and of the visibilities. The unreduced phase is ~1e6 turns,
        so float64 leaves the phase ~1e-8 rad of noise and the kernel's forward ~1e-8 of
        the loss: the steps are the smallest that clear them, and the tolerances what is
        left. (The relative delay moves ~1e-8 us per metre, below that floor, so it is held
        to FixedOrbit's values above rather than differenced.)"""
        cfg = make_config(n_ant=4, rfi_args={"analytic": PRECISE})
        cfg._dev_kwargs = {"std_m": 1.0}
        chain = [FixedOrbit, OrbitDeviation, PhaseCalculationRFI, ComplexRFIVarAnt, AnalyticVis]
        run, params = run_route(chain, cfg)
        trajectory, _ = run_route(chain[:3], cfg)
        key = jax.random.split(jax.random.PRNGKey(3), 4)
        dev = OrbitDeviation(cfg._dev_kwargs)
        dev.setup(cfg)
        shape = dev.init_params_base["rfi_orbit_dev_base"].shape
        x0, direction = jax.random.normal(key[0], shape), jax.random.normal(key[1], shape)
        w_vis = jax.random.normal(key[2], (cfg.n_bl, cfg.n_freq, cfg.n_time, 2)) @ jnp.array([1.0, 1j])
        w_phase = jax.random.normal(key[3], (1, cfg.n_ant, cfg.n_freq, cfg.n_time))

        def phase(x):
            return jnp.sum(w_phase * jnp.cos(trajectory({"rfi_orbit_dev_base": x})["rfi_phase"]))

        def vis(x):
            return jnp.sum((run({**params, "rfi_orbit_dev_base": x})["vis_rfi"] * jnp.conj(w_vis)).real)

        for loss, h, rtol in ((phase, 1e-4, 1e-4), (vis, 0.3, 2e-3)):
            loss = jax.jit(loss)
            fd = (loss(x0 + h * direction) - loss(x0 - h * direction)) / (2 * h)
            np.testing.assert_allclose(jnp.vdot(jax.grad(loss)(x0), direction), fd, rtol=rtol)

    def test_one_cell_of_one_node_is_refused(self):
        cfg = make_config(n_time=1)
        dev = OrbitDeviation({})
        dev.setup(cfg)
        base, _ = circular_nodes(cfg, 1)
        with pytest.raises(ValueError, match="path_nodes: 3"):
            dev.build_forward()(dev.init_params_base, {"rfi_xyz_nodes": base}, make_constants(dev))

    def test_config(self):
        for bad in ({"std_m": [1.0, 2.0]}, {"std_m": -1.0}, {"amplitude": 1.0}, {"std_m": None}):
            with pytest.raises(ConfigValidationError):
                OrbitDeviation(bad)
        assert OrbitDeviation({"std_m": 5.0}).config.std_m == (5.0,) * 3
        dev = OrbitDeviation({})
        dev.setup(make_config())
        assert dev.corr_time == [20.0] * 3  # half of the 40 s between the first and last cells


@pytest.mark.requires_double
class TestOrbitTimeOffset:

    @pytest.mark.parametrize("rate", [None, 30.0])
    def test_moves_each_satellite_along_its_own_orbit(self, rate):
        """Zero is the orbit exactly; otherwise each node is the record's position at
        t + tau (+ drift), to the Hermite path's sub-millimetre accuracy, with a gradient."""
        cfg = make_config(n_rfi=2, n_time=4)
        # Split dates, as TabConfig holds them: one float JD resolves ~20 us, 15 cm of track.
        cfg.times_jd = JulianDate(np.full(cfg.n_time, _EPOCH_JD), cfg.times / 86400.0)
        orbit = trajectory_state(FixedOrbit, cfg)
        base = orbit["rfi_xyz_nodes"]
        n_nodes = base.shape[2]
        off = OrbitTimeOffset({"std_s": 4.0, "rate_std_s_per_hour": rate, "max_offset_s": 20.0})
        off.setup(cfg)
        forward, constants = jax.jit(off.build_forward()), make_constants(off)
        zero = forward(off.init_params_base, {"rfi_xyz_nodes": base}, constants)
        assert jnp.array_equal(zero["rfi_xyz_nodes"], base)

        params = {k: jnp.array([1.7, -2.3]) for k in off.init_params_base}
        out = forward(params, {"rfi_xyz_nodes": base}, constants)
        node_t = (cfg.times[:, None] + fine_offsets(n_nodes, cfg.int_time)).ravel()
        for s in range(2):
            shift = 4.0 * params["rfi_time_offset_base"][s]
            if rate is not None:
                shift = shift + rate / 3600 * params["rfi_time_rate_base"][s] * (node_t - node_t.mean())
            jd = (cfg.times_jd[:1][:, None] + secs_to_days(np.asarray(node_t + shift))[None, :]).ravel()
            want = get_satellite_positions(cfg.orbit_records[s:s + 1], jd)[0]
            np.testing.assert_allclose(out["rfi_xyz_nodes"][s].reshape(-1, 3), want, atol=1e-3, rtol=0)
        np.testing.assert_allclose(out["rfi_time_offset_s"], 4.0 * params["rfi_time_offset_base"])

        def path(tau_base):
            return jnp.sum(forward({**params, "rfi_time_offset_base": tau_base}, {"rfi_xyz_nodes": base}, constants)["rfi_xyz"])

        x, d, h = params["rfi_time_offset_base"], jnp.array([0.6, -0.8]), 1e-4
        fd = (path(x + h * d) - path(x - h * d)) / (2 * h)
        np.testing.assert_allclose(jnp.vdot(jax.grad(path)(x), d), fd, rtol=1e-6)

    def test_the_scan_finds_each_offset_in_turn(self):
        """Against a loss whose satellites interact, the first sweep is pulled off by
        the other's starting value and the later ones correct it; a padded source
        stays at zero, and init: zero leaves the start alone."""
        cfg = make_config(n_rfi=3)
        cfg.n_rfi_real = 2
        target = jnp.array([1.3, -3.7])

        def loss(params):
            d = 2.0 * params["rfi_time_offset_base"][:2] - target
            return jnp.sum(d**2) + 0.5 * d[0] * d[1]

        def scan(passes):
            off = OrbitTimeOffset({"std_s": 2.0, "scan_range_s": 5.0, "scan_passes": passes})
            off.setup(cfg)
            return 2.0 * np.asarray(off.refine_init(off.init_params_base, jax.jit(loss))["rfi_time_offset_base"])

        assert abs(scan(1)[0] - 1.3) > 0.5
        np.testing.assert_allclose(scan(3), [1.3, -3.7, 0.0], atol=0.1 + 1e-9)
        zero = OrbitTimeOffset({"init": "zero"})
        zero.setup(cfg)
        assert zero.refine_init(zero.init_params_base, loss) is zero.init_params_base

    def test_the_scan_stays_inside_its_range_and_moves_only_on_a_strict_improvement(self):
        cfg = make_config(n_rfi=2)
        tried = []

        def loss(params):
            tried.append(2.0 * np.asarray(params["rfi_time_offset_base"]))
            return 2.4e15  # no satellite's offset tells

        off = OrbitTimeOffset({"std_s": 2.0, "max_offset_s": 1.0, "scan_range_s": 1.0, "scan_step_s": 0.6})
        off.setup(cfg)
        out = off.refine_init(off.init_params_base, loss)
        assert not np.any(np.asarray(out["rfi_time_offset_base"]))
        assert np.abs(np.array(tried)).max() == pytest.approx(0.6)

    @pytest.mark.parametrize("options, match", [
        ({"scan_range_s": 30.0, "max_offset_s": 20.0}, "wider than max_offset_s"),
        ({"scan_step_s": 3.0, "scan_range_s": 2.0}, "would try zero alone"),
    ])
    def test_a_bad_scan_is_refused(self, options, match):
        with pytest.raises(ValueError, match=match):
            OrbitTimeOffset.Config(**options)

    def test_the_offset_along_the_orbit_runs_before_the_ric_deviation(self):
        """Both rewrite rfi_xyz_nodes and do not commute: listed either way, the offset first."""
        refs = ["trajectory.FixedOrbit", "trajectory.OrbitDeviation", "trajectory.OrbitTimeOffset",
                "trajectory.PhaseCalculationRFI"]
        order = [refs[i] for i in dependency_order([in_tree_components()[r] for r in refs])]
        assert order.index("trajectory.OrbitTimeOffset") < order.index("trajectory.OrbitDeviation")
        # A list taken as written, as Model takes an explicit one, is refused instead.
        with pytest.raises(ComponentOrderError, match=r"\[2\] \(trajectory.OrbitTimeOffset\) must run before"):
            validate_component_order([in_tree_components()[r]() for r in refs], BASE_STATE_KEYS)


class TestDataGridDeviationOrder:

    def test_a_stale_phase_is_refused_and_the_sort_places_the_chain(self):
        listed = ["rfi_vis.AnalyticVis", "trajectory.OrbitDeviation", "rfi_signal.ComplexRFIVarAnt", "trajectory.FixedOrbit"]
        with pytest.raises(ConfigValidationError, match="leaves stale") as exc:
            validate_config({"model": {"components": listed, "precision": "double"}})
        assert "Add 'trajectory.PhaseCalculationRFI' to model.components." in str(exc.value)

        cfg = validate_config({"model": {"components": listed + ["trajectory.PhaseCalculationRFI"], "precision": "double"}})
        refs = [spec.ref for spec in cfg.model.components]
        chain = ["trajectory.FixedOrbit", "trajectory.OrbitDeviation", "trajectory.PhaseCalculationRFI", "rfi_vis.AnalyticVis"]
        assert [refs.index(r) for r in chain] == sorted(refs.index(r) for r in chain)

    def test_the_orbit_and_the_phase_calculation_must_share_their_nodes(self):
        components = [
            {"trajectory.FixedOrbit": {"path_order": 2}},
            "trajectory.PhaseCalculationRFI", "rfi_signal.ComplexRFIVarAnt", "rfi_vis.AnalyticVis",
        ]
        with pytest.raises(ConfigValidationError, match="trajectory.FixedOrbit has 9, trajectory.PhaseCalculationRFI has 13"):
            validate_config({"model": {"components": components, "precision": "double"}})
        components[1] = {"trajectory.PhaseCalculationRFI": {"path_order": 2}}
        validate_config({"model": {"components": components, "precision": "double"}})

