"""Tests for the per-antenna matched-filter RFI init.

Model per source: ``V_pq = c_p conj(c_q) exp(i (phi_p - phi_q)) S``, with ``S >= 0``.
"""

import warnings
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from jax import vmap

from tabascal.components.rfi_signal import ComplexRFIConstAntFine, ComplexRFIVarAntFine
from tabascal.rfi_estimate import (
    antenna_factors,
    light_curves_from_config,
    matched_filter_light_curves,
    rfi_phase_from_records,
)
from tabascal.schema import RFIGPConfig

from .components import test_rfi_signal as sig
from .test_rfi_estimate import make_tab_config, pairs, phases, source, template

N_ANT, N_FREQ, N_TIME = 8, 3, 40
INIT = "matched-filter-antenna"

# The accuracy these fixtures ask of a solved answer: iterative, so not rounding.
SOLVE_ATOL = 1e-6

# Two three-antenna groups, and the factors and per-baseline noise of each graph
# case: disconnected groups, then the same groups joined by one weak baseline.
TRIANGLES = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]
BRIDGED = np.sqrt(2.0) * np.exp(1j)
GRAPHS = {
    "two baselines": ([1, 1, np.sqrt(2.0), np.sqrt(2.0)], [(0, 1), (2, 3)], None),
    "two triangles": ([1, 1, 1, 2, 2, 2], TRIANGLES, None),
    "weak bridge": (
        [1, 1, 1, BRIDGED, BRIDGED, BRIDGED], TRIANGLES + [(2, 3)],
        [1.0] * 6 + [np.sqrt(1e3)],
    ),
    "feeble bridge": (
        [1, 1, 1, BRIDGED, BRIDGED, BRIDGED], TRIANGLES + [(0, 3)],
        [1.0] * 6 + [np.sqrt(1e9)],
    ),
}

# Four antennas on ``pairs(4)`` with (0, 1) unmeasured: no finite minimiser, since
# the factors ``[t, t, 1/t, 1/t]`` leave a loss of ``t^-4``.
RUNAWAY = np.array([np.nan, 1.0, 1.0, 1.0, 1.0, 0.0])


def factors(n_src=1, n_ant=N_ANT, seed=11):
    """Antenna factors with ~50 degree phase scatter, unequal moduli, unit mean power."""
    rng = np.random.default_rng(seed)
    c = rng.uniform(0.6, 1.5, (n_src, n_ant)) * np.exp(
        1j * np.deg2rad(50.0) * rng.normal(size=(n_src, n_ant))
    )
    return c / np.sqrt(np.mean(np.abs(c) ** 2, axis=1, keepdims=True))


def products(c):
    """The gauge-invariant ``c_p conj(c_q)``, per source."""
    return c[:, :, None] * np.conj(c[:, None, :])


def scene(n_src=1, n_time=N_TIME, autos=False, noise=None):
    """Sources seen through their own antenna factors, with optional noise."""
    a1, a2 = pairs(N_ANT, autos=autos)
    phase = phases(n_src, N_ANT, N_FREQ, n_time)
    c = factors(n_src)
    curves = [source(N_FREQ, n_time, seed=1 + s).real for s in range(n_src)]
    vis = sum(
        (c[s, a1] * np.conj(c[s, a2]))[:, None, None]
        * template(phase, a1, a2, s) * curves[s]
        for s in range(n_src)
    )
    if noise is not None:
        rng = np.random.default_rng(2)
        vis = vis + noise * (rng.normal(size=vis.shape) + 1j * rng.normal(size=vis.shape))
    return SimpleNamespace(
        vis=vis, phase=phase, a1=a1, a2=a2, c=c, curves=np.array(curves),
        args=(vis, phase, a1, a2),
    )


def assert_factors(got, truth):
    np.testing.assert_allclose(products(got), products(truth), rtol=0, atol=SOLVE_ATOL)


def seeded_vis(vis, phase, a1, a2, **kwargs):
    """The visibilities the seed ``c_p sqrt(|S_hat|)`` of source 0 stands for."""
    c = antenna_factors(vis, phase, a1, a2, **kwargs)
    lc, _ = matched_filter_light_curves(
        vis, phase, a1, a2, flags=kwargs.get("flags"), noise=kwargs.get("noise"),
        antenna_factors=c,
    )
    amp = c[0][:, None, None] * np.sqrt(np.abs(lc[0]))
    return amp[a1] * np.conj(amp[a2]) * template(phase, a1, a2)


class TestAntennaFactors:

    def test_noiseless_factors_are_recovered(self):
        sc = scene()

        got = antenna_factors(*sc.args)

        assert got.shape == (1, N_ANT) and got.dtype == np.complex128
        assert_factors(got, sc.c)

    def test_the_scale_and_the_gauge_are_fixed(self):
        got = antenna_factors(*scene().args)[0]

        np.testing.assert_allclose(np.mean(np.abs(got) ** 2), 1.0, rtol=1e-12)
        assert got.sum().real > 0
        assert abs(got.sum().imag) < 1e-12 * got.sum().real

    def test_each_source_is_solved_against_its_own_template(self):
        """Only the second source is in the data, under the second template."""
        sc = scene(n_src=2)
        vis = sc.vis - (sc.c[0, sc.a1] * np.conj(sc.c[0, sc.a2]))[:, None, None] * (
            template(sc.phase, sc.a1, sc.a2, 0) * sc.curves[0]
        )

        got = antenna_factors(vis, sc.phase, sc.a1, sc.a2)

        assert_factors(got[1:], sc.c[1:])

    def test_noisy_phases_are_within_five_sigma(self):
        """sigma_p = sigma / (|c_p| sqrt(sum_ft S^2 sum_{q != p} |c_q|^2))."""
        sigma, n_time = 1.0, 200
        sc = scene(n_time=n_time, noise=sigma)

        got = antenna_factors(*sc.args, noise=sigma)[0]

        power = np.abs(sc.c[0]) ** 2
        sigma_p = sigma / np.sqrt(power * np.sum(sc.curves**2) * (power.sum() - power))
        offset = got * np.conj(sc.c[0])
        error = np.angle(offset * np.conj(offset.sum()))
        assert np.all(np.abs(error) < 5.0 * sigma_p)

    def test_flagged_samples_do_not_bias_the_factors(self):
        """Baseline-dependent flags under a varying flux: only the round-0 fit is biased."""
        sc = scene()
        flags = np.zeros(sc.vis.shape, dtype=bool)
        flags[0] = True
        flags[5, 1, :] = flags[9, :, ::3] = flags[12, 0, 5:] = True
        vis = sc.vis.copy()
        vis[flags] = 1e6
        vis[0, 0, 0], vis[0, 0, 1] = np.nan, np.inf

        assert_factors(antenna_factors(vis, sc.phase, sc.a1, sc.a2, flags=flags), sc.c)
        round_0 = antenna_factors(vis, sc.phase, sc.a1, sc.a2, flags=flags, n_refine=0)
        assert not np.allclose(products(round_0), products(sc.c), atol=1e-3)

    @pytest.mark.parametrize("n_refine, atol", [(3, 0.1), (50, SOLVE_ATOL)])
    def test_the_seed_reproduces_what_each_baseline_saw(self, n_refine, atol):
        """Unit antennas, fluxes [1, 9]; 01 seen at t0 only, 02 at t1 only, 12 at both.

        The round-0 fit is off by 3 here; three rounds are most, not all, of the way.
        """
        a1, a2 = pairs(3)
        vis = np.ones((3, 1, 1)) * np.array([1.0, 9.0]) + 0j
        flags = np.zeros(vis.shape, dtype=bool)
        flags[0, 0, 1] = flags[1, 0, 0] = True

        got = seeded_vis(
            vis, np.zeros((1, 3, 1, 2)), a1, a2, flags=flags, n_refine=n_refine
        )

        np.testing.assert_allclose(got[~flags], vis[~flags], rtol=0, atol=atol)

    @pytest.mark.parametrize("n_refine", [0, 3])
    def test_the_fit_is_inverse_variance_least_squares(self, n_refine):
        """One noisy sample a baseline, one reversed and one repeated, against scipy."""
        from scipy.optimize import least_squares

        n_ant, rng = 5, np.random.default_rng(3)
        a1, a2 = pairs(n_ant)
        a1, a2 = np.append(a1, [3, 0]), np.append(a2, [1, 2])
        phase = phases(1, n_ant, 1, 1)
        c = factors(1, n_ant)[0]
        sigma = rng.uniform(0.2, 0.6, len(a1))
        seen = c[a1] * np.conj(c[a2]) + sigma * (
            rng.normal(size=len(a1)) + 1j * rng.normal(size=len(a1))
        )
        vis = seen[:, None, None] * template(phase, a1, a2)

        def residual(x):
            model = x[:n_ant] + 1j * x[n_ant:]
            r = (seen - model[a1] * np.conj(model[a2])) / sigma
            return np.concatenate([r.real, r.imag])

        x = least_squares(
            residual, np.concatenate([c.real, c.imag]), xtol=1e-15, ftol=1e-15, gtol=1e-15
        ).x
        best = x[:n_ant] + 1j * x[n_ant:]
        best = best / np.sqrt(np.mean(np.abs(best) ** 2))

        got = antenna_factors(vis, phase, a1, a2, noise=sigma, n_refine=n_refine)

        assert_factors(got, best[None])

    @pytest.mark.parametrize(
        "signs", [[1, -1], [1, 1, 1, 1, -1, -1, -1, -1]], ids=["one baseline", "balanced"]
    )
    def test_a_sign_pattern_is_not_a_trap(self, signs):
        """``V = -1`` on one baseline, and a +-1 pattern whose factors sum to zero."""
        signs = np.array(signs, dtype=float)
        a1, a2 = pairs(len(signs))
        vis = (signs[a1] * signs[a2])[:, None, None] + 0j

        got = seeded_vis(vis, np.zeros((1, len(signs), 1, 1)), a1, a2)

        np.testing.assert_allclose(got, vis, rtol=0, atol=SOLVE_ATOL)

    @pytest.mark.parametrize("graph", list(GRAPHS))
    def test_every_measured_baseline_is_reproduced_on_any_graph(self, graph):
        """Judged on the measured seeded visibilities, weighted, never on a phase
        between groups; the bridged pairs must also raise no warning of any kind."""
        c, baselines, noise = GRAPHS[graph]
        c = np.asarray(c, dtype=complex)
        a1, a2 = np.array(baselines).T
        vis = (c[a1] * np.conj(c[a2]))[:, None, None]
        root_w = np.ones(len(a1)) if noise is None else 1.0 / np.asarray(noise)

        with warnings.catch_warnings():
            if "bridge" in graph:
                warnings.simplefilter("error")
            got = seeded_vis(vis, np.zeros((1, len(c), 1, 1)), a1, a2, noise=noise)

        np.testing.assert_allclose(
            root_w * got[:, 0, 0], root_w * vis[:, 0, 0], rtol=0, atol=SOLVE_ATOL
        )

    def test_a_vanishing_sum_falls_back_to_the_largest_antenna(self):
        truth = np.array([[3.0, -1.0, -1.0, -1.0]]) * np.exp(0.7j) / np.sqrt(3.0)
        a1, a2 = pairs(4)
        vis = (truth[0, a1] * np.conj(truth[0, a2]))[:, None, None] * np.ones((1, 1, 2))

        got = antenna_factors(vis, np.zeros((1, 4, 1, 2)), a1, a2, tol=1e-12)

        assert_factors(got, truth)
        assert got[0, 0].real > 0 and abs(got[0, 0].imag) < 1e-12

    def test_one_very_bright_antenna_is_still_solved(self):
        """Amplitudes [1e4, 1, ..., 1]: each product right relative to itself, no warning."""
        rng = np.random.default_rng(1)
        truth = np.r_[1e4, np.ones(N_ANT - 1)] * np.exp(1j * rng.uniform(-np.pi, np.pi, N_ANT))
        a1, a2 = pairs(N_ANT)
        vis = (truth[a1] * np.conj(truth[a2]))[:, None, None]
        truth = truth / np.sqrt(np.mean(np.abs(truth) ** 2))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = antenna_factors(vis, np.zeros((1, N_ANT, 1, 1)), a1, a2)[0]

        np.testing.assert_allclose(
            got[a1] * np.conj(got[a2]), truth[a1] * np.conj(truth[a2]), rtol=1e-6
        )

    @pytest.mark.parametrize("scale, n_total", [(1e-8, N_ANT), (1e8, N_ANT), (1e-4, 256)])
    def test_neither_the_scale_nor_flagged_antennas_move_the_answer(self, scale, n_total):
        sc = scene(n_time=8)
        a1, a2 = pairs(n_total)
        inner = a2 < N_ANT
        vis = np.full((len(a1), N_FREQ, 8), np.nan, dtype=complex)
        vis[inner] = scale * sc.vis
        phase = np.zeros((1, n_total, N_FREQ, 8))
        phase[:, :N_ANT] = sc.phase
        flags = np.broadcast_to(~inner[:, None, None], vis.shape)

        got = antenna_factors(vis, phase, a1, a2, flags=flags, n_refine=0)

        assert_factors(got[:, :N_ANT], sc.c)
        assert np.all(got[:, N_ANT:] == 1.0)

    def test_running_out_of_sweeps_falls_back_out_loud(self):
        sc = scene(noise=1.0)

        with pytest.warns(RuntimeWarning, match="antenna_factors"):
            got = antenna_factors(*sc.args, n_iter=1)

        np.testing.assert_array_equal(got, np.ones((1, N_ANT)))

    @pytest.mark.parametrize("n_iter", [1000, 10000])
    def test_an_amplitude_runaway_falls_back_to_the_unit_template(self, n_iter):
        """Source 0 is well posed at t0, source 1 is the runaway at t1: one warning
        naming source 1, its seed the plain filter's, and source 0 as if alone."""
        a1, a2 = pairs(4)
        phase = np.concatenate([phases(1, 4, 1, 2), np.zeros((1, 4, 1, 2))])
        c = factors(1, 4)[0]
        good = c[a1] * np.conj(c[a2]) * template(phase, a1, a2)[:, 0, 0]
        vis = np.stack([good, RUNAWAY], axis=-1)[:, None, :]
        kwargs = dict(flags=np.isnan(vis), in_view=np.eye(2, dtype=bool))

        with pytest.warns(RuntimeWarning, match=r"antenna_factors[\s\S]*\b1\b") as record:
            got = antenna_factors(vis, phase, a1, a2, n_iter=n_iter, **kwargs)
        alone = antenna_factors(vis[:, :, :1], phase[:1, :, :, :1], a1, a2, n_iter=n_iter)
        seed, _ = matched_filter_light_curves(vis, phase, a1, a2, antenna_factors=got, **kwargs)
        plain, _ = matched_filter_light_curves(vis, phase, a1, a2, **kwargs)

        assert sum("antenna_factors" in str(w.message) for w in record) == 1
        np.testing.assert_array_equal(got[1], np.ones(4))
        np.testing.assert_allclose(seed[1], plain[1], rtol=1e-12)
        np.testing.assert_allclose(got[0], alone[0], rtol=0, atol=SOLVE_ATOL)

    def test_a_fit_lost_in_a_later_round_also_falls_back(self):
        """Round 0 is well posed; its profile clips t0 away and leaves the runaway at t1."""
        a1, a2 = pairs(4)
        vis = np.stack([[np.nan, -0.5, -0.5, -0.5, -0.5, 0.8], RUNAWAY], axis=-1)[:, None, :]
        args = (vis + 0j, np.zeros((1, 4, 1, 2)), a1, a2)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            round_0 = antenna_factors(*args, flags=np.isnan(vis), n_refine=0)
        with pytest.warns(RuntimeWarning, match="antenna_factors"):
            got = antenna_factors(*args, flags=np.isnan(vis))

        assert not np.allclose(round_0, 1.0, atol=0.1)
        np.testing.assert_array_equal(got, np.ones((1, 4)))

    @pytest.mark.parametrize("truth", [[2, -1], [1, 2, 3, 1]], ids=["one baseline", "two by two"])
    def test_a_bipartite_group_is_split_evenly(self, truth):
        """The free amplitude split comes back balanced, and without a warning."""
        truth = np.array(truth, dtype=complex)
        half = len(truth) // 2
        a1, a2 = (x.ravel() for x in np.indices((half, half)))
        a2 = a2 + half
        vis = (truth[a1] * np.conj(truth[a2]))[:, None, None]

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = antenna_factors(vis, np.zeros((1, len(truth), 1, 1)), a1, a2)[0]

        power = np.abs(got) ** 2
        np.testing.assert_allclose(power[:half].mean(), power[half:].mean(), rtol=SOLVE_ATOL)

    def test_only_the_times_in_view_are_summed(self):
        sc = scene()
        in_view = np.zeros((1, N_TIME), dtype=bool)
        in_view[0, : N_TIME // 2] = True
        vis = sc.vis.copy()
        vis[:, :, N_TIME // 2:] = 1e6

        assert_factors(antenna_factors(vis, sc.phase, sc.a1, sc.a2, in_view=in_view), sc.c)

    def test_an_unconstrained_antenna_is_exactly_one(self):
        """The scale is then set over the constrained antennas only."""
        sc = scene()
        flags = np.zeros(sc.vis.shape, dtype=bool)
        flags[(sc.a1 == 2) | (sc.a2 == 2)] = True
        rest = np.arange(N_ANT) != 2

        got = antenna_factors(*sc.args, flags=flags)

        assert got[0, 2] == 1.0
        truth = sc.c[:, rest] / np.sqrt(np.mean(np.abs(sc.c[:, rest]) ** 2))
        assert_factors(got[:, rest], truth)

    @pytest.mark.parametrize("how", ["never in view", "all flagged"])
    def test_a_source_with_no_weight_is_all_ones(self, how):
        sc = scene(n_src=2)
        in_view = np.ones((2, N_TIME), dtype=bool)
        in_view[1] = how != "never in view"
        flags = np.full(sc.vis.shape, how == "all flagged")

        got = antenna_factors(*sc.args, flags=flags, in_view=in_view)

        np.testing.assert_array_equal(got[1], np.ones(N_ANT))

    def test_autocorrelations_are_never_used(self):
        sc = scene(autos=True)
        vis = sc.vis.copy()
        vis[sc.a1 == sc.a2] = 1e6

        assert_factors(antenna_factors(vis, sc.phase, sc.a1, sc.a2), sc.c)
        with pytest.raises(TypeError):
            antenna_factors(vis, sc.phase, sc.a1, sc.a2, exclude_autos=False)

    @pytest.mark.parametrize("max_mem_gb", [1e-9, 1e-7])
    def test_the_memory_block_does_not_change_the_answer(self, max_mem_gb):
        sc = scene(n_src=2)
        noise = np.linspace(0.4, 1.6, len(sc.a1))

        got = antenna_factors(*sc.args, noise=noise, max_mem_gb=max_mem_gb)
        whole = antenna_factors(*sc.args, noise=noise, max_mem_gb=1e3)

        np.testing.assert_allclose(got, whole, rtol=0, atol=SOLVE_ATOL)


class TestFactoredFilter:

    def test_scattered_phases_starve_the_unit_template(self, exact_rtol):
        """The unit template under-reads the flux; the true factors recover it."""
        sc = scene()

        unit, _ = matched_filter_light_curves(*sc.args)
        factored, _ = matched_filter_light_curves(*sc.args, antenna_factors=sc.c)

        assert np.all(np.abs(unit) < 0.5 * sc.curves)
        np.testing.assert_allclose(factored, sc.curves, rtol=exact_rtol)

    def test_unit_factors_are_the_plain_filter(self, exact_rtol):
        sc = scene(n_src=2)
        noise = np.linspace(0.4, 1.6, len(sc.a1))

        got = matched_filter_light_curves(
            *sc.args, noise=noise, antenna_factors=np.ones((2, N_ANT), dtype=complex)
        )
        plain = matched_filter_light_curves(*sc.args, noise=noise)

        for a, b in zip(got, plain):
            np.testing.assert_allclose(a, b, rtol=exact_rtol, atol=exact_rtol)

    def test_the_error_carries_each_source_s_factors(self, exact_rtol):
        sc = scene(n_src=2)
        noise = np.linspace(0.4, 1.6, len(sc.a1))

        _, err = matched_filter_light_curves(*sc.args, noise=noise, antenna_factors=sc.c)

        gain = np.abs(sc.c[:, sc.a1]) ** 2 * np.abs(sc.c[:, sc.a2]) ** 2
        expected = 1.0 / np.sqrt(np.sum(gain / noise**2, axis=1))
        np.testing.assert_allclose(
            err, np.broadcast_to(expected[:, None, None], err.shape), rtol=exact_rtol
        )

    def test_a_wrong_shape_is_refused(self):
        sc = scene()

        with pytest.raises(ValueError):
            matched_filter_light_curves(
                *sc.args, antenna_factors=np.ones((1, N_ANT + 1), dtype=complex)
            )

    def test_the_seed_does_not_depend_on_the_factor_scale(self, exact_rtol):
        """``c_p sqrt(|S_hat|)`` is what is seeded, and it is scale-free."""
        sc = scene()

        def seed(c):
            lc, _ = matched_filter_light_curves(*sc.args, antenna_factors=c)
            return c[:, :, None, None] * np.sqrt(np.abs(lc))[:, None]

        np.testing.assert_allclose(seed(1.7 * sc.c), seed(sc.c), rtol=exact_rtol)


class TestFromConfig:

    @pytest.fixture
    def factored(self):
        """A flagged config over scattered-phase data, filtered with its own factors."""
        config = make_tab_config()
        a1, a2 = config.a1, config.a2
        phase = rfi_phase_from_records(
            config.orbit_records[:2], config.ants_itrf, config.times_jd,
            config.phase_centre, config.freqs,
        )
        c = factors(1, 5)[0]
        vis = (c[a1] * np.conj(c[a2]))[:, None, None] * template(phase, a1, a2) * source()
        config.flags[0] = config.flags[3, 1, :] = True
        result = light_curves_from_config(config, vis=vis, antenna_factors=True)

        return SimpleNamespace(
            result=result, args=(vis, phase, a1, a2),
            kwargs=dict(noise=config.noise, flags=config.flags),
        )

    def test_the_factors_reach_the_filter(self, factored):
        """The driver's curves are the hand-built factored ones, real sources only."""
        c = antenna_factors(*factored.args, **factored.kwargs)
        lc, err = matched_filter_light_curves(
            *factored.args, antenna_factors=c, **factored.kwargs
        )

        assert c.shape == (2, 5)
        for key, expected in [("antenna_factors", c), ("light_curves", lc), ("error", err)]:
            np.testing.assert_allclose(factored.result[key], expected, rtol=1e-9)

    def test_a_fitted_template_reports_no_significance(self, factored):
        assert "z" not in factored.result

    def test_the_result_is_unchanged_otherwise(self):
        assert "antenna_factors" not in light_curves_from_config(make_tab_config())


class TestComponentSeeding:

    @pytest.fixture
    def estimate(self, monkeypatch):
        """A stubbed estimator: curves always, factors only when asked for."""
        import tabascal.rfi_estimate as mod

        result = sig.TestMatchedFilterSeeding._estimate()
        result["light_curves"][0, 0, 0] = np.nan
        c = factors(sig.N_RFI_REAL, sig.N_ANT)

        def stub(config, antenna_factors=False, **kwargs):
            return {**result, "antenna_factors": c} if antenna_factors else result

        monkeypatch.setattr(mod, "light_curves_from_config", stub)

        return SimpleNamespace(curves=result["light_curves"], factors=c)

    def test_each_antenna_starts_at_its_own_factor(self, estimate, exact_rtol):
        """``rfi_A = c sqrt(|S|)`` through the component's own latent map, dummies dark."""
        comp = sig.setup_component(ComplexRFIVarAntFine, init=INIT)

        flux = np.nan_to_num(np.abs(estimate.curves), nan=0.0, posinf=0.0, neginf=0.0)
        rfi_A = estimate.factors[:, :, None, None] * np.sqrt(flux)[:, None]
        expected = np.asarray(vmap(vmap(comp.signal_to_latent))(jnp.asarray(rfi_A)))
        got = np.asarray(comp.init_rfi_k)

        assert got.shape[0] == sig.N_RFI and np.all(got[sig.N_RFI_REAL:] == 0)
        np.testing.assert_allclose(
            got[: sig.N_RFI_REAL], expected,
            rtol=exact_rtol, atol=np.abs(expected).max() * exact_rtol,
        )

    @pytest.mark.parametrize(
        "cls, kwargs, named",
        [(ComplexRFIVarAntFine, {"signal_type": "real"}, "signal_type"),
         (ComplexRFIConstAntFine, {}, INIT)],
    )
    def test_a_model_that_cannot_hold_the_factors_refuses(
        self, cls, kwargs, named, estimate
    ):
        with pytest.raises(Exception) as err:
            sig.setup_component(cls, init=INIT, **kwargs)

        assert INIT in str(err.value) and named in str(err.value)

    def test_the_schema_takes_it_for_init_only(self):
        assert RFIGPConfig(init=INIT).init == INIT
        with pytest.raises(ValueError, match="mean"):
            RFIGPConfig(mean=INIT)
