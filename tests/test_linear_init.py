"""``init: linear-solve`` against dense solves of the same linear-Gaussian problems."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ri_kernels.jax_api import RFIAnalyticVisOp

from tabascal.components.ast_vis import GPVisAst
from tabascal.components.gains import UnitaryGains
from tabascal.components.rfi_vis import AnalyticVis
from tabascal.components.trajectory import FixedOrbit
from tabascal.linear_init import Kernel, apply_linear_init, intensity, prior_sqrt, sky_lags, sky_modes

from .components.test_analytic_route import _build_comp, make_config

N_ANT, N_RFI, N_FREQ, N_TIME, N_K = 4, 2, 2, 6, 9


@pytest.fixture
def double():
    with jax.enable_x64(True):
        yield


@pytest.fixture(
    params=[(N_K, 1.0, False), (3, 1e-4, False), (N_K, 1.0, True)],
    ids=["more-modes-than-times", "fewer-modes-high-snr", "stationary-sky"],
)
def problem(request, double):
    """Data, flags, noise and a sky prior on the analytic-route mock's baselines."""
    N_K, noise_scale, stationary = request.param
    rng = np.random.default_rng(0)
    n_bl = N_ANT * (N_ANT - 1) // 2
    cplx = lambda *shape: rng.normal(size=shape) + 1j * rng.normal(size=shape)
    E1 = np.exp(2j * np.pi * rng.uniform(size=(N_K, N_TIME)))
    if stationary:  # one exponential per mode, as the sky's own transform gives
        E1 = 0.7 * np.exp(2j * np.pi * rng.uniform(size=(N_K, 1)) * np.arange(N_TIME))
    lags = sky_lags(E1)
    assert (lags is not None) == stationary
    e0 = np.exp(2j * np.pi * rng.uniform(size=N_FREQ))
    flags = rng.uniform(size=(n_bl, N_FREQ, N_TIME)) < 0.2
    flags[0, :, 2] = True  # a time with no data on one baseline
    return dict(
        resid=cplx(n_bl, N_FREQ, N_TIME), flags=flags,
        noise=noise_scale * rng.uniform(0.5, 2.0, size=(n_bl, N_FREQ, N_TIME)),
        sigma2=rng.uniform(0.1, 3.0, size=(n_bl, N_K)), e0=e0, E1=E1, lags=lags,
    )


def sky_design(p, b):
    """Baseline ``b``'s visibilities as a matrix on its unit-prior latents."""
    A = np.kron(p["e0"][:, None], p["E1"].T * np.sqrt(p["sigma2"][b]))
    w = np.where(p["flags"][b], 0.0, 1.0 / p["noise"][b] ** 2).ravel()
    return A, w


def test_sky_modes_are_the_dense_map(problem):
    p = problem
    modes = np.asarray(sky_modes(*(jnp.asarray(p[k]) for k in ("resid", "flags", "noise", "sigma2", "e0", "E1")), p["lags"]))
    for b in range(len(modes)):
        A, w = sky_design(p, b)
        z = np.linalg.solve(A.conj().T @ (w[:, None] * A) + np.eye(A.shape[1]), A.conj().T @ (w * p["resid"][b].ravel()))
        np.testing.assert_allclose(modes[b], np.sqrt(p["sigma2"][b]) * z, rtol=1e-9, atol=1e-12)


def test_intensity_is_the_dense_joint_map(problem):
    p = problem
    mask = np.ones((N_RFI, N_TIME), bool)
    mask[1, :2] = False
    cfg = make_config(n_ant=N_ANT, n_rfi=N_RFI, n_freq=N_FREQ, n_time=N_TIME, rfi_mask=mask)
    traj, av = _build_comp(FixedOrbit, cfg), _build_comp(AnalyticVis, cfg)
    traj.setup(cfg)
    av.setup(cfg)
    consts = traj.build_constants()
    f64 = lambda x: jnp.asarray(np.asarray(x), jnp.float64)
    tables = (f64(av.w_freq), jnp.asarray(av.start_freq, jnp.int32), f64(av.g_time),
              jnp.asarray(av.start_time, jnp.int32), f64(av.dnu_mhz), f64(av.int_time), f64(av.freq_mhz))
    kernel = Kernel(RFIAnalyticVisOp, N_ANT, cfg.a1, cfg.a2, f64(consts["rfi_phase"]),
                    f64(consts["rfi_delay_poly_us"]), tables, av.options, jnp.asarray(mask))
    # The template against the kernel's own form, 4 H(x, y) = sum_n i^n H(x + i^n y, x + i^n y).
    rng = np.random.default_rng(1)
    S0 = rng.normal(size=(N_FREQ, N_TIME)) + 1j * rng.normal(size=(N_FREQ, N_TIME))
    op = RFIAnalyticVisOp(N_ANT, cfg.a1, cfg.a2)
    F = lambda A: op.eval(jnp.broadcast_to(A, (N_ANT, 1, N_FREQ, N_TIME)), kernel.phase[:N_ANT, :1],
                          kernel.delay[:N_ANT, :1], *tables, **av.options)
    np.testing.assert_allclose(kernel.template(slice(None), S0, 0),
                               0.25 * sum(1j**n * F(jnp.asarray(S0) + 1j**n) for n in range(4)), rtol=1e-12)
    Bf = prior_sqrt(N_FREQ, 1e6, 2e6, 3)
    Bt = prior_sqrt(N_TIME, 8.0, 20.0, 3)
    amp = 5.0

    S = intensity(p["resid"], p["flags"], p["noise"], p["sigma2"], jnp.asarray(p["e0"]), jnp.asarray(p["E1"]),
                  kernel, Bf, Bt, amp, block=4, lags=p["lags"])

    # The same problem with every unknown kept: T from one unit intensity at a time.
    n_bl, n_cell = len(p["resid"]), N_FREQ * N_TIME
    T = np.zeros((n_bl * n_cell, N_RFI * n_cell), complex)
    for s in range(N_RFI):
        for cell in range(n_cell):
            unit = np.zeros(n_cell)
            unit[cell] = 1.0
            T[:, s * n_cell + cell] = np.asarray(kernel.template(slice(None), unit.reshape(N_FREQ, N_TIME), s)).ravel()
    B = np.kron(np.eye(N_RFI), np.kron(Bf, Bt)) * amp / np.sqrt(2)
    designs = [sky_design(p, b) for b in range(n_bl)]
    n_k = len(p["E1"])
    A = np.zeros((n_bl * n_cell, n_bl * n_k), complex)
    for b, (A_b, _) in enumerate(designs):
        A[b * n_cell:(b + 1) * n_cell, b * n_k:(b + 1) * n_k] = A_b
    J = np.hstack([T @ B, A])
    w = np.concatenate([w_b for _, w_b in designs])
    x = np.linalg.solve(J.conj().T @ (w[:, None] * J) + np.eye(J.shape[1]), J.conj().T @ (w * p["resid"].ravel()))
    expected = (B @ x[:B.shape[1]]).reshape(N_RFI, N_FREQ, N_TIME)

    assert np.abs(expected).max() > 1e-3
    # Both sides are normal equations in the weights, so far above the noise
    # they share digits only to the weights' range.
    rtol = 1e-7 if p["noise"].max() > 0.1 else 1e-4
    np.testing.assert_allclose(S, expected, rtol=rtol, atol=rtol * 1e-3 * np.abs(expected).max())


class OtherSky:
    """A fixed sky component beside the GP: adds ``vis`` to ``vis_ast``."""

    output_shapes, init_params_base, state_outputs, prefix = {"vis_ast": ()}, {}, {}, "_c/OtherSky"

    def __init__(self, vis):
        self.vis = vis

    def build_constants(self):
        return {}

    def build_forward(self):
        return lambda params, state, constants: {**state, "vis_ast": state["vis_ast"] + self.vis}


def test_the_sky_start_is_solved_on_what_the_other_components_leave(monkeypatch):
    n_ant, n_freq, n_time = 3, 4, 12
    a1, a2 = np.triu_indices(n_ant, 1)
    rng = np.random.default_rng(2)
    fixed = jnp.asarray(rng.normal(size=(len(a1), n_freq, n_time)) + 7.0, dtype=complex)
    tab_config = SimpleNamespace(
        n_time=n_time, n_bl=len(a1), n_freq=n_freq, int_time=2.0, chan_width=3e4, dish_d=10.0,
        uvw=jnp.asarray(rng.normal(scale=300.0, size=(n_time, len(a1), 3))), phase_centre={"dec": -30.0},
        freqs=1.5e8 + 3e4 * np.arange(n_freq), times=2.0 * np.arange(n_time), seed=0,
        vis_obs=fixed + 1000.0, noise=0.01, flags=np.zeros(fixed.shape, bool),
    )
    ast = GPVisAst({"init": "linear-solve", "std_jy": 1000.0, "corr_freq_hz": 1e9, "time_pad_factor": 1.0})
    ast.setup(tab_config)
    components = [OtherSky(fixed), ast, UnitaryGains()]

    apply_linear_init(tab_config, components)

    assert ast.init_ast_k.dtype == ast.mu_ast_k.dtype
    start = ast.build_forward()(
        {k: jnp.asarray(v) for k, v in ast.init_params_base.items()},
        {"vis_ast": jnp.zeros(fixed.shape, complex)},
        {f"{ast.prefix}/{k}": v for k, v in ast.build_constants().items()},
    )["vis_ast"]
    # A constant 1000 Jy at this signal-to-noise is recovered to the prior's pull, 1e-10.
    np.testing.assert_allclose(np.asarray(start), 1000.0, rtol=1e-4 if start.dtype == np.complex64 else 1e-8)

    monkeypatch.setattr(jax, "process_count", lambda: 2)
    with pytest.raises(ValueError, match="single process"):
        apply_linear_init(tab_config, components)
