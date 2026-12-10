"""``init: linear-solve`` against dense solves of the same linear-Gaussian problems."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ri_kernels.jax_api import RFIAnalyticVisOp

from tabascal.components.rfi_vis import AnalyticVis
from tabascal.components.trajectory import FixedOrbit
from tabascal.linear_init import Kernel, intensity, prior_sqrt, sky_modes

from .components.test_analytic_route import _build_comp, make_config

N_ANT, N_RFI, N_FREQ, N_TIME, N_K = 4, 2, 2, 6, 9


@pytest.fixture(autouse=True)
def double():
    with jax.enable_x64(True):
        yield


@pytest.fixture
def problem():
    """Data, flags, noise and a sky prior on the analytic-route mock's baselines."""
    rng = np.random.default_rng(0)
    n_bl = N_ANT * (N_ANT - 1) // 2
    cplx = lambda *shape: rng.normal(size=shape) + 1j * rng.normal(size=shape)
    E1 = np.exp(2j * np.pi * rng.uniform(size=(N_K, N_TIME)))
    e0 = np.exp(2j * np.pi * rng.uniform(size=N_FREQ))
    flags = rng.uniform(size=(n_bl, N_FREQ, N_TIME)) < 0.2
    flags[0, :, 2] = True  # a time with no data on one baseline
    return dict(
        resid=cplx(n_bl, N_FREQ, N_TIME), flags=flags,
        noise=rng.uniform(0.5, 2.0, size=(n_bl, N_FREQ, N_TIME)),
        sigma2=rng.uniform(0.1, 3.0, size=(n_bl, N_K)), e0=e0, E1=E1,
    )


def sky_design(p, b):
    """Baseline ``b``'s visibilities as a matrix on its unit-prior latents."""
    A = np.kron(p["e0"][:, None], p["E1"].T * np.sqrt(p["sigma2"][b]))
    w = np.where(p["flags"][b], 0.0, 1.0 / p["noise"][b] ** 2).ravel()
    return A, w


def test_sky_modes_are_the_dense_map(problem):
    p = problem
    modes = np.asarray(sky_modes(*(jnp.asarray(p[k]) for k in ("resid", "flags", "noise", "sigma2", "e0", "E1"))))
    for b in range(len(modes)):
        A, w = sky_design(p, b)
        z = np.linalg.solve(A.conj().T @ (w[:, None] * A) + np.eye(N_K), A.conj().T @ (w * p["resid"][b].ravel()))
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
    Bf = prior_sqrt(N_FREQ, 1e6, 2e6, 3)
    Bt = prior_sqrt(N_TIME, 8.0, 20.0, 3)
    amp = 5.0

    S = intensity(p["resid"], p["flags"], p["noise"], p["sigma2"], jnp.asarray(p["e0"]), jnp.asarray(p["E1"]),
                  kernel, Bf, Bt, amp, block=4)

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
    A = np.zeros((n_bl * n_cell, n_bl * N_K), complex)
    for b, (A_b, _) in enumerate(designs):
        A[b * n_cell:(b + 1) * n_cell, b * N_K:(b + 1) * N_K] = A_b
    J = np.hstack([T @ B, A])
    w = np.concatenate([w_b for _, w_b in designs])
    x = np.linalg.solve(J.conj().T @ (w[:, None] * J) + np.eye(J.shape[1]), J.conj().T @ (w * p["resid"].ravel()))
    expected = (B @ x[:B.shape[1]]).reshape(N_RFI, N_FREQ, N_TIME)

    assert np.abs(expected).max() > 1e-3
    np.testing.assert_allclose(S, expected, rtol=1e-7, atol=1e-10 * np.abs(expected).max())
