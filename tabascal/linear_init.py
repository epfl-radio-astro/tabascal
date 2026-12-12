"""``init: linear-solve``: closed-form starts for the sky and the RFI signal.

With unit gains and Gaussian noise the model is linear in the sky's Fourier
modes, so their MAP given everything else is one small solve per baseline.
With a single delay mode the sky of baseline ``b`` is ``e0[c] f_b(t)``, its
channels collapse onto the time axis, and

    f = Q b,   Q = (K^-1 + W)^-1,   K = E1^T diag(sigma^2) conj(E1)

with ``W_t = sum_c w[c, t]``, ``b_t = sum_c w[c, t] conj(e0[c]) r[c, t]``,
``w = unflagged / noise^2`` and ``r`` the data less the prior mean and the RFI.
That is ``GPVisAst.init: linear-solve``: the sky given the other components'
initial visibilities. With fewer modes than times the modes' own normal
equations are solved instead, to the same answer.

``rfi_signal.init: linear-solve`` fits the RFI first, with the sky integrated
out. The RFI visibility is ``H(A_p, A_q)``, sesquilinear in the two antennas'
signals; replacing it by ``T S = H(S, 1)`` -- one complex intensity ``S`` per
source, common to every antenna, interpolated across each cell by the
kernel's own stencil -- makes the model linear in ``S`` as well. Eliminating
the sky per baseline (``P = N^-1 - N^-1 e0 Q e0^H N^-1``) leaves one dense
system for the intensities,

    (B^H T^H P T B + I) u = B^H T^H P d,   S = B u,

with ``B`` the square root of the signal's own power-spectrum prior. ``T``
comes from the kernel with every antenna given twice, once holding ``S`` and
once holding one, probed once per stencil slot. The start is the light curve
``max(Re S, 0)``, seeded as ``est`` and ``matched-filter`` seed theirs. A
physical intensity is real, so an imaginary part well above zero says the
orbit's template does not match the data; it is printed per source.

Everything here runs in double precision whatever the run's own.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from tabascal.fft_gp import knee_from_corr_scale, latent_to_signal_dft_init, pow_spec
from tabascal.noise import broadcast_to_vis

LINEAR = "linear-solve"

#: What one block of baselines may hold in its largest array, in bytes.
_BLOCK_BYTES = 256 * 1024**2
#: The intensity system is dense in this many unknowns squared.
_MAX_UNKNOWNS = 4096
#: Frequency modes of the intensity prior below this fraction of the first are dropped.
_FREQ_CUT = 1e-6


def _blocks(n, size):
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


def _collapse(w, e0, x):
    return (w * jnp.conj(e0)[None, :, None] * x).sum(1)


def sky_lags(E1):
    """``c[k, lag] = E1[k, t + lag] conj(E1[k, t])`` where that holds at every ``t``, else ``None``.

    The sky's modes are then stationary in time, so each baseline's covariance
    is read off one row, ``K[t, u] = (sigma^2 c)[t - u]``, where the product
    over the modes costs the time axis squared for each of them.
    """
    E1 = np.asarray(E1)
    # A mode is stationary when it is one exponential: a fixed step from each
    # time to the next, of unit size.
    step = E1[:, 1:] * np.conj(E1[:, :-1])
    top = np.abs(E1).max()
    if not (np.allclose(step, step[:, :1], rtol=0, atol=1e-12 * top**2)
            and np.allclose(np.abs(E1), np.abs(E1[:, :1]), rtol=0, atol=1e-12 * top)):
        return None
    return jnp.asarray(E1 * np.conj(E1[:, :1]))


def _sky_K(sigma2, E1, lags):
    """Each baseline's sky covariance on the time axis, ``E1^T sigma^2 conj(E1)``."""
    if lags is None:
        return (E1.T[None] * sigma2[:, None, :]) @ jnp.conj(E1)
    n_t = E1.shape[1]
    lag = jnp.arange(n_t)[:, None] - jnp.arange(n_t)[None, :]
    row = (sigma2 @ lags)[:, jnp.abs(lag)]
    return jnp.where(lag >= 0, row, jnp.conj(row))


def _sky_Q(w, sigma2, E1, lags):
    """``(K^-1 + W)^-1`` of each baseline, as ``(I + K W)^-1 K``."""
    K = _sky_K(sigma2, E1, lags)
    return jnp.linalg.solve(jnp.eye(K.shape[-1])[None] + K * w.sum(1)[:, None, :], K)


@jax.jit
def sky_modes(resid, flags, noise, sigma2, e0, E1, lags=None):
    """MAP sky modes about the prior mean, ``(n_bl, n_k_time)``, given ``resid``.

    Solved in whichever of the two spaces is smaller: the modes' own normal
    equations, or the time axis (``modes = sigma^2 conj(E1) alpha``,
    ``(I + W K) alpha = b``). Neither forms a difference of large terms, so a
    sky far above the noise keeps its digits. ``lags`` is :func:`sky_lags`.
    """
    w = jnp.where(flags, 0.0, 1.0 / noise**2)
    W = w.sum(1)
    b = _collapse(w, e0, jnp.where(flags, 0.0, resid))
    n_k, n_t = E1.shape
    if n_k <= n_t:
        sigma = jnp.sqrt(sigma2)
        N = (jnp.conj(E1)[None] * W[:, None, :]) @ E1.T
        N = sigma[:, :, None] * N * sigma[:, None, :] + jnp.eye(n_k)[None]
        return sigma * jnp.linalg.solve(N, (sigma * (b @ jnp.conj(E1).T))[..., None])[..., 0]
    K = _sky_K(sigma2, E1, lags)
    alpha = jnp.linalg.solve(jnp.eye(n_t)[None] + W[:, :, None] * K, b[..., None])[..., 0]
    return sigma2 * (alpha @ jnp.conj(E1).T)


def _sky_bytes(n_t, n_k, stationary):
    """What :func:`sky_modes` holds per baseline: the system, its factor and the
    product over the modes that a stationary sky does without."""
    return 16 * (3 * min(n_t, n_k) ** 2 + (0 if stationary and n_t < n_k else n_t * n_k))


class Kernel:
    """The analytic kernel's intensity template, on any slice of the baselines.

    The kernel takes one amplitude per antenna and forms ``A_p conj(A_q)``; the
    template wants ``S`` in that product's place. So every antenna is given
    twice, once holding ``S`` and once holding one, and each baseline runs from
    the first copy to the second: one evaluation is then ``H(S, 1)``.
    """

    def __init__(self, op_cls, n_ant, a1, a2, phase, delay, tables, options, mask=None):
        self.op_cls, self.n_ant, self.a1, self.a2 = op_cls, n_ant, np.asarray(a1), np.asarray(a2)
        # (n_ant, n_rfi, ...): the kernel wants the antenna axis first.
        twice = lambda x: jnp.concatenate([jnp.swapaxes(x, 0, 1)] * 2)
        self.phase, self.delay = twice(phase), twice(delay)
        self.tables, self.options, self.mask = tables, options, mask
        self.n_s, _, self.n_f, self.n_t = phase.shape
        start = np.asarray(tables[3])
        self.width = int(np.asarray(tables[2]).shape[1])
        #: slot[t, r]: the cell of time ``t``'s stencil that is ``r`` modulo its width.
        self.slot = start[:, None] + (np.arange(self.width)[None, :] - start[:, None]) % self.width

    def op(self, bl):
        return self.op_cls(2 * self.n_ant, self.a1[bl], self.a2[bl] + self.n_ant)

    def template(self, bl, S, s, op=None):
        """``H(S, 1)`` of source ``s`` on baselines ``bl``; ``S`` is ``(n_f, n_t)``."""
        op = self.op(bl) if op is None else op
        sl = slice(s, s + 1)
        shape = (self.n_ant, 1, self.n_f, self.n_t)
        S = jnp.asarray(S, dtype=complex)
        A = jnp.concatenate([jnp.broadcast_to(S, shape), jnp.ones(shape, S.dtype)])
        out = op.eval(A, self.phase[:, sl], self.delay[:, sl], *self.tables, **self.options)
        return out if self.mask is None else jnp.where(self.mask[s][None, None, :], out, 0.0)

    def coefficients(self, bl):
        """``C[bl, c, t, s, r]``: the weight of ``S[s, c, slot[t, r]]`` in cell ``(c, t)``."""
        op, probes = self.op(bl), []
        for s in range(self.n_s):
            for r in range(self.width):
                probe = np.zeros((self.n_f, self.n_t))
                probe[:, np.arange(self.n_t) % self.width == r] = 1.0
                probes.append(self.template(bl, probe, s, op))
        return jnp.stack(probes, -1).reshape(-1, self.n_f, self.n_t, self.n_s, self.width)


def prior_sqrt(n, dx, corr, gamma, cut=0.0):
    """Columns ``B``, leading first, with ``B B^T`` the unit-diagonal covariance of
    the signal's power spectrum on an axis padded to twice its length."""
    k = np.fft.fftfreq(2 * n, dx)
    pk = np.asarray(pow_spec(jnp.asarray(k), 1.0, float(knee_from_corr_scale(corr)), gamma))
    cov = np.real(np.fft.ifft(pk))
    idx = np.arange(n)
    lam, V = np.linalg.eigh(cov[(idx[:, None] - idx[None, :]) % (2 * n)] / cov[0])
    keep = lam > max(cut, 1e-13) * lam.max()
    return (V[:, keep] * np.sqrt(lam[keep]))[:, ::-1]


def intensity(resid, flags, noise, sigma2, e0, E1, kernel, Bf, Bt, amp, block, lags=None):
    """The complex intensity ``(n_s, n_f, n_t)`` with the sky integrated out."""
    n_bl, n_f, n_t = resid.shape
    n_s, m_f = kernel.n_s, Bf.shape[1]
    n_a = n_s * kernel.width
    # Unknowns v[s, m, j]; a template slot (t, a = (s, r), m) feeds v[s, m, slot[t, r]].
    s_of_a, r_of_a = np.divmod(np.arange(n_a), kernel.width)
    row = (s_of_a[None, :, None] * m_f + np.arange(m_f)[None, None, :]) * n_t + kernel.slot[:, r_of_a][:, :, None]
    n_v = n_s * m_f * n_t
    col, Bf_j = jnp.asarray(row.ravel()), jnp.asarray(Bf)

    rows = jnp.asarray(row.reshape(n_t, -1))

    @partial(jax.jit, donate_argnums=(0, 1))
    def accumulate(gv, M, resid_b, flags_b, noise_b, sigma2_b, C):
        w = jnp.where(flags_b, 0.0, 1.0 / noise_b**2)
        Q = _sky_Q(w, sigma2_b, E1, lags)
        d = jnp.where(flags_b, 0.0, resid_b)
        sky = jnp.einsum("btu,bu->bt", Q, _collapse(w, e0, d))
        rw = w * (d - e0[None, :, None] * sky[:, None, :])
        Ca = C.reshape(C.shape[:3] + (n_a,))
        g = jnp.einsum("cta,cm->tam", (jnp.conj(Ca) * rw[..., None]).sum(0), Bf_j)
        X = jnp.moveaxis(Ca * jnp.sqrt(w)[..., None], 0, 2)
        D1 = jnp.einsum("ctad,cm,cn->tamdn", jnp.conj(jnp.swapaxes(X, -1, -2)) @ X, Bf_j, Bf_j)
        D1 = D1.reshape(n_t, rows.shape[1], rows.shape[1])
        # The sky's share, G^H Q G with G the collapsed template, one cell time
        # at a time and scattered onto the unknowns as it is formed: what is
        # carried is the system itself, never a copy per stencil cell.
        G = jnp.einsum("bcta,cm->btam", (w * jnp.conj(e0)[None, :, None])[..., None] * Ca, Bf_j)
        G = G.reshape(G.shape[0], n_t, -1)

        def at_time(M, t):
            cols = jnp.conj(G[:, t]).T @ (Q[:, t, :, None] * G).reshape(G.shape[0], -1)
            cols = jnp.zeros((cols.shape[0], n_v), cols.dtype).at[:, col].add(cols)
            cols = cols.at[:, rows[t]].add(-D1[t])
            return M.at[rows[t]].add(-cols), None

        return gv.at[rows].add(g.reshape(rows.shape)), lax.scan(at_time, M, jnp.arange(n_t))[0]

    gv, M = jnp.zeros(n_v, complex), jnp.zeros((n_v, n_v), complex)
    for bl in _blocks(n_bl, block):
        gv, M = accumulate(
            gv, M, *(jnp.asarray(x[bl]) for x in (resid, flags, noise, sigma2)), kernel.coefficients(bl)
        )
    gv, M = np.asarray(gv), np.asarray(M)

    # v[s, m, :] = (amp / sqrt 2) Bt u[s, m, :], u a unit complex normal in each part.
    Bv = np.kron(np.eye(n_s * m_f), Bt) * (amp / np.sqrt(2))
    Mu = Bv.T @ M @ Bv
    Mu = 0.5 * (Mu + Mu.conj().T) + np.eye(Bv.shape[1])
    v = Bv @ np.linalg.solve(Mu, Bv.T @ gv)
    return np.einsum("cm,smj->scj", Bf, v.reshape(n_s, m_f, n_t))


# ---- reading the pieces off a model's components ---------------------------


def _named(components, name):
    return [c for c in components if any(k.__name__ == name for k in type(c).__mro__)]


def _wants(comp):
    return getattr(getattr(comp, "config", None), "init", None) == LINEAR


def _sky(tab_config, components):
    """The sky component and its prior in double, or the reason it cannot be solved."""
    asts = _named(components, "GPVisAst")
    if len(asts) != 1:
        raise ValueError(f"init: {LINEAR} needs exactly one ast_vis.GPVisAst; found {len(asts)}.")
    ast = asts[0]
    if ast.n_k_freq_ast != 1:
        raise ValueError(
            f"init: {LINEAR} needs a sky with one delay mode; GPVisAst keeps "
            f"{ast.n_k_freq_ast}. A corr_freq_hz near the observed bandwidth gives one."
        )
    others = [type(c).__name__ for c in components
              if "vis_obs" in c.output_shapes and type(c).__name__ != "UnitaryGains"]
    if others:
        raise ValueError(
            f"init: {LINEAR} is solved under unit gains; this model has {', '.join(others)}."
        )
    ns, dxs = [ast.n_freq, ast.n_time], [float(ast.chan_width), float(ast.int_time)]
    _, _, (E0, E1), _ = latent_to_signal_dft_init(
        ns, dxs, ast.pad_factors, ast.ss_factors, 1.0, ast.k0s, ast.gammas, ast.pk_cutoff
    )
    sigma2 = np.asarray(ast.sigma_ast_k, np.float64)[:, 0] ** 2
    if E1.shape[0] != sigma2.shape[1]:
        raise RuntimeError(f"init: {LINEAR} kept {E1.shape[0]} sky modes where GPVisAst has {sigma2.shape[1]}.")
    mean = np.asarray(ast.mu_ast_k, np.complex128)[:, 0]
    return ast, E0[0], E1, sigma2, mean, sky_lags(E1)


def _data(tab_config, e0, E1, mean, others):
    """The data less the sky's prior mean and the ``others``' visibilities."""
    vis = np.asarray(tab_config.vis_obs, np.complex128) - np.asarray(others, np.complex128)
    if np.any(mean):
        vis = vis - np.asarray(e0)[None, :, None] * (mean @ np.asarray(E1))[:, None, :]
    noise = np.broadcast_to(
        np.asarray(broadcast_to_vis(np.asarray(tab_config.noise, np.float64), vis.shape)), vis.shape
    )
    return vis, np.asarray(tab_config.flags), noise


def _block(n_bl, per_baseline):
    return int(max(1, min(n_bl, _BLOCK_BYTES // per_baseline)))


def _rfi_light_curves(tab_config, components, sig, sky, others):
    from ri_kernels.jax_api import RFIAnalyticVisOp

    _, e0, E1, sigma2, mean, lags = sky
    trajs, avs = _named(components, "FixedOrbit"), _named(components, "AnalyticVis")
    if len(trajs) != 1 or len(avs) != 1 or sig.supersample:
        raise ValueError(
            f"rfi_signal.init: {LINEAR} needs the data-grid route: trajectory.FixedOrbit, "
            "a data-grid rfi_signal and rfi_vis.AnalyticVis."
        )
    av = avs[0]
    if len(av.dnu_mhz) != 1:
        raise ValueError(f"rfi_signal.init: {LINEAR} needs AnalyticVis.n_int_freq: 1.")
    n_s = sig.n_rfi_real
    consts = trajs[0].build_constants()
    as_real = lambda x: jnp.asarray(np.asarray(x), jnp.float64)
    tables = (
        as_real(av.w_freq), jnp.asarray(av.start_freq, jnp.int32), as_real(av.g_time),
        jnp.asarray(av.start_time, jnp.int32), as_real(av.dnu_mhz), as_real(av.int_time), as_real(av.freq_mhz),
    )
    mask = None if av.rfi_mask is None else jnp.asarray(av.rfi_mask[:n_s])
    kernel = Kernel(
        RFIAnalyticVisOp, av.n_ant, tab_config.a1, tab_config.a2,
        as_real(consts["rfi_phase"])[:n_s], as_real(consts["rfi_delay_poly_us"])[:n_s],
        tables, av.options, mask,
    )
    n_f, n_t = kernel.n_f, kernel.n_t

    def check(n_v, modes):
        if n_v > _MAX_UNKNOWNS:
            raise ValueError(
                f"rfi_signal.init: {LINEAR} would solve a dense system in {n_v} unknowns "
                f"({n_s} sources, {modes}, {n_t} times); the limit is {_MAX_UNKNOWNS}."
            )

    # Refused before either prior is built: each is dense in its own axis.
    check(n_s * n_t, "at least 1 frequency mode")
    Bf = prior_sqrt(n_f, float(sig.chan_width), sig.corr_freq, sig._gammas[0], _FREQ_CUT)
    n_v = n_s * Bf.shape[1] * n_t
    check(n_v, f"{Bf.shape[1]} frequency modes")
    Bt = prior_sqrt(n_t, float(sig.int_time), sig.corr_time, sig._gammas[1])
    resid, flags, noise = _data(tab_config, e0, E1, mean, others)
    # The template coefficients and their weighted copy, the sky's K and Q and
    # the solve between them, and one cell time of the sky's share.
    n_a = n_s * kernel.width
    per_baseline = 16 * (
        2 * n_f * n_t * n_a + (0 if lags is not None else n_t * sigma2.shape[1])
        + 3 * n_t**2 + 2 * n_t * n_a * Bf.shape[1]
    )
    S = intensity(resid, flags, noise, sigma2, e0, E1, kernel, Bf, Bt,
                  float(np.max(sig.rfi_std)), _block(len(resid), per_baseline), lags)

    print(f"\nRFI intensity by linear solve ({Bf.shape[1]} frequency mode(s), {n_v} unknowns)")
    for norad_id, s in zip(sig.norad_ids, S):
        re, im = np.sqrt(np.mean(s.real**2)), np.sqrt(np.mean(s.imag**2))
        print(f"  {norad_id}: rms Re {re:.4g} Jy, rms Im {im:.4g} Jy, Re < 0 in {np.mean(s.real < 0):.0%} of cells")
    return np.maximum(S.real, 0.0)


def _is_rfi(comp):
    return any(key == "vis_rfi" or key.startswith("rfi_") for key in comp.output_shapes)


def _init_vis(components, skip):
    """The visibilities of every component not in ``skip``, at its initial parameters."""
    run = [c for c in components if c not in skip and "vis_obs" not in c.output_shapes]
    if not run:
        return 0.0
    params = {k: v for c in components for k, v in c.init_params_base.items()}
    constants = {f"{c.prefix}/{k}": v for c in components for k, v in c.build_constants().items()}
    state = {k: v for c in components for k, v in c.state_outputs.items()}
    for comp in run:
        state = comp.build_forward()(params, state, constants)
    return np.asarray(state.get("vis_ast", 0.0)) + np.asarray(state.get("vis_rfi", 0.0))


def apply_linear_init(tab_config, components):
    """Give every component that asked for ``init: linear-solve`` its start.

    Called once all components are set up: the RFI solve needs the sky's prior,
    and the sky's needs every other component's initial visibilities.
    """
    wanting = [c for c in components if _wants(c)]
    if not wanting:
        return
    if jax.process_count() > 1:
        raise ValueError(f"init: {LINEAR} runs in a single process; this run has {jax.process_count()}.")

    with jax.enable_x64(True):
        sky = _sky(tab_config, components)
    ast = sky[0]

    for sig in (c for c in wanting if c is not ast):
        # Any other sky component is fixed while the RFI is fitted.
        others = _init_vis(components, skip=[ast] + [c for c in components if _is_rfi(c)])
        with jax.enable_x64(True):
            curves = _rfi_light_curves(tab_config, components, sig, sky, others)
        sig.set_init_from_light_curves(curves)

    if ast in wanting:
        others = _init_vis(components, skip=[ast])
        with jax.enable_x64(True):
            _, e0, E1, sigma2, mean, lags = sky
            resid, flags, noise = _data(tab_config, e0, E1, mean, others)
            block = _block(len(resid), _sky_bytes(resid.shape[2], sigma2.shape[1], lags is not None))
            modes = np.concatenate([
                np.asarray(sky_modes(*(jnp.asarray(x[bl]) for x in (resid, flags, noise, sigma2)), e0, E1, lags))
                for bl in _blocks(len(resid), block)
            ])
        ast.set_init_latent((modes + mean)[:, None, :])
