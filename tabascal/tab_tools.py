from tqdm import trange

from numpyro.infer import Predictive, SVI

import optax

from collections import namedtuple

#: What :func:`run_custom_svi` returns.
SVIRunResult = namedtuple("SVIRunResult", ["params", "losses"])
"""A :func:`~collections.namedtuple` of:

 - **params** -- the optimised parameters.
 - **losses** -- the loss at every step.

numpyro's own ``SVI.run`` result carries a ``state`` between these two, for
resuming the optimiser. This one does not: ``run_custom_svi`` never built one,
so the field was always ``None`` and no caller ever read it.
"""

import jax
import jax.numpy as jnp
from jax import random, Array
from jax.tree_util import tree_map

from tabascal.config import VIS_STATE_KEYS
from tabascal.distributed import (
    constrain_prediction,
    is_process_0,
    make_global,
    prediction_to_host,
    replicate_off_mesh,
    replicated_sharding,
    sharding_enabled,
)
from tabascal.noise import broadcast_to_vis
from tabascal.run_dir import LOSS_TRACE
from tabascal.opt_schedule import (
    build_optimizer,
    checkpoint_path as _checkpoint_path,
    converged,
    describe_schedule,
    save_checkpoint,
    step_size,
    validate_opt,
)
from tabascal.timing import measure_runtime
from tabascal.write import write_results_ms, write_results_xds

import numpy as np

import os
from datetime import datetime
from time import perf_counter

from typing import Callable, Optional
from functools import partial


from numpyro.infer import log_likelihood
from numpyro.infer.util import log_density


def _n_vis(obs_data) -> float:
    """The number of visibilities, as a float.

    A Python int enters a jitted computation as an int32 under single
    precision, which a count above 2**31 - 1 overflows.
    """
    return float(obs_data.size)


@partial(jax.jit, static_argnums=(0, 1))
def _map_step(model, optimizer, params, opt_state, state, constants, obs_data):
    """Single MAP optimization step.

    state, constants, and obs_data are explicit traced arguments, not closure captures,
    so large arrays are never embedded as XLA constants.
    """
    def neg_log_post(params):
        lp, _ = log_density(model, (obs_data,), {"state": state, "constants": constants}, params)
        return -lp / _n_vis(obs_data)

    loss, grads = jax.value_and_grad(neg_log_post)(params)
    updates, new_opt_state = optimizer.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)
    return new_params, new_opt_state, loss


@partial(jax.jit, static_argnums=(0, 1, 2))
def _map_step_metrics(
    model, optimizer, metrics_fn, params, opt_state, state, constants, obs_data,
    metrics_data,
):
    """``_map_step`` that also returns per-iteration diagnostic metrics.

    The metrics come out of the same ``log_density`` trace as the loss, so this
    costs a few elementwise reductions over the visibility array rather than a
    second forward pass. Kept separate from ``_map_step`` so the production
    path is untouched.

    ``metrics_data`` holds the arrays the metrics are measured against -- the
    observed visibilities, the noise, the flag mask and the truth. It is a
    traced argument for the same reason ``state`` and ``obs_data`` are: closing
    over them instead would lower each one as an XLA constant, which is several
    copies of the visibility array baked into every compiled step.
    """
    def neg_log_post(params):
        lp, model_trace = log_density(
            model, (obs_data,), {"state": state, "constants": constants}, params
        )
        return -lp / _n_vis(obs_data), metrics_fn(model_trace, metrics_data)

    (loss, metrics), grads = jax.value_and_grad(neg_log_post, has_aux=True)(params)
    updates, new_opt_state = optimizer.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)
    return new_params, new_opt_state, loss, metrics


@measure_runtime
def nlog_like(prob_model, params, obs_data, state=None, constants=None):

    nlog_l = -log_likelihood(
        prob_model, params, obs_data=obs_data, state=state, constants=constants, batch_ndims=0
    )["obs"].mean()

    return nlog_l


@measure_runtime
def nlog_post(prob_model, params, obs_data, state=None, constants=None):

    nlog_p = (
        -log_density(
            prob_model,
            model_args=(obs_data,),
            model_kwargs={"state": state, "constants": constants},
            params=params,
        )[0]
        / _n_vis(obs_data)
        / 2
    )

    return nlog_p


@measure_runtime
def nlog_like_and_post(prob_model, params, obs_data, state=None, constants=None):
    """Return the existing likelihood and posterior diagnostics from one forward pass."""
    log_joint, model_trace = log_density(
        prob_model,
        model_args=(obs_data,),
        model_kwargs={"state": state, "constants": constants},
        params=params,
    )
    # Exactly what log_likelihood reduces: the site's own `fn.log_prob(value)`.
    # numpyro's mask handler replaces that fn with `fn.mask(flags)`, so both
    # reductions honour the flags (flagged entries add zero but still count in
    # the mean). Only the joint applies the site's scale, as log_density always
    # did and log_likelihood never has -- that asymmetry is kept so the printed
    # log_l and log_p are unchanged.
    obs = model_trace["obs"]
    nlog_l = -obs["fn"].log_prob(obs["value"]).mean()
    return nlog_l, -log_joint / _n_vis(obs_data) / 2


def reduced_chi2(pred: Array, true: Array, noise: Array, flags: Array):

    # Masked with `where` rather than `x[~flags]`, whose data-dependent shape
    # cannot be traced, so this runs inside the jitted predictions.
    keep = jnp.broadcast_to(~flags, true.shape)
    # Counted in floating point: an int32 count overflows past 2**31 visibilities.
    n_kept = jnp.sum(keep, dtype=jnp.real(true).dtype)
    norm = 2 * n_kept if jnp.iscomplexobj(true) else n_kept

    # The noise is broadcast onto the data, so a resolved noise -- per baseline,
    # per channel or per timestep -- lines up with the samples it belongs to.
    noise = jnp.broadcast_to(broadcast_to_vis(noise, true.shape), true.shape)

    rchi2 = jnp.sum(jnp.where(keep, (jnp.abs(pred - true) / noise) ** 2, 0)) / norm

    return rchi2


def rmse(pred: Array, true: Array, flags: Optional[Array] = None) -> Array:
    """Root-mean-square error between a prediction and the truth.

    Complex-aware (uses ``|pred - true|``) and, when ``flags`` is supplied and matches the
    array shape, flag-masked using the same ``~flags`` convention as :func:`reduced_chi2`
    so the two metrics are computed over the same data. ``flags=None`` (or a shape
    mismatch, e.g. per-antenna gains vs per-baseline flags) means no masking.
    """
    diff = pred - true
    if flags is not None and flags.shape == diff.shape:
        diff = diff[~flags]
    return jnp.sqrt(jnp.mean(jnp.abs(diff) ** 2))


# (label, pred/truth key, apply visibility flags?, noise-normalise?, unit)
_TRUTH_METRIC_SPECS = [
    ("Ast. Vis", "vis_ast", True, True, "Jy"),
    ("RFI Vis ", "vis_rfi", True, True, "Jy"),
    ("Gains   ", "gains", False, False, ""),  # gains are dimensionless; noise-norm meaningless
]


def _integrated_autocorr_time(arr: np.ndarray, axis: int) -> float:
    """Integrated autocorrelation time along ``axis`` (MCMC effective-sample-size formula).

    The complex autocovariance is averaged over all other axes (treating them as repeats of
    a stationary 1D series) and summed with the triangular ``(1 - k/n)`` weight, truncated at
    the first non-positive lag (Sokal automatic windowing) to avoid summing noise. Returns
    ``tau >= 1``; ``N / tau`` is the effective number of independent samples along that axis.
    """
    n = arr.shape[axis]
    if n < 4:
        return 1.0
    m = np.moveaxis(arr, axis, -1).reshape(-1, n)
    g0 = np.mean(np.sum(np.abs(m) ** 2, axis=1))
    if g0 <= 0:
        return 1.0
    # Zero padding gives linear rather than circular autocovariance. Only its
    # real part is used, so sum the powers of separate real/imaginary rFFTs.
    # Average in frequency space before inversion to keep just one lag vector.
    # Accumulate that average in float64: across ~1e6 rows a float32 sum drifts
    # by ~1e-4, which would show in the printed N_eff.
    n_fft = 1 << (2 * n - 1).bit_length()
    power = np.mean(np.abs(np.fft.rfft(m.real, n=n_fft)) ** 2, axis=0, dtype=np.float64)
    if np.iscomplexobj(m):
        power += np.mean(np.abs(np.fft.rfft(m.imag, n=n_fft)) ** 2, axis=0, dtype=np.float64)
    covariance = np.fft.irfft(power, n=n_fft)[:n]
    # The window closes on the first lag that is not positive, so a lag within
    # the transform's rounding of zero decides it on noise: an exactly
    # uncorrelated lag can come back as +7e-8 and keep the sum running. Settle
    # those few from the direct lag product, in float64.
    tol = 16 * np.log2(n_fft) * np.finfo(m.real.dtype).eps * g0
    tau, wide = 1.0, None
    for k in range(1, n):
        c = covariance[k]
        if abs(c) <= tol:
            if wide is None:
                wide = m.astype(np.result_type(m.dtype, np.float64))
            c = np.mean(np.sum(wide[:, : n - k] * np.conj(wide[:, k:]), axis=1).real)
        rho = c / g0
        if rho <= 0:
            break
        tau += 2.0 * (1.0 - k / n) * rho
    return tau


def _effective_sample_size(resid: np.ndarray) -> float:
    """Effective number of independent samples for the *mean* (bias) of a structured residual.

    ``resid`` is the complex error array with shape ``(n_row, n_freq, n_time)`` where ``n_row``
    is baselines (visibilities) or antennas (gains). Such errors are strongly correlated --
    chiefly along time -- so the naive count ``N`` hugely overstates how much independent
    information the mean carries, and a bias z-score built on ``N`` is correspondingly
    inflated. Estimate a separable deflation ``N_eff = N_eff_row * N_eff_freq * N_eff_time``:
    the ordered freq/time axes use the integrated-autocorrelation time, while the unordered
    row axis uses its full cross-correlation matrix. Centred on the global mean (the bias
    under test), so correlation is mildly under-estimated -- good to a factor of ~2, which is
    all the bias significance needs. A constant residual (no fluctuation) is fully coherent
    and returns ``N_eff = 1``.
    """
    y = np.asarray(resid)
    N = y.size
    if N <= 1:
        return 1.0
    y = y - y.mean()  # centre on the bias under test
    if np.mean(np.abs(y) ** 2) <= 0:
        return 1.0  # constant residual -> perfectly coherent -> one effective sample

    n_row, n_freq, n_time = y.shape
    neff_time = n_time / _integrated_autocorr_time(y, 2)
    neff_freq = n_freq / _integrated_autocorr_time(y, 1)

    # Row axis is unordered (baseline/antenna index is not a sequence), so use the full
    # correlation matrix rather than an autocorrelation: N_eff_row = n_row^2 / sum(rho_ij).
    # Only the *total* of that matrix is wanted, and it factors:
    #
    #     sum_ij (Y Y^H)_ij = sum_ij sum_k Y_ik conj(Y_jk) = sum_k |sum_i Y_ik|^2
    #
    # so the column sums give it without forming the matrix. That matters at scale:
    # the row axis is baselines, so the Gram is n_bl x n_bl -- 73536^2 (43 GB) at 384
    # stations and 130816^2 (137 GB) at 512, on the host, twice per fit. Summing the
    # columns instead is linear in the rows and keeps nothing but one feature vector.
    yr = y.reshape(n_row, -1)
    yr = yr - yr.mean(axis=1, keepdims=True)
    nrm = np.sqrt(np.sum(np.abs(yr) ** 2, axis=1))
    good = nrm > 0
    if good.sum() >= 2:
        yg = yr[good] / nrm[good][:, None]
        # Real by construction: a sum of squared magnitudes. Rows that cancel
        # exactly (r and -r) make it zero; count the good rows as independent
        # rather than divide by it.
        # The column sums run over every baseline -- 130816 at 512 stations --
        # and a float32 running sum drifts with that count, so widen it.
        colsum = yg.sum(axis=0, dtype=np.result_type(yg.dtype, np.float64))
        total = float(np.sum(np.abs(colsum) ** 2))
        neff_row = good.sum() ** 2 / total if total > 0 else float(good.sum())
    else:
        neff_row = float(n_row)

    return float(min(max(neff_time * neff_freq * neff_row, 1.0), N))


def print_truth_metrics(pred: dict, truth: dict, tab_config, point: str):
    """Print truth-based error metrics for the available ast/rfi visibilities and gains.

    Dynamic: only quantities whose truth is actually available (not all-NaN) are printed, so
    the block adapts to what the tab-sim zarr provides. Each available quantity gets two rows,
    both in absolute units and normalised by the data noise and the true signal RMS:

    - ``RMSE`` -- root-mean-square error, i.e. total error power (coherent bias + random
      scatter).
    - ``bias`` -- magnitude of the (complex) mean error, the coherent component the RMSE
      cannot isolate (e.g. RFI leaking systematically into the recovered sky). It is also
      quoted as a significance in sigma, ``|ME| * sqrt(2 * N_eff) / RMSE``, where ``N_eff``
      (see :func:`_effective_sample_size`) is the *correlation-deflated* sample count -- using
      the raw count would inflate the significance by ~1/sqrt(correlation) and make an
      acceptable fluctuation look like a real bias.

    Absolute values carry the quantity's unit (Jy for visibilities; gains are dimensionless);
    ``/noise`` and ``/signal`` columns are dimensionless ratios. Noise normalisation is
    omitted for gains. ``point`` is e.g. ``"init"`` or ``"opt"``.
    """
    # Aggregate metrics (RMSE, bias) are already reduced over every baseline and
    # channel, so they normalise against the one representative noise rather than
    # the resolved array -- there is no axis left to align it with.
    #
    # Computed on the host. The effective sample size needs the full residual
    # there anyway, and on the device every step -- the difference, the masked
    # copies, their squares -- was another visibility-sized array, replicated on
    # every device under sharding: together the largest transient of a run.
    noise = tab_config.noise_scalar
    flags = tab_config.flags
    flags = None if flags is None else np.asarray(flags)

    printed_header = False
    for label, key, use_flags, use_noise, unit in _TRUTH_METRIC_SPECS:
        true = truth.get(key)
        if true is None:
            continue
        true = np.asarray(true)
        if np.all(np.isnan(true)):
            continue

        # pred arrays carry a leading sample axis (batch_ndims=1 from Predictive).
        p = pred[key]
        p = np.asarray(p[0] if p.ndim == true.ndim + 1 else p)

        diff_full = p - true
        del p
        mask = flags if (use_flags and flags is not None and flags.shape == true.shape) else None
        if mask is not None:
            diff, masked_true = diff_full[~mask], true[~mask]
        else:
            diff, masked_true = diff_full, true

        # Accumulated in float64: these reduce over every visibility.
        r = float(np.sqrt(np.mean(np.abs(diff) ** 2, dtype=np.float64)))   # RMSE: bias + scatter
        me = float(np.abs(np.mean(diff, dtype=np.complex128)))              # |mean error|: coherent bias
        signal = float(np.sqrt(np.mean(np.abs(masked_true) ** 2, dtype=np.float64)))
        del diff, masked_true
        n_eff = _effective_sample_size(diff_full)
        sigma = np.sqrt(2.0 * n_eff) * me / r if r > 0 else 0.0

        if not printed_header:
            print()
            print(f"Truth metrics @ {point} params:")
            printed_header = True

        u = f" {unit}" if unit else ""

        def row(name: str, value: float, tail: str = "") -> str:
            parts = [f"{name}  {value:.3e}{u}"]
            if use_noise:
                parts.append(f"/noise {value / noise:.3e}")
            parts.append(f"/signal {value / signal:.3e}")
            return "  ".join(parts) + tail

        print(f"  {label} | " + row("RMSE", r))
        sig = f"  [ {sigma:.1f} sigma, N_eff {n_eff:.0f} ]"
        print(f"  {' ' * len(label)} | " + row("bias", me, sig))


def loss_trace_path(config_path: Optional[str] = None) -> Optional[str]:
    """Path to dump the traced optimiser metrics to, or None when they are off.

    Every run writes its loss and step times; this decides only whether the
    per-iteration metrics are computed too, and where that fuller trace goes.
    ``opt.trace_path`` is the supported way to ask for them, so a run that is
    meant to be compared against another records itself without anyone having to
    remember an environment variable. ``TAB_LOSS_TRACE`` still overrides it, for
    tracing a one-off run of a config that must not be edited -- a shared
    benchmark config, or one under version control. An empty value is no value,
    so it falls through to the config rather than silently disabling the trace.

    Resolves env against config and *nothing else*. In particular it must not
    consult the process rank: this answer decides which of ``_map_step`` and
    ``_map_step_metrics`` the optimiser runs, and under sharding the model
    evaluation contains collectives, so every process has to execute the same
    compiled program. A rank-dependent path would put rank 0 in the traced step
    and the others in the plain one, and the first collective inside it would
    hang the job -- a deadlock nobody sees until the day a distributed run is
    traced. Every rank traces; only the *write* is rank 0's, and that gate lives
    in :func:`_write_loss_trace` where it cannot change what is computed.
    """
    return os.environ.get("TAB_LOSS_TRACE") or config_path or None


def run_trace_path(opt_config: dict, map_path: str) -> str:
    """Where :func:`run_opt` writes the run's trace: the traced path if any,
    else ``trace.npz`` beside the MAP prediction.

    ``.npz`` is appended when missing, as ``np.savez`` would append it, so a
    reader given this path finds the file the writer made.
    """
    path = loss_trace_path(opt_config.get("trace_path")) or os.path.join(
        os.path.dirname(os.path.normpath(map_path)), LOSS_TRACE
    )
    return path if path.endswith(".npz") else path + ".npz"


def _on_devices(x):
    """``x`` on the device, replicated over the mesh when sharding."""
    if isinstance(x, jax.Array) or not sharding_enabled():
        return jnp.asarray(x)
    return make_global(x, replicated_sharding())


def build_trace_metrics(tab_config, truth: Optional[dict]) -> tuple:
    """Per-iteration metrics defined by the data, not by the parameterisation.

    The optimiser loss is a negative log *joint*, so its prior term depends on
    the latent dimension of whichever model is running -- no gain parameters at
    all under ``gains:UnitaryGains`` against ``2 n_ant - 2`` under
    ``gains:ConstGains``, say. Two models' loss curves are therefore not on a
    common scale and cannot be compared directly. These quantities can: reduced
    chi^2 is fixed by the data, and the ast/rfi RMSE is measured against the
    simulation truth. Both use the same flag masking and noise normalisation as
    the values printed at init/opt.

    Returns
    -------
    (metrics, data)
        ``metrics(model_trace, data)``, a pure function of the model trace and
        the arrays it scores against, and ``data``, those arrays as a pytree.
        They are returned separately so ``data`` can be passed to
        :func:`_map_step_metrics` as a *traced* argument: closing over it would
        lower several copies of the visibility array into every compiled step,
        which is exactly what :func:`run_custom_svi` exists to avoid.
    """
    flags = tab_config.flags
    vis_obs = tab_config.vis_obs
    truth = truth or {}

    available = tuple(
        key
        for key in ("vis_ast", "vis_rfi")
        if truth.get(key) is not None and not bool(np.all(np.isnan(np.asarray(truth[key]))))
    )

    # Broadcast onto the visibilities before anything masks or divides, exactly
    # as reduced_chi2 does: a (n_bl,) or (n_bl, n_freq) noise otherwise lines its
    # leading axis up with the *trailing* axis of (n_bl, n_freq, n_time) and
    # weights every visibility by another baseline's noise, without an error.
    noise = jnp.broadcast_to(
        broadcast_to_vis(tab_config.noise, vis_obs.shape), vis_obs.shape
    )
    # The RMSE is already reduced over every baseline, channel and timestep, so
    # it normalises against the one representative noise -- there is no axis left
    # to align the resolved array with. Same choice as print_truth_metrics.
    noise_scalar = tab_config.noise_scalar

    # rmse selects with ``x[~flags]``, whose output shape depends on the mask --
    # fine eagerly, not traceable. Weight by the mask instead and divide by a
    # statically known count, which is numerically the same thing.
    keep = ~flags if flags is not None and flags.shape == vis_obs.shape else None
    n_keep = float(keep.sum()) if keep is not None else float(vis_obs.size)

    data = {
        "vis_obs": vis_obs,
        "noise": noise,
        "keep": keep,
        # The truth is held on the host (see tabascal.truth); placed once here,
        # beside the data it is scored with, rather than sent with every step.
        "truth": {key: _on_devices(truth[key]) for key in available},
    }

    # ``mask`` is taken as an argument rather than closed over, so that every
    # array this reduces over arrives through ``data`` and none can be picked up
    # from the enclosing scope by accident, which is how they get baked in.
    def _masked_mean_sq(diff, mask):
        sq = jnp.abs(diff) ** 2
        return jnp.sum(sq if mask is None else jnp.where(mask, sq, 0.0)) / n_keep

    def metrics(model_trace: dict, data: dict) -> dict:
        mask = data["keep"]
        # chi^2 normalises by 2*N for complex data (real and imaginary parts),
        # matching reduced_chi2.
        out = {
            "chi2": _masked_mean_sq(
                (model_trace["vis_obs"]["value"] - data["vis_obs"]) / data["noise"],
                mask,
            ) / 2.0
        }
        for key in available:
            out[f"{key}_nrmse"] = (
                jnp.sqrt(
                    _masked_mean_sq(
                        model_trace[key]["value"] - data["truth"][key], mask
                    )
                )
                / noise_scalar
            )
        return out

    return metrics, data


def _write_loss_trace(
    path: Optional[str], losses: list, step_times: list,
    metrics: Optional[dict] = None,
) -> None:
    """Dump the optimiser trace to ``path``, if there is one, from rank 0 only.

    The losses are written exactly as the optimiser produced them -- already
    normalised by ``obs_data.size`` in the step itself -- so the trace and the
    loss curve the run returns are the same numbers. ``metrics`` holds the
    per-iteration model-independent quantities from :func:`build_trace_metrics`,
    when the run computed them.

    This is the *only* place the process rank is allowed to matter: every rank
    ran the same traced program and so holds the same numbers, and all of them
    would otherwise race each other to the same file. Deciding it any earlier
    would make the ranks disagree about what to compute -- see
    :func:`loss_trace_path`.
    """
    if not path or not is_process_0():
        return

    arrays = {
        "loss": np.asarray(losses, dtype=float),
        "time_s": np.asarray(step_times, dtype=float),
    }
    for name, values in (metrics or {}).items():
        arrays[name] = np.asarray(values, dtype=float)

    # This runs after the whole optimisation, so a trace pointed into a results
    # directory that does not exist yet would otherwise throw the finished run
    # away over a missing folder.
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    np.savez(path, **arrays)
    print(
        f"Wrote trace ({len(losses)} iterations, "
        f"{sorted(arrays)}) to {path}"
    )


@measure_runtime
def run_custom_svi(
    prob_model: Callable,
    obs_data: jax.Array,
    max_iter: int = 1_000,
    init_params: dict = None,
    epsilon: float = 1e-3,
    dual_run: bool = True,
    state: dict = None,
    constants: dict = None,
    trace_path: Optional[str] = None,
    metrics: Optional[tuple] = None,
    optimizer: Optional[dict] = None,
    schedule: Optional[dict] = None,
    stop: Optional[dict] = None,
    checkpoints: tuple = (),
    checkpoint_path: Optional[Callable[[int], str]] = None,
) -> SVIRunResult:
    """MAP optimization that avoids capturing large state arrays as JAX constants.

    Unlike NumPyro's SVI.run(), which binds model kwargs (including state/constants)
    into a lax.scan closure causing all arrays to be lowered as XLA constants,
    this passes state and constants as explicit traced arguments to _map_step so JAX
    sees them as dynamic input buffers.

    Optimizes log p(obs | params) + log p(params) directly, equivalent to
    AutoDelta SVI for MAP estimation.

    ``trace_path`` dumps the per-iteration loss and the wall-clock time it was
    reached to an ``.npz``, for loss-versus-time comparisons between models
    (issue #107). That much is free: the loop reads every loss back to the host
    anyway, so timing a step adds one clock read. ``metrics`` -- the
    ``(function, data)`` pair from :func:`build_trace_metrics` -- adds the
    per-iteration metrics to the file, through :func:`_map_step_metrics`;
    without them the optimiser takes the original :func:`_map_step`, and its
    output is what it always was. Metrics without a path would be computed and
    thrown away, so they are ignored.

    Whether metrics are given must be the same on every process. It selects
    which of :func:`_map_step` and :func:`_map_step_metrics` runs, and under
    sharding the model evaluation contains collectives, so the ranks disagreeing
    about that would deadlock the optimisation. Only the write at the end is
    rank 0's, gated inside :func:`_write_loss_trace`.

    ``optimizer`` (normalised by :func:`tabascal.opt_schedule.validate_optimizer`)
    is the optax optimiser each phase builds, ``adabelief`` when it is None.
    ``schedule`` (normalised by :func:`tabascal.opt_schedule.validate_schedule`)
    replaces the two phases with one optimiser whose step size follows it,
    for ``max_iter`` steps in all; ``dual_run`` is then not read. One optimiser
    means one compiled step and moments that carry through every step (#82).
    ``stop`` ends that run early once :func:`tabascal.opt_schedule.converged`.
    ``checkpoints`` are steps, counted across both phases with ``dual_run``,
    after which the parameters are written to ``checkpoint_path(step)``.
    """
    if stop is not None and schedule is None:
        raise ValueError("run_custom_svi takes a stop only with a schedule.")
    # Metrics without a path would compile and run the traced step for a
    # production run and then discard every number it cost.
    if trace_path is None:
        metrics = None

    metrics_fn, metrics_data = metrics if metrics is not None else (None, None)

    # Wall-clock elapsed at the end of each iteration, measured from the first
    # step of the first phase. Comparing two models by loss-per-iteration hides
    # any difference in cost per iteration, so a model that converges in fewer
    # but more expensive steps looks better than it is; the honest axis is time.
    # `float(loss)` below already forces a device sync, so the timestamp taken
    # after it bounds completed work rather than dispatched work, and costs
    # nothing beyond the clock read.
    step_times = []
    trace_t0 = None
    traced_metrics: dict = {}

    checkpoints = set(checkpoints)

    def _run_phase(params, optimizer, max_iter, offset=0, learning_rate=None):
        nonlocal trace_t0
        opt_state = optimizer.init(params)
        if learning_rate is not None:
            hyperparams = opt_state.hyperparams
            opt_state = opt_state._replace(hyperparams={
                **hyperparams,
                "learning_rate": jnp.asarray(learning_rate, hyperparams["learning_rate"].dtype),
            })
        # Placed as _map_step returns it, so the second step reuses the first one's
        # executable instead of compiling again for a differently placed state.
        opt_state = replicate_off_mesh(opt_state)
        losses = []
        window = max(max_iter // 10, 1)
        init_loss = None
        pbar = trange(max_iter, disable=not is_process_0())
        for i in pbar:
            if trace_t0 is None:
                trace_t0 = perf_counter()
            if metrics_fn is None:
                params, opt_state, loss = _map_step(
                    prob_model, optimizer, params, opt_state, state, constants, obs_data
                )
            else:
                params, opt_state, loss, step_metrics = _map_step_metrics(
                    prob_model, optimizer, metrics_fn, params, opt_state,
                    state, constants, obs_data, metrics_data,
                )
                for name, value in step_metrics.items():
                    traced_metrics.setdefault(name, []).append(float(value))
            loss_val = float(loss)
            step_times.append(perf_counter() - trace_t0)
            losses.append(loss_val)
            if init_loss is None:
                init_loss = loss_val
            start_idx = max(0, i + 1 - window)
            avg_loss = sum(losses[start_idx:]) / len(losses[start_idx:])
            n1 = start_idx + 1
            n2 = i + 1
            pbar.set_postfix_str(
                f"init loss: {init_loss:.4f}, avg. loss [{n1}-{n2}]: {avg_loss:.4f}",
                refresh=False,
            )
            if offset + i + 1 in checkpoints:
                save_checkpoint(
                    checkpoint_path(offset + i + 1), params, offset + i + 1, loss_val,
                    write=is_process_0(),
                )
            # Every rank holds the same losses, so every rank stops at the same step.
            if stop is not None and converged(losses, stop):
                pbar.close()
                print(f"Converged after {i + 1} steps: the mean loss moved by less "
                      f"than {stop['rtol']:g} between the last two windows of {stop['window']}.")
                break
        return params, losses

    params = init_params
    if schedule is not None:
        transform = build_optimizer(optimizer, step_size(schedule, epsilon, max_iter))
        params, losses = _run_phase(params, transform, max_iter)
    else:
        # The step size is a leaf of the optimiser state rather than a constant of
        # the transform, so dual_run's second phase -- a fresh optimiser at a tenth
        # of it -- runs the executable the first phase compiled.
        transform = optax.inject_hyperparams(partial(build_optimizer, optimizer))(
            learning_rate=float(epsilon)
        )
        params, losses = _run_phase(params, transform, max_iter)

        if dual_run:
            params, losses2 = _run_phase(
                params, transform, max_iter, offset=max_iter, learning_rate=epsilon / 10
            )
            losses = losses + losses2

    _write_loss_trace(trace_path, losses, step_times, traced_metrics)

    # Add _auto_loc suffix to match AutoDelta convention expected by downstream code
    params_out = {k + "_auto_loc": v for k, v in params.items()}
    return SVIRunResult(params_out, jnp.array(losses))


@partial(jax.jit, static_argnums=(0, 1, 2))
def _predict_sites(
    prob_model, n_rfi, only, key, params, obs_data, state, constants, vis_obs, noise, flags
):
    """Part of a one-sample ``Predictive`` at ``params``, as one executable.

    ``only`` names the one visibility to return, or is ``None`` for every site
    that is not a visibility. The model's visibilities are each the size of
    the data, and an executable that returns the three of them holds the three
    at once; returning one lets XLA free the others inside the call. With
    ``only="vis_obs"`` the reduced chi^2 is returned beside it, else ``None``.

    Placed as the downstream writers expect: per-RFI sites split over the mesh,
    the visibility over its (padded) baselines in a single process, for
    :func:`prediction_to_host`, everything else replicated (see
    :func:`constrain_prediction`). The likelihood's ``obs``
    site is left out: nothing reads it, and it is visibility-sized -- the data
    when there are data, a draw of the noise when there are not.
    """
    # Sharding invariant: 1 sample -> numpyro calls the model without vmap, so the
    # shard_map-wrapped RFI-vis components (incl. the FFI kernel, which has no
    # batching rule) work under device sharding. Keep this single-sample.
    pred = Predictive(
        model=prob_model,
        posterior_samples=tree_map(lambda x: x[None], params),
        batch_ndims=1,
    )(key, obs_data=obs_data, state=state, constants=constants)
    pred.pop("obs", None)
    if only is None:
        part = {k: v for k, v in pred.items() if k not in VIS_STATE_KEYS}
    else:
        part = {only: pred[only]} if only in pred else {}
    rchi2 = (
        reduced_chi2(pred["vis_obs"][0], vis_obs, noise, flags) if only == "vis_obs" else None
    )
    return constrain_prediction(part, n_rfi, baseline_keys=VIS_STATE_KEYS), rchi2


def _predict(prob_model, n_rfi, key, params, obs_data, state, constants, vis_obs, noise, flags):
    """One-sample ``Predictive`` at ``params`` and its reduced chi^2, visibilities on the host.

    One call for the sites that are not visibilities, then one per visibility,
    each moved to the host before the next is computed, so the device holds one
    model visibility at a time beside the data. Every call evaluates the same
    model at the same ``key`` and ``params``, so the parts are those of a single
    call; the cost is the forward model once per call.
    """
    args = (key, params, obs_data, state, constants, vis_obs, noise, flags)
    pred, _ = _predict_sites(prob_model, n_rfi, None, *args)
    pred = dict(pred)
    rchi2 = None
    n_bl = vis_obs.shape[0]
    for name in VIS_STATE_KEYS:
        part, part_rchi2 = _predict_sites(prob_model, n_rfi, name, *args)
        part = prediction_to_host(part, VIS_STATE_KEYS, n_bl)
        for site, leaf in part.items():
            # Across processes a visibility is replicated and stays where it is,
            # as before; there the three are still held together.
            pred[site] = np.asarray(leaf) if jax.process_count() == 1 else leaf
        del part
        if name == "vis_obs":
            rchi2 = part_rchi2
    return pred, rchi2


@measure_runtime
def init_predict(
    tab_config, prob_model: Callable, subkey: jax.Array, init_params: dict, state=None, constants=None, truth=None
):

    init_pred, rchi2 = _predict(
        prob_model, getattr(tab_config, "n_rfi", 0), subkey, init_params, None, state, constants,
        tab_config.vis_obs, tab_config.noise, tab_config.flags,
    )
    print()
    print(f"Reduced Chi^2 @ init params : {rchi2}")

    if truth is not None:
        print_truth_metrics(init_pred, truth, tab_config, "init")

    return init_pred


@measure_runtime
def run_opt(
    tab_config,
    prob_model: Callable,
    subkeys: jax.Array,
    init_params: dict,
    ms_path,
    map_path,
    state=None,
    constants=None,
    truth=None,
):

    start = datetime.now()
    opt_config = tab_config.args["opt"]
    checked = validate_opt(opt_config)
    print()
    print("Running Optimization ...")
    print(f"Optimiser : {describe_schedule(opt_config)}")
    traced_path = loss_trace_path(opt_config.get("trace_path"))
    results_dir = os.path.dirname(os.path.normpath(map_path))
    # Every run keeps its loss and step times beside its results; asking for a
    # trace adds the metrics and puts the file where it was asked for instead.
    trace_path = run_trace_path(opt_config, map_path)
    # Beside the MAP prediction, named after it, so two runs into one results
    # directory with different suffixes keep their checkpoints apart.
    stem = os.path.basename(os.path.normpath(map_path)).removesuffix(".zarr")
    checkpoint_dir = os.path.join(results_dir, "checkpoints")
    vi_results = run_custom_svi(
        prob_model=prob_model,
        obs_data=tab_config.vis_obs,
        max_iter=opt_config["max_iter"],
        init_params=init_params,
        epsilon=opt_config["epsilon"],
        dual_run=opt_config["dual_run"],
        state=state,
        constants=constants,
        trace_path=trace_path,
        metrics=build_trace_metrics(tab_config, truth) if traced_path else None,
        optimizer=checked["optimizer"],
        schedule=checked["schedule"],
        stop=checked["stop"],
        checkpoints=tuple(checked["checkpoints"]),
        checkpoint_path=lambda step: _checkpoint_path(checkpoint_dir, stem, step),
    )
    vi_params = vi_results.params
    # Strip _auto_loc suffix to get raw param names for Predictive
    raw_params = {k.removesuffix("_auto_loc"): v for k, v in vi_params.items()}
    vi_pred, rchi2 = _predict(
        prob_model, getattr(tab_config, "n_rfi", 0), subkeys[1], raw_params, tab_config.vis_obs,
        state, constants, tab_config.vis_obs, tab_config.noise, tab_config.flags,
    )

    write_results_xds(vi_pred, tab_config, map_path)

    print()
    print(f"Optimization Run Time : {datetime.now() - start}")
    print(f"{datetime.now()}")
    start = datetime.now()

    print()
    print(f"Reduced Chi^2 @ opt params : {rchi2}")

    if truth is not None:
        print_truth_metrics(vi_pred, truth, tab_config, "opt")

    print()
    write_ms_if_enabled(tab_config, ms_path, map_path)

    return vi_pred, vi_results.losses, vi_params, rchi2


def write_ms_if_enabled(tab_config, ms_path, results_path):
    """Apply the run's MS export policy to either initial or fitted results."""
    # Both run routes already wrote the zarr. Keep its location visible when
    # the optional MS copy (including its calibration-table export) is skipped.
    if tab_config.args["data"].get("skip_ms_write", False):
        print(f"Skipping MS write; tabascal results are in {results_path}")
        return
    print(f"Copying tabascal results to MS file from {results_path}")
    # No corr= here: write_results_xds recorded the fitted correlation on the
    # zarr, so the results carry it themselves. The gain tables are not on the
    # zarr, though, and the MS's data column is still raw, so they are handed
    # over as the config normalised them -- the same list, in the same order,
    # that was divided out of the visibilities at read time.
    write_results_ms(
        ms_path,
        results_path,
        tab_config.args["data"]["data_col"],
        gain_table=getattr(tab_config, "gain_table", None),
        row_chunk=tab_config.args["data"].get("row_chunk"),
    )
