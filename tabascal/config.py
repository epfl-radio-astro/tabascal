from tabascal.components import (
    BASE_STATE_KEYS,
    Component,
    rfi_grid,
    validate_component_order,
)
from tabascal.components.likelihood import gaussian
from tabascal.distributed import (
    constrain_baselines,
    constrain_rfi_state,
    make_global,
    replicated_sharding,
    sharding_enabled,
)
from tabascal.gain_table import gains_from_tables, normalise_gain_tables
from tabascal.ms import read_ms
from tabascal.noise import (
    broadcast_to_vis,
    read_noise_file,
    representative_sigma,
)
from tabascal.components.trajectory import (
    fetch_orbital_elements,
    get_satellite_elevations,
    get_satellite_positions,
    tracked_radec,
)
from tabascal.orbit import check_epoch_agreement, preflight_tle_check
from tabascal.orbit_config import normalise_tle_config
from tabascal.schema import (
    ComponentSpec,
    ConfigValidationError,
    FineTimeIntegrationMixin,
    FreqIntegrationMixin,
    RFIGPConfig,
    RunConfig,
    TrajectoryConfig,
    VariableFineTimeIntegrationMixin,
    _parse_component_entry,
    validate_config,
)
from tabascal.interferometry import (
    baseline_gains,
    calculate_fringe_frequency_numpy,
    get_strides_and_idxs,
    itrf_to_uvw_numpy,
)
from tabascal.fft_gp import domain_ss
from tabascal.time import JulianDate, DAY_SECS, secs_to_days, gast_deg

import jax
import jax.numpy as jnp

import numpy as np

import numpyro

from collections.abc import Mapping
from typing import Any, Callable, Optional, Sequence, Union

import re
import yaml


class _TabSafeLoader(yaml.SafeLoader):
    """SafeLoader whose float resolver also accepts bare scientific notation.

    PyYAML's stock resolver only treats a token as a float when the exponent is
    signed (``1.0e+9``); it parses ``1e9`` / ``3e3`` / ``209e3`` as *strings*. The
    config files use the bare form throughout, so add a resolver that accepts it.
    It is attached to this private subclass — not the shared ``yaml.SafeLoader`` —
    so importing tabascal does not reprogram YAML float parsing for the whole
    process. Anything that needs this behaviour must load via :func:`yaml_load`.
    """


_TabSafeLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        """^(?:
     [-+]?(?:[0-9][0-9_]*)\\.[0-9_]*(?:[eE][-+]?[0-9]+)?
    |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
    |\\.[0-9_]+(?:[eE][-+][0-9]+)?
    |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\\.[0-9_]*
    |[-+]?\\.(?:inf|Inf|INF)
    |\\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)


def yaml_load(path):
    with open(path) as f:
        return yaml.load(f, Loader=_TabSafeLoader)


def load_config(path: str) -> RunConfig:
    """Load and validate a TABASCAL YAML configuration file.

    Parameters
    ----------
    path : str
        Path to the yaml config file.

    Returns
    -------
    RunConfig
        Validated configuration object with defaults populated from schemas.
    """
    try:
        raw = yaml_load(path)
    except Exception as e:
        raise IOError(f"Configuration file could not be loaded from {path}") from e

    return validate_config(raw)


#: ``TabConfig(min_elevation=...)`` left out: take the trajectory component's own.
_FROM_MODEL = object()


class TabConfig:
    """Observation data and resolved runtime configuration for TABASCAL."""

    # Minimum number of divisors required of the fine-grid size (n_int_time) when
    # binning per-baseline RFI sampling rates for the variable-sampling components.
    # Internal tuning parameter, intentionally not exposed in the config.
    _MIN_DIVISORS_VARIABLE = 8

    def __init__(
        self,
        config: Union[RunConfig, Mapping[str, Any]],
        ms_path: str,
        require_noise: bool = True,
        require_in_view: bool = True,
        min_elevation=_FROM_MODEL,
    ):
        cfg = validate_config(config)
        self.config: RunConfig = cfg
        self.precision = cfg.model.precision
        self.seed = cfg.seed
        self.ms_path = ms_path

        traj_cfg = cfg.model.find_one(TrajectoryConfig)
        # One normalisation of the trajectory component's orbit settings, shared by
        # preflight and the model build, so a malformed value is a clean error and
        # the two can never disagree about what was configured.
        self.tle_config = normalise_tle_config(cfg)
        self.extra_orbit_dir = self.tle_config.extra_orbit_dir
        self.extra_orbit_max_age_days = self.tle_config.extra_orbit_max_age_days

        # Authoritative resolution: every configured satellite must have an
        # acceptable TLE here, before the visibilities are even read. Execution
        # below consumes this exact result and never re-resolves.
        self.tle_resolution = preflight_tle_check(self.tle_config, ms_path)

        self.read_ms_params(
            cfg.data.freq_hz,
            cfg.data.corr,
            cfg.data.data_col,
        )
        self.set_noise(cfg.data.noise_jy, require=require_noise)
        # After set_noise, so the noise it resolved is carried into the
        # calibrated frame with the data; before set_flags, so the samples no
        # gain could be found for reach the flags; and before the sharding block
        # at the end of this constructor, which makes vis_obs a global array.
        # Where require_noise is False there may be no noise to carry, and
        # apply_gain_table leaves that alone: the data are still calibrated and
        # the uncalibratable samples still flagged, there is simply no error bar
        # to divide by the gain.
        self.apply_gain_table(cfg.data.gain_table)
        self.set_flags(cfg.data.exclude_flagged)

        # The MS read must land on the same observation epoch preflight resolved
        # against, or the model would be built from TLEs checked at another time.
        # Both sides are UTC: preflight reads the TIME column's MEASINFO record
        # and normalises exactly as read_ms does, so the comparison is like with
        # like and both are the instant the observation actually happened.
        check_epoch_agreement(self.tle_resolution, self.times_jd)

        self.get_orbital_elements()

        # Only the frequency count is a free choice: there is no observable to
        # derive it from. n_int_time is set by estimate_rfi_sampling below, from
        # the fringe rate the RFI sampling has to follow -- it is not an option,
        # and the fine-grid rfi_vis component's time_int_factor is how a config
        # scales it.
        vis_cfg = cfg.model.find_one(FreqIntegrationMixin)
        self.n_int_freq = vis_cfg.n_int_freq if vis_cfg is not None else 1

        # The divisor-rich fine grid (min_divisors > 1) is only needed by the
        # RiemannVisVariableFine component (either backend), which splits
        # baselines into multiple stride groups. For every other rfi_vis
        # component it just inflates n_int_time (the fine-grid time dimension)
        # and slows the run, so only request it when that component is actually
        # selected. min_divisors is an internal tuning parameter, not
        # user-configurable.
        var_cfg = cfg.model.find_one(VariableFineTimeIntegrationMixin)
        uses_variable = var_cfg is not None

        self.rfi_grid = rfi_grid(cfg.model.component_classes())
        fine_cfg = cfg.model.find_one(FineTimeIntegrationMixin)
        time_int_factor = fine_cfg.time_int_factor if fine_cfg is not None else 1.0
        min_time_bins = var_cfg.min_time_bins if var_cfg is not None else 1
        max_time_bins = var_cfg.max_time_bins if var_cfg is not None else 30

        self.estimate_rfi_sampling(
            time_int_factor,
            min_time_bins,
            max_time_bins,
            min_divisors=self._MIN_DIVISORS_VARIABLE if uses_variable else 1,
            grid=self.rfi_grid,
        )

        self._set_freqs_times()

        resolved_min_el = (
            (traj_cfg.min_elevation_deg if traj_cfg is not None else 0.0)
            if min_elevation is _FROM_MODEL
            else min_elevation
        )
        self.set_elevation_mask(
            resolved_min_el, require_in_view=require_in_view
        )

        if sharding_enabled():
            # These are captured in closures during Model setup (likelihood) and used
            # eagerly against globally-sharded arrays; process-local device arrays
            # cannot mix with global ones in multi-process, so globalize them here,
            # before any component sees them.
            self.vis_obs = make_global(self.vis_obs, replicated_sharding())
            self.flags = make_global(self.flags, replicated_sharding())
            self.ms_flags = make_global(self.ms_flags, replicated_sharding())
            self.estimator_flags = make_global(
                self.estimator_flags, replicated_sharding()
            )
            # rfi_signal.std_jy: data reads this one directly, against vis_obs above, so
            # it has to be global for the same reason the others are. None
            # where no gain table was configured, which make_global cannot take.
            if self.gain_flags is not None:
                self.gain_flags = make_global(
                    self.gain_flags, replicated_sharding()
                )
            # Was float(self.noise), which a resolved noise array cannot survive.
            # Replicated rather than sharded: it is one array indexed by baseline
            # (and channel, and timestep where the MS resolves the noise that
            # far), and every process needs all of it -- at most the size of
            # vis_obs, which is replicated beside it. A scalar override goes
            # through unchanged, as a 0-d global array.
            if self.noise is not None:
                self.noise = make_global(
                    jnp.asarray(self.noise), replicated_sharding()
                )

    def set_elevation_mask(
        self, min_elevation: Optional[float], require_in_view: bool = True
    ):
        """Mask the RFI signal to zero whenever a satellite is below `min_elevation`.

        The elevation is evaluated on the observation time grid and the mask is
        expanded over each integration, so an integration is either fully modelled
        or fully masked. `min_elevation` is in degrees; None disables masking.

        A satellite that is never above the cut is fully masked, which leaves
        inference nothing to fit and its parameters unconstrained, so by default
        that stops the run.

        ``require_in_view=False`` keeps the all-zero mask instead, named out
        loud. It is for the one caller that is not inference: the matched-filter
        light-curve extractor, for which a satellite that never rose has an
        answer -- a zero curve -- and stopping would leave
        ``--no-elevation-cut``, which drops the cut for *every* satellite, as the
        only way to measure the ones that were up.
        """

        self.min_elevation = min_elevation

        if min_elevation is None or self.n_rfi == 0:
            self.rfi_elevation = None
            self.rfi_mask = None
            self.rfi_mask_fine = None
            return

        self.rfi_elevation = get_satellite_elevations(
            self.orbit_records, self.times_jd, self.ants_itrf
        )
        # Inclusive: min_elevation is the lowest elevation still modelled, and the
        # option masks elevations *below* it. With a strict >, a sample sitting
        # exactly on the cut would be masked, and a pass whose maximum is exactly
        # the cut would be rejected as never in view.
        self.rfi_mask = self.rfi_elevation >= min_elevation
        self.rfi_mask_fine = np.repeat(self.rfi_mask, self.n_int_time, axis=-1)

        print(f"\nRFI signal masked below {min_elevation} deg elevation")
        for norad_id, mask, el in zip(self.norad_ids, self.rfi_mask, self.rfi_elevation):
            if not mask.any():
                never_up = (
                    f"Satellite {norad_id} is never above {min_elevation} deg "
                    f"elevation (it peaks at {el.max():.1f} deg), so its RFI "
                    "signal is fully masked"
                )
                if require_in_view:
                    raise ValueError(
                        f"{never_up}. Remove it from the trajectory component's "
                        "norad_ids or lower its min_elevation_deg."
                    )
                print(f"Warning: {never_up} and comes back as zero.")
                continue
            print(
                f"{norad_id}: {100 * mask.mean():5.1f} % of times in view "
                f"(elevation {el.min():.1f} to {el.max():.1f} deg)"
            )

    def set_noise(self, noise, require: bool = True):
        """Override the noise read from the MS's ``SIGMA_SPECTRUM``/``SIGMA``.

        Accepts a scalar, which applies to every visibility, or a path to an
        ``.npz`` carrying ``sigma_bl_freq`` (per baseline and channel),
        ``sigma_bl`` (per baseline) or ``s_ant`` (per antenna) -- for a noise
        measured out of band. ``None`` keeps the MS estimate, and is the only
        value that does.

        This is also where an MS with no usable noise column becomes an error.
        The read defers that (``read_ms`` returns no noise and says why) so that
        an override gets its turn first: a noise given here is exactly the answer
        to an MS that carries none, and stopping in the reader would make the
        recovery unreachable.

        A file's values are checked twice: once as read, in float64, and again
        after conversion to the precision the run works in, which single
        precision can turn into a zero or an infinity.

        ``require=False`` lets a still-unset noise through instead of stopping.
        It is for the one caller that is not inference: the matched-filter
        light-curve extractor can still measure the curves without a noise, it
        simply cannot put an error bar on them, and it says so. Nothing that
        divides by the noise may use it -- a likelihood cannot be weighted by a
        noise that is not there -- so the default is to stop. Only the *absence*
        is permitted: an override that is given is validated exactly as strictly
        either way.
        """

        if noise is not None:
            if isinstance(noise, str):
                sigma = read_noise_file(
                    noise,
                    self.n_bl,
                    np.asarray(self.a1),
                    np.asarray(self.a2),
                    n_freq=self.n_freq,
                )
                # Re-checked *after* the conversion, not only as read: the file is
                # validated in float64 but jnp.asarray works at the run's
                # precision, and under single precision 1e-50 underflows to zero
                # and 1e40 overflows to infinity. A zero noise divides the
                # likelihood by nothing, so a file that cannot survive the trip
                # to the device is an error rather than a silent re-weighting.
                converted = jnp.asarray(sigma)
                on_device = np.asarray(converted)
                degenerate = ~(np.isfinite(on_device) & (on_device > 0))

                if degenerate.any():
                    raise ValueError(
                        f"data.noise_jy = {noise!r}: {int(degenerate.sum())} of "
                        f"{sigma.size} values are positive and finite in the file "
                        f"but not after conversion to {converted.dtype} -- they "
                        "underflow to zero or overflow to infinity at this run's "
                        "precision. Set model.precision to 'double', or give the "
                        "noise in units it can hold."
                    )

                self.noise = converted
                self.noise_scalar = representative_sigma(sigma)
            else:
                # `noise: true` is YAML for a switch and this option is not one,
                # but float(True) is 1.0 -- so without this the run would proceed
                # on a uniform 1 Jy noise nobody wrote down, plausible enough to
                # go unnoticed. Caught before float() so `false` is reported as
                # the same mistake rather than as a non-positive number.
                if isinstance(noise, bool):
                    raise ValueError(
                        f"data.noise_jy = {noise!r} is neither a number nor a path to "
                        "an .npz of noise values. Give a positive number in Jy, a "
                        "path to an .npz, or leave it null to use the MS's own "
                        "estimate."
                    )

                # Zero noise is not a noise: it divides the likelihood by
                # nothing. Refused rather than read as "no override", which is
                # not what a user writing `noise: 0` could have meant either.
                try:
                    value = float(noise)
                except (TypeError, ValueError) as err:
                    raise ValueError(
                        f"data.noise_jy = {noise!r} is neither a number nor a path to "
                        "an .npz of noise values."
                    ) from err

                if not np.isfinite(value) or value <= 0:
                    raise ValueError(
                        f"data.noise_jy = {noise!r} is not a usable noise. Give a "
                        "positive number in Jy, a path to an .npz, or leave it "
                        "null to use the MS's own estimate."
                    )

                self.noise = value
                self.noise_scalar = value

        # Nothing that weights by the noise can run without one, and nothing
        # invents one: every such consumer of self.noise sits after this point.
        if self.noise is None and require:
            raise ValueError(
                "The MS partition has neither a usable SIGMA_SPECTRUM nor a "
                "readable SIGMA column, so it carries no noise estimate at all; "
                "set data.noise_jy explicitly."
            )

    def apply_gain_table(self, gain_table):
        """Divide externally-solved gains out of the data and the noise, once.

        ``data.gain_table`` names a CASA calibration table -- from
        ``flux-calibrate``, ``gaincal``, or any standard tool -- or an ordered
        list of them. Applying them here rather than inside the model means the
        gains are applied once at read time instead of on every forward pass,
        and everything downstream (priors, RFI/AST models, chi^2, and the
        results written back to the MS) lives in one frame: the calibrated one.
        That retires the manual "scale the noise by k and ``GPVisAst.std_jy`` by
        k" workaround -- by k, not k^2, since std is a standard deviation in Jy
        and scales with the data rather than with its square.

        The noise is carried with the data -- ``sigma_cal = sigma / |g_p
        conj(g_q)|`` -- which is the point of using a table rather than scaling
        the data by hand: get this wrong and chi^2 is off by |g|^2. It is
        therefore resolved onto the visibilities first, since a gain that varies
        over frequency or time makes a scalar or per-baseline noise vary with
        them too.

        Each table is placed on this observation's grid before the product is
        formed, and how that is done -- amplitude and unwrapped phase, bridging
        flagged solutions, holding the edge value beyond the solved range -- is
        :mod:`tabascal.gain_table`'s subject. A visibility no table could supply
        a gain for is flagged rather than divided by a number nobody solved.
        """

        self.gain_table = normalise_gain_tables(gain_table)
        self.gain_flags = None

        if not self.gain_table:
            return

        # A caltable's TIME is a copy of the MS's, so the match is made on
        # times_mjd -- the MS's own column, converted in unit only and still on
        # the scale the column declares -- and never on times_jd, which the
        # reader has normalised to UTC. Declared frame to declared frame is
        # exact; on a TAI-declared MS the UTC coordinate is 37 s away, four
        # orders of magnitude past the matching tolerance. In float64, since an
        # MJD second in float32 is coarser than an integration.
        times_sec = np.asarray(self.times_mjd, dtype=np.float64) * DAY_SECS

        gains, dead = gains_from_tables(
            self.gain_table, times_sec, self.freqs, n_ant=self.n_ant
        )

        # The whole placement is host-side numpy in float64, whatever precision
        # the run works in: it happens once, and it sets the calibration scale
        # every number downstream is expressed in.
        a1, a2 = np.asarray(self.a1), np.asarray(self.a2)
        g_bl = baseline_gains(gains, a1, a2)
        bad = dead[a1] | dead[a2]
        # Unity where there is no calibration, so that nothing downstream divides
        # by a NaN; those visibilities are flagged below instead.
        g_bl = np.where(bad, 1.0, g_bl)

        self.vis_obs = self.vis_obs / jnp.asarray(g_bl)

        if self.noise is not None:
            # Broadcast before dividing: a scalar or per-baseline sigma is
            # resolved over frequency and time by a gain that varies over them,
            # so the result is legitimately three-dimensional.
            noise = broadcast_to_vis(self.noise, self.vis_obs.shape)
            self.noise = jnp.asarray(noise) / jnp.abs(jnp.asarray(g_bl))
            self.noise_scalar = representative_sigma(self.noise)

        # Kept apart from self.flags: data.exclude_flagged decides whether the MS's own
        # flags are honoured, but an uncalibratable visibility is not data at
        # all and is excluded even when that is false. set_flags ORs it in.
        self.gain_flags = jnp.asarray(bad)

        print(
            f"\nApplied {len(self.gain_table)} gain table(s) to the data and the noise"
        )

        amp = np.abs(g_bl[~bad])
        if amp.size:
            print(
                f"  |g_p conj(g_q)|: p10/p50/p90 = {np.percentile(amp, 10):.4g} / "
                f"{np.median(amp):.4g} / {np.percentile(amp, 90):.4g}"
                f"  (data scaled by ~{1 / np.median(amp):.4g}x)"
            )
        if self.noise is not None:
            print(f"  calibrated noise: median {self.noise_scalar:.4g}")
        if bad.any():
            print(f"  {100 * bad.mean():.2f} % of visibilities have no gain (flagged)")

    def set_flags(self, include_flags: bool):
        """Derive the likelihood and estimator masks; ``ms_flags`` is left alone.

        ``flags`` is what the fit declines to touch and ``estimator_flags`` is
        what an estimator declines to measure from. Both are built here;
        ``ms_flags`` stays as the MS wrote it.
        """

        self.flags = (
            jnp.asarray(self.ms_flags)
            if include_flags
            else jnp.zeros_like(self.ms_flags, dtype=bool)
        )

        # A visibility with no valid gain was never calibrated, so it is excluded
        # even when data.exclude_flagged is false -- see apply_gain_table.
        if getattr(self, "gain_flags", None) is not None:
            self.flags = self.flags | self.gain_flags

        # Three masks, three questions. ms_flags: does something already know
        # this sample is bad? flags: does tabascal decline to fit it?
        # estimator_flags: is it a fair place to measure an amplitude from?
        # The third is the union of what is known bad, because an estimator
        # wants the cleanest sample there is -- and an uncalibratable
        # visibility, which apply_gain_table left in the raw frame under a
        # unity gain, is on a different flux scale from every calibrated one
        # beside it. Not the likelihood mask: data.exclude_flagged: false empties that
        # deliberately, and it would take the MS's knowledge with it.
        self.estimator_flags = jnp.asarray(self.ms_flags)
        if getattr(self, "gain_flags", None) is not None:
            self.estimator_flags = self.estimator_flags | self.gain_flags

        known = float(jnp.asarray(self.ms_flags).mean())
        excluded = float(self.flags.mean())
        print(f"\n{100 * excluded:.1f} % Data Flagged (Not Included in Likelihood)")
        if known and not include_flags:
            # Worth saying: the run is deliberately fitting data something else
            # marked bad, which is often the point, and the estimators that
            # want a clean sample still know which those are.
            print(
                f"{100 * known:.1f} % is flagged in the MS and is being fitted "
                "anyway (data.exclude_flagged: false)"
            )
        print()

    def read_ms_params(self, freq: float, corr: str, data_col: str):

        # Read off the config if there is one. This method is deliberately
        # callable unbound, on an object carrying nothing but an ms_path --
        # tests/test_noise.py does exactly that -- so the chunk is an optional
        # tuning knob here rather than a required attribute.
        run_cfg = getattr(self, "config", None)
        row_chunk = getattr(getattr(run_cfg, "data", None), "row_chunk", None)
        ms_params = read_ms(
            self.ms_path, freq, None, corr, data_col,
            row_chunk=row_chunk,
        )

        # The MS's phase centre, as read_ms converts it to J2000 from the frame
        # FIELD::PHASE_DIR declares, for every RFI component and estimator.
        self.phase_centre = {
            "ra": ms_params["ra"],
            "dec": ms_params["dec"],
        }
        self.dish_d = ms_params["dish_d"]
        self.ants_itrf = ms_params["ants_itrf"]
        self.vis_obs = ms_params["vis_obs"]
        self.uvw = ms_params["uvw"]
        # What the MS says is contaminated, kept whatever data.exclude_flagged decides to
        # do with it. The two are different questions: whether a sample is
        # known to be bad, and whether tabascal declines to fit it. A strong
        # emitter flagged by some other task is exactly the data tabascal is
        # here to recover, so it belongs in the likelihood -- but it is still
        # the wrong place to measure a clean sky amplitude from.
        self.ms_flags = ms_params["flags"]
        self.flags = ms_params["flags"]

        self.n_ant = ms_params["n_ant"]
        self.n_bl = ms_params["n_bl"]
        self.n_time = ms_params["n_time"]
        self.n_freq = ms_params["n_freq"]
        self.n_corr = ms_params["n_corr"]

        self.int_time = ms_params["int_time"]
        self.times = np.asarray(ms_params["times"])
        # The MS's own TIME column in days: the numbers it stores, on the scale
        # it declares, converted in unit only. Kept as read for matching external
        # tables on the MS's original time axis.
        self.times_mjd = np.asarray(ms_params["times_mjd"])
        # The instants those numbers name, normalised to UTC by the reader, which
        # is the scale everything downstream works on. The split retains the
        # original TIME precision through grids and physics.
        self.times_jd = JulianDate(ms_params["times_jd"])
        self.time_scale = ms_params["time_scale"]

        self.chan_width = ms_params["chan_width"]
        # Per channel as well as the scalar: a spectral window need not be
        # uniform, and anything asking whether a frequency falls inside a given
        # channel needs that channel's own width. See tabascal.ms.read_ms.
        self.chan_widths = np.asarray(ms_params["chan_widths"])
        self.freqs = np.asarray(ms_params["freqs"])

        # Shape (n_bl, n_freq) where the MS resolves the noise over the band,
        # (n_bl,) otherwise, and (n_bl, n_freq, n_time) / (n_bl, 1, n_time) where
        # the column varies over the observation. Every one of those broadcasts
        # onto vis_obs through noise.broadcast_to_vis, which is where the shape
        # is checked. noise_scalar is the one representative value for the
        # heuristics that genuinely need a single number; the likelihood and
        # chi^2 use the resolved array. None when the MS has no usable noise
        # column: set_noise, next, either overrides it or stops the run.
        self.noise = ms_params["noise"]
        self.noise_scalar = ms_params["noise_scalar"]
        self.a1 = ms_params["a1"]
        self.a2 = ms_params["a2"]

    def estimate_rfi_sampling(
        self,
        time_int_factor: float,
        min_time_bins: int,
        max_time_bins: int,
        min_divisors: int = 8,
        grid: Optional[str] = None,
    ):
        self.max_rfi_vis = np.max(np.abs(self.vis_obs))

        # The data-grid route (grid == "data", see components.rfi_grid)
        # integrates each cell in closed form and never forms a fine time grid,
        # so there is no sampling to estimate: one sample per cell, and none of
        # the fringe-rate work that sizes it.
        if grid == "data":
            self.time_sample_idxs, self.time_strides, self.n_int_time = (
                [np.arange(self.n_bl)], [1], 1
            )
            return

        # A satellite-free model has no RFI trajectory, so there is nothing to
        # derive a sub-integration sampling rate from: the fringe frequency whose
        # rate of change sets it is a property of the satellites. Skip the
        # position and fringe-frequency work rather than let it run on an empty
        # TLE set, where `fringe_freq` collapses to a 1-D empty array and the
        # reductions below fail with an opaque AxisError far from the cause.
        # One sample per integration is the floor, which is what no RFI needs.
        if self.n_rfi == 0:
            self.time_sample_idxs, self.time_strides, self.n_int_time = (
                get_strides_and_idxs(
                    np.ones(self.n_bl, dtype=int),
                    min_time_bins,
                    max_time_bins,
                    min_divisors,
                )
            )
            return

        jd_minute = 1 / (24 * 60)
        times_jd_coarse = self.times_jd[0] + np.arange(
            0.0, self.times_jd[-1] - self.times_jd[0] + jd_minute, jd_minute
        )
        # Satellite positions, GAST, antenna UVW and fringe frequencies are all
        # one-shot host-side setup, so always compute them in numpy/skyfield (f64):
        # faster than the jax path (no JIT compile) and accurate in both precisions.
        rfi_xyz = np.asarray(
            get_satellite_positions(self.orbit_records, times_jd_coarse)
        )

        ra, dec = tracked_radec(self.phase_centre, times_jd_coarse)
        gh0 = (gast_deg(times_jd_coarse) - ra) % 360

        ants_u = itrf_to_uvw_numpy(self.ants_itrf, gh0, dec)[:, :, 0]

        get_fringe_freq = lambda rfi_pos: calculate_fringe_frequency_numpy(
            times_jd_coarse,
            np.max(self.freqs),
            rfi_pos,
            self.ants_itrf,
            ants_u,
            dec,
        )
        # fringe_freq is shape (n_rfi, n_time_coarse, n_bl)
        fringe_freq = np.array([get_fringe_freq(rfi_pos) for rfi_pos in rfi_xyz])

        sample_freq_bl = (
            np.pi
            * np.max(np.abs(fringe_freq), axis=(0, 1))
            * np.sqrt(self.max_rfi_vis / (6 * self.noise_scalar))
        )
        n_int_times = np.ceil(time_int_factor * self.int_time * sample_freq_bl).astype(int)

        # time_sample_idxs and time_strides are only used in RiemannVisVariableFine
        self.time_sample_idxs, self.time_strides, self.n_int_time = (
            get_strides_and_idxs(
                n_int_times, min_time_bins, max_time_bins, min_divisors
            )
        )

    def _set_freqs_times(self):

        ns = [self.n_freq, self.n_time]
        ss_factors = [self.n_int_freq, self.n_int_time]
        run_cfg = getattr(self, "config", None)
        rfi_sig_cfg = (
            run_cfg.model.find_one(RFIGPConfig)
            if run_cfg is not None
            else None
        )
        pad_factors = [
            rfi_sig_cfg.freq_pad_factor if rfi_sig_cfg is not None else 2.0,
            rfi_sig_cfg.time_pad_factor if rfi_sig_cfg is not None else 2.0,
        ]
        # Apply the frequency offset/scale in host f64: domain_ss uses the
        # model's JAX precision, which cannot carry GHz frequencies in f32.
        unit_freqs, _ = domain_ss(
            ns, [1.0, 1.0], [0.0, 0.0], ss_factors, pad_factors
        )
        self.freqs_fine = self.freqs[0] + self.chan_width * np.asarray(
            unit_freqs, dtype=np.float64
        )
        # The same cropped grid as domain_ss, evaluated entirely in host f64:
        # even unit time offsets lose microseconds in f32 on a long observation.
        # The padding offset cancels the crop offset, including the periodic
        # crop at zero padding, whose first samples precede the first centre.
        unit_times = (np.arange(self.n_time * self.n_int_time, dtype=float)
                      - self.n_int_time // 2) / self.n_int_time
        self.times_fine = self.times[0] + self.int_time * unit_times
        self.n_freq_fine = len(self.freqs_fine)
        self.n_time_fine = len(self.times_fine)
        self.times_jd_fine = JulianDate(self.times_jd)[0] + secs_to_days(self.times_fine - self.times[0])

    def get_orbital_elements(self):
        """Build the orbital elements from the resolution preflight already made."""
        (
            self.elements,
            self.epoch_jd,
            self.norad_ids,
            self.orbit_records,
            self.n_rfi_real,
        ) = fetch_orbital_elements(resolution=self.tle_resolution)
        # Under sharding the fetch pads the source list to a multiple of the device
        # count by duplicating the last satellite. n_rfi_real is the pre-padding row
        # count reported by the fetch (not inferred from the id list, which would be
        # wrong if the real sources contain a repeated NORAD id); the RFI signal
        # components use it to keep only the padded dummy sources dark.
        self.n_rfi = len(self.norad_ids)
        if self.n_rfi > self.n_rfi_real:
            print(
                f"Padded {self.n_rfi_real} RFI sources to {self.n_rfi} "
                "(dark dummies) to divide evenly across devices."
            )


# The data-grid visibilities, zero at the start of every forward pass and made
# there rather than held in Model.state (see Model.__init__).
VIS_STATE_KEYS = ("vis_ast", "vis_rfi", "vis_obs")


class Model:

    def __init__(
        self,
        tab_config: TabConfig,
        component_list: Optional[Sequence[Any]] = None,
        likelihood: Callable = gaussian,
    ):

        self.noise = tab_config.noise
        self.n_rfi = tab_config.n_rfi
        self.likelihood = lambda pred, obs_data: likelihood(
            pred,
            obs_data,
            {
                "noise": broadcast_to_vis(tab_config.noise, tab_config.vis_obs.shape),
                "flags": tab_config.flags,
            },
        )

        if component_list is None:
            specs = tab_config.config.model.components
        else:
            specs = list(component_list)

        components = []
        for idx, entry in enumerate(specs):
            if isinstance(entry, Component):
                components.append(entry)
            elif isinstance(entry, ComponentSpec):
                components.append(entry.instantiate())
            else:
                components.append(_parse_component_entry(entry, idx).instantiate())
        self.components = components

        # The components chain through a shared state dict, each reading keys the
        # ones before it wrote. Check that against their declarations here, before
        # setup: an incomplete or mis-ordered list is then named at assembly rather
        # than surfacing as a traced KeyError inside the forward pass, with no
        # component to point at.
        validate_component_order(components, BASE_STATE_KEYS)

        for comp in components:
            comp.setup(tab_config)

        init_params = [comp.init_params_base for comp in components]
        self.init_params = {k: v for d in init_params for k, v in d.items()}

        state = [comp.state_outputs for comp in components]
        self.state = {k: v for d in state for k, v in d.items()}

        self.constants = {}
        for comp in components:
            for key, value in comp.build_constants().items():
                self.constants[f"{comp.prefix}/{key}"] = value

        # The data-grid visibilities start at zero in every forward pass: the
        # vis components add into vis_ast and vis_rfi and the gains overwrite
        # vis_obs. They are therefore not held as arrays -- the forward makes the
        # zeros inside the trace, where XLA folds them away. Held, each was a
        # full (n_bl, n_freq, n_time) array replicated on every device and fed
        # to every compiled step, which a sharded run cannot divide; the
        # components' own placeholders, left on the default device, were one
        # more copy each there. Only their shape and dtype are kept.
        vis = self.state["vis_obs"]
        self.vis_templates = {
            key: jax.ShapeDtypeStruct(vis.shape, vis.dtype) for key in VIS_STATE_KEYS
        }
        for key in VIS_STATE_KEYS:
            self.state.pop(key, None)
            for comp in components:
                if key in comp.state_outputs:
                    comp.state_outputs = {**comp.state_outputs, key: self.vis_templates[key]}

        self.state["rmse_ast"] = jnp.array([jnp.nan])
        self.state["rmse_rfi"] = jnp.array([jnp.nan])
        self.state["rmse_gains"] = jnp.array([jnp.nan])

        self.forward = self.build_forward()
        self.prob_model = self.build_prob_model()
        self._refine_init(tab_config.vis_obs)

    def _refine_init(self, vis_obs):
        """Let each component that refines its start do so, against the data."""
        refiners = [
            comp for comp in self.components
            if type(comp).refine_init is not Component.refine_init
        ]
        if not refiners:
            return
        from numpyro.infer.util import log_density

        prob_model, state, constants = self.prob_model, self.state, self.constants

        @jax.jit
        def loss(params):
            log_joint, _ = log_density(
                prob_model, (vis_obs,), {"state": state, "constants": constants}, params
            )
            return -log_joint

        for comp in refiners:
            self.init_params = comp.refine_init(self.init_params, loss)

    def build_forward(self):
        forwards = [comp.build_forward() for comp in self.components]
        n_rfi = self.n_rfi
        templates = self.vis_templates

        def forward(params, state, constants):

            # A state passed in with its own visibilities keeps them.
            zeros = {key: jnp.zeros(t.shape, t.dtype) for key, t in templates.items()}
            state = constrain_baselines({**zeros, **state}, VIS_STATE_KEYS)

            for sub_forward in forwards:
                state = sub_forward(params, state, constants)
                # Keep the per-RFI fine grids (rfi_A/rfi_phase -- the memory hogs)
                # pinned to the RFI sharding between components, so XLA never
                # materializes a replicated copy, and the visibilities split
                # over their baselines, so the work on them is divided between
                # the devices rather than repeated on each. No-op on a single
                # device.
                state = constrain_rfi_state(state, n_rfi)
                state = constrain_baselines(state, VIS_STATE_KEYS)

            return state

        return forward

    def build_set_params(self):
        set_params_functions = [comp.build_set_params() for comp in self.components]

        def set_params():
            params = {}

            for set_params in set_params_functions:
                params = set_params(params)

            return params

        return set_params

    def build_prob_model(self):

        set_params = self.build_set_params()
        forward = self.forward
        likelihood = self.likelihood

        def prob_model(obs_data=None, state=None, constants=None):

            params = set_params()

            state = forward(params, state, constants)

            numpyro.deterministic("rfi_phase", state["rfi_phase"])
            numpyro.deterministic("rfi_A", state["rfi_A"])
            # The data-grid route's third RFI input, which write.rfi_vis_per_sat
            # needs to re-evaluate AnalyticVis one source at a time.
            if "rfi_delay_poly_us" in state:
                numpyro.deterministic("rfi_delay_poly_us", state["rfi_delay_poly_us"])

            numpyro.deterministic("vis_rfi", state["vis_rfi"])
            numpyro.deterministic("vis_ast", state["vis_ast"])
            numpyro.deterministic("gains", state["gains"])
            numpyro.deterministic("vis_obs", state["vis_obs"])

            if obs_data is not None:
                likelihood(state["vis_obs"], obs_data)

            return state

        return prob_model
