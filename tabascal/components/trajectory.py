from tabascal.orbit import TLEError, get_tles_by_id
from satchecker_client.records import KIND_TLE, record_elements, record_kind
from tabascal.distributed import (
    make_global,
    padded_rfi_count,
    rfi_sharding,
    sharded_rfi_zeros,
    sharding_enabled,
)
from tabascal.dist import standard_normal
from tabascal.transform import affine_transform_full
from tabascal.interferometry import (
    get_rfi_path_numpy,
    get_rfi_phase,
    get_rfi_phase_numpy,
    itrf_to_uvw_numpy,
)
from tabascal.poly_interp import fine_offsets, fit_path
from tabascal.components import Component, assert_attr_shape
from tabascal.fft_gp import (
    knee_from_corr_scale,
    latent_to_signal,
    latent_to_signal_init,
    pow_spec_nd,
)
from tabascal.schema import (
    CutoffFloat,
    FloatGe1,
    PathFitConfig,
    PositiveFloat,
    PositiveInt,
    StrictConfigModel,
    StrictInt,
    TrajectoryConfig,
    _check_positive_float,
    _is_plain_ordered_sequence,
)
from tabascal.timing import measure_runtime
from tabascal.time import JulianDate, apparent_radec_of_date, gast_deg, secs_to_days, skyfield_time, timescale

from typing import Annotated, Literal, Optional, Tuple, Union
from pydantic import BeforeValidator, Field, model_validator

import sgp4jax
from sgp4jax import WGS72 as gravity
from sgp4jax._sgp4init import sgp4init

import jax
import jax.numpy as jnp
from jax import vmap, Array
import numpy as np
from numpy.typing import NDArray

from sgp4.api import WGS72, Satrec

from skyfield.api import Distance, wgs84
from skyfield.toposlib import ITRSPosition

from skyfield.api import EarthSatellite

#: Julian Date of 1949 December 31 00:00 UT, the epoch SGP4 counts days from.
_SGP4_EPOCH_JD = 2433281.5


def _earth_satellite(record, ts):
    """A Skyfield ``EarthSatellite`` for one orbit record, whichever kind it is.

    A TLE goes through Skyfield's line parser exactly as it always has, so
    nothing about the TLE path changes. An OMM has no lines to parse — that is
    the whole point of the format — so its element set is loaded straight into an
    ``sgp4.Satrec`` via ``sgp4init``, which is the entry point the sgp4 library
    provides for precisely this. Both end up as the same propagator over the same
    model; only the way the elements are read in differs.

    Units: ``sgp4init`` wants radians and rad/min, while OMM (and tabascal's
    element columns) use degrees and rev/day.

    ``ndot`` and ``nddot`` are passed as zero. SGP4 models drag through ``bstar``
    alone and never reads them during propagation — they exist in the TLE format
    for other consumers — so dropping them in the client costs nothing here.
    """
    if record_kind(record) == KIND_TLE:
        return EarthSatellite(record["TLE_LINE1"], record["TLE_LINE2"], ts=ts)

    elements = record_elements(record)
    satrec = Satrec()
    satrec.sgp4init(
        WGS72,
        "i",  # improved mode, matching what twoline2rv uses for the TLE path
        int(record["NORAD_CAT_ID"]),
        elements["EPOCH_JD"] - _SGP4_EPOCH_JD,
        float(elements["BSTAR"]),
        0.0,  # ndot: stored by the TLE format, unused by the propagator
        0.0,  # nddot: likewise
        float(elements["ECCENTRICITY"]),
        np.deg2rad(elements["ARG_OF_PERICENTER"]),
        np.deg2rad(elements["INCLINATION"]),
        np.deg2rad(elements["MEAN_ANOMALY"]),
        elements["MEAN_MOTION"] * 2.0 * np.pi / 1440.0,  # rev/day -> rad/min
        np.deg2rad(elements["RA_OF_ASC_NODE"]),
    )
    return EarthSatellite.from_satrec(satrec, ts)


def get_satellite_positions(records: list, times_jd: list):
    """ICRS positions of satellites, by propagating their orbit records over *times_jd*.

    Parameters
    ----------
    records : sequence of dict, length n_sat
        Orbit records — TLE or OMM — as resolved by :mod:`tabascal.orbit`.
    times_jd : Array (n_time,)
        Times to calculate positions at, in Julian date.

    Returns
    -------
    Array (n_sat, n_time, 3)
        Satellite positions over time, in metres.
    """

    ts = timescale()
    sf_times = skyfield_time(times_jd)

    sat_pos = np.array(
        [
            _earth_satellite(record, ts).at(sf_times).position.km.T * 1e3
            for record in records
        ]
    )

    return sat_pos


def get_satellite_elevations(orbit_records: list, times_jd, ants_itrf) -> NDArray:
    """Topocentric elevation of each satellite, as seen from the array centre.

    Parameters
    ----------
    orbit_records : list of dict (n_sat,)
        Resolved orbit records, as returned by :func:`fetch_orbital_elements`.
        Built into propagators by :func:`_earth_satellite`, so OMM records work
        here exactly as TLE ones do -- an OMM has no lines to hand a line parser.
    times_jd : Array (n_time,)
        Times to calculate elevations at in Julian date.
    ants_itrf : Array (n_ant, 3)
        Antenna positions in ITRF, in metres. The mean is taken as the site.

    Returns
    -------
    Array (n_sat, n_time)
        Satellite elevation above the horizon, in degrees.
    """

    times_jd = JulianDate(times_jd)
    ts = timescale()
    sf_times = skyfield_time(times_jd)

    # geographic_position_of needs an ICRF position, so evaluate the (time-independent)
    # geodetic site position of the array centre at an arbitrary time
    centre_itrf = np.mean(np.asarray(ants_itrf), axis=0)
    site = wgs84.geographic_position_of(
        ITRSPosition(Distance(m=centre_itrf)).at(sf_times[0])
    )

    elevation = np.stack(
        [
            (_earth_satellite(record, ts) - site).at(sf_times).altaz()[0].degrees
            for record in orbit_records
        ]
    )

    return elevation


class PhaseCalculationRFIFine(Component):

    requires_double = True
    required_inputs = {"rfi_xyz": ("n_rfi", "n_time_fine", 3)}
    output_shapes = {"rfi_phase": ("n_rfi", "n_ant", "n_freq_fine", "n_time_fine")}

    parameters = {}

    def setup(self, config):
        """All validation and error-prone operations here"""
        self.require_double(config)
        try:
            self.times_jd_fine = config.times_jd_fine
            self.ants_itrf = config.ants_itrf
            self.phase_centre = config.phase_centre
            self.freqs_fine = config.freqs_fine
            self.n_freq_fine = config.n_freq_fine
            self.n_rfi = config.n_rfi
            self.n_ant = config.n_ant
            self.n_time_fine = config.n_time_fine


            # Validate dimensions
            self._set_outputs()
            self._compute_ant_pos()
            self._validate_dimensions()

        except Exception as e:
            raise RuntimeError(f"{self.__class__.__name__} setup failed: {e}")

    def _compute_ant_pos(self):

        # Skyfield's ITRS-to-GCRS rotation, as FixedOrbitFine uses: sgp4jax.itrf_to_gcrf
        # takes the UTC date as UT1, which moves the array by up to DUT1 of rotation.
        self.ants_xyz = jnp.asarray(itrs_to_gcrs_sf(self.ants_itrf, self.times_jd_fine))
        self.ants_uvw = jnp.asarray(
            tracking_uvw(self.ants_itrf, self.times_jd_fine, self.phase_centre)
        )

    def _validate_dimensions(self):
        """Ensure all setup operations completed successfully"""

        ant_shape = (self.n_ant, self.n_time_fine, 3)

        assert_attr_shape(self, "ants_uvw", ant_shape)
        assert_attr_shape(self, "ants_xyz", ant_shape)
        assert_attr_shape(self, "freqs_fine", (self.n_freq_fine,))

    def build_set_params(self):

        def set_params(params):
            return params

        return set_params

    def build_constants(self):
        return {
            "ants_uvw": self.ants_uvw,
            "ants_xyz": self.ants_xyz,
            "freqs_fine": self.freqs_fine,
        }

    def build_forward(self):
        """Return pure, JIT-compatible function"""
        prefix = self.prefix

        def forward(params, state, constants):
            # Pure JAX operations only
            rfi_phase = get_rfi_phase(
                state["rfi_xyz"],
                constants[f"{prefix}/ants_uvw"],
                constants[f"{prefix}/ants_xyz"],
                constants[f"{prefix}/freqs_fine"],
            )
            state = {**state, "rfi_phase": rfi_phase}

            return state

        return forward
    
    def _set_outputs(self):

        # Fine-grid memory hog; under sharding each device only allocates its RFI shard.
        self.state_outputs = {
            "rfi_phase": sharded_rfi_zeros(
                (self.n_rfi, self.n_ant, self.n_freq_fine, self.n_time_fine), None
            ),
        }


class FixedOrbitConfig(TrajectoryConfig, PathFitConfig):
    """Configuration for :class:`FixedOrbit` (data-grid analytic RFI route)."""


class FixedOrbitFine(Component):

    Config = TrajectoryConfig

    required_inputs = {}  # No inputs needed
    output_shapes = {
        "rfi_xyz": ("n_rfi", "n_time_fine", 3),
        "rfi_phase": ("n_rfi", "n_ant", "n_freq_fine", "n_time_fine"),
    }

    # Add parameter specifications
    parameters = {}

    def setup(self, config):
        """All validation and error-prone operations here"""
        try:
            # Store only what's needed for forward computation
            self.orbit_records = config.orbit_records
            self.elements = config.elements
            self.epoch_jd = config.epoch_jd
            self.n_rfi = config.n_rfi
            self.n_ant = config.n_ant
            self.n_freq = config.n_freq
            self.n_time = config.n_time
            self.n_freq_fine = config.n_freq_fine
            self.n_time_fine = config.n_time_fine

            self.n_int_time = config.n_int_time
            self.n_int_freq = config.n_int_freq

            self.ants_itrf = config.ants_itrf
            self.phase_centre = config.phase_centre
            self.freqs = config.freqs
            self.times = config.times
            self.freqs_fine = config.freqs_fine
            self.times_fine = config.times_fine
            self.times_jd_fine = config.times_jd_fine

            # Do expensive setup operations once
            self._compute_rfi_phase()
            self._set_outputs()

            # Validate dimensions
            self._validate_dimensions()

        except Exception as e:
            raise RuntimeError(f"{self.__class__.__name__} setup failed: {e}")

    def build_set_params(self):

        def set_params(state):
            return state

        return set_params

    def build_constants(self):
        return {
            "rfi_xyz": self.rfi_xyz,
            "rfi_phase": self.rfi_phase,
        }

    def build_forward(self):
        """Return pure, JIT-compatible function"""
        prefix = self.prefix

        def forward(params, state, constants):
            rfi_xyz = constants[f"{prefix}/rfi_xyz"]
            rfi_phase = constants[f"{prefix}/rfi_phase"]
            return {**state, "rfi_xyz": rfi_xyz, "rfi_phase": rfi_phase}

        return forward

    def validate_and_test(self):
        """Call this before using in JIT context"""
        pass

    @measure_runtime
    def _compute_rfi_phase(self):

        self.rfi_xyz = np.asarray(
            get_satellite_positions(self.orbit_records, self.times_jd_fine)
        )

        self.ants_xyz = itrs_to_gcrs_sf(self.ants_itrf, self.times_jd_fine)

        # rfi_phase is one-shot setup producing a forward constant, so compute it in
        # numpy/skyfield (f64) in both precisions — faster than the jax path (no JIT
        # compile) and accurate. jnp.array casts to the active precision (f64/f32).
        self.ants_uvw = tracking_uvw(self.ants_itrf, self.times_jd_fine, self.phase_centre)
        # Fine-grid constant and the biggest array of this component: under sharding
        # it is created directly with the RFI-axis sharding so the full array only
        # ever exists in host numpy, never on a single device.
        rfi_phase_np = get_rfi_phase_numpy(
            self.rfi_xyz, self.ants_uvw, self.ants_xyz, self.freqs_fine
        )
        if sharding_enabled():
            dtype = jnp.zeros((), dtype=None).dtype  # match the active precision
            self.rfi_phase = make_global(rfi_phase_np.astype(dtype), rfi_sharding())
        else:
            self.rfi_phase = jnp.array(rfi_phase_np)

    def _set_outputs(self):

        self.state_outputs = {
            "rfi_xyz": self.rfi_xyz,
            "rfi_phase": self.rfi_phase,
        }

    def _validate_dimensions(self):
        """Ensure all setup operations completed successfully"""

        assert_attr_shape(self, "rfi_xyz", (self.n_rfi, self.n_time_fine, 3))
        assert_attr_shape(
            self,
            "rfi_phase",
            (self.n_rfi, self.n_ant, self.n_freq_fine, self.n_time_fine),
        )


class FixedOrbit(Component):
    """:class:`FixedOrbitFine` written on the data grid, with what rebuilds the fine phase.

    The same propagated positions and the same geometric delay -- the range
    from the source to each antenna plus the antenna's ``w``, over ``c`` -- but
    instead of the phase at every fine sample, two smaller constants:

    - ``rfi_phase`` ``(n_rfi, n_ant, n_freq, n_time)``: the phase at the channel
      and cell centres, reduced to a turn.
    - ``rfi_delay_poly_us`` ``(n_rfi, n_ant, n_time, FixedOrbit.path_order + 1)``: the
      geometric delay in microseconds relative to the array mean and its first
      ``FixedOrbit.path_order`` time derivatives at each cell centre, from a
      least-squares polynomial through ``FixedOrbit.path_nodes`` nodes spanning the cell
      (:func:`tabascal.poly_interp.fit_path`). Relative, because a term common
      to every antenna cancels in a baseline's phase difference, and what
      remains is small enough for float32 to carry across a cell -- the
      convention of the fine-grid route's ``rfi_delay_us`` (PR #144), with the
      sign that makes the phase ``2 pi f tau``.

    :class:`~tabascal.components.rfi_vis.AnalyticVis` integrates each cell from
    the two: the phase linear in frequency and a Taylor series in time.
    Everything is computed once here in float64, as :class:`FixedOrbitFine`
    does; a fixed orbit has no parameters, so none of it carries a gradient.

    The fine grid is never resolved, and nothing here reads its size. A
    degree-``path_order`` series about a cell's centre is settled by a handful of
    samples spanning that cell, so the path is propagated at ``FixedOrbit.path_nodes``
    nodes per cell. The fine-grid count climbs steeply with the array's extent --
    37, 59, 174, 1065 and 6570 samples per cell at 64, 128, 256, 384 and 512
    SKA-Low stations -- and the range calculation it feeds is ``(n_rfi, n_ant,
    n_time * n_int_time, 3)``, which is 361 GiB at 512 stations for the same four
    coefficients per cell. ``rfi_xyz`` is therefore the source position at each
    cell centre rather than at each fine sample, and ``rfi_xyz_nodes``
    ``(n_rfi, n_time, n_path_nodes, 3)`` the positions at the fit's nodes, which
    :class:`OrbitDeviation` moves and :class:`PhaseCalculationRFI` refits the
    phase and the delay polynomial through.
    """

    Config = FixedOrbitConfig

    required_inputs = {}
    output_shapes = {
        "rfi_xyz": ("n_rfi", "n_time", 3),
        "rfi_xyz_nodes": ("n_rfi", "n_time", "n_path_nodes", 3),
        "rfi_phase": ("n_rfi", "n_ant", "n_freq", "n_time"),
        "rfi_delay_poly_us": ("n_rfi", "n_ant", "n_time", "n_path"),
    }

    parameters = {}

    def setup(self, config):
        """All validation and error-prone operations here"""
        try:
            self.orbit_records = config.orbit_records
            self.n_rfi = config.n_rfi
            self.n_ant = config.n_ant
            self.n_freq = config.n_freq
            self.n_time = config.n_time

            self.ants_itrf = config.ants_itrf
            self.phase_centre = config.phase_centre
            self.freqs = np.asarray(config.freqs, dtype=np.float64)
            self.int_time = float(config.int_time)
            self.times_jd = JulianDate(config.times_jd)

            self.path_order = self.config.path_order
            self.n_path_nodes = self.config.effective_path_nodes

            self._compute_rfi_path()
            self._set_outputs()
            self._validate_dimensions()

        except Exception as e:
            raise RuntimeError(f"{self.__class__.__name__} setup failed: {e}")

    def build_set_params(self):

        def set_params(state):
            return state

        return set_params

    def build_constants(self):
        return {
            "rfi_xyz": self.rfi_xyz,
            "rfi_xyz_nodes": self.rfi_xyz_nodes,
            "rfi_phase": self.rfi_phase,
            "rfi_delay_poly_us": self.rfi_delay_poly_us,
        }

    def build_forward(self):
        """Return pure, JIT-compatible function"""
        prefix = self.prefix

        def forward(params, state, constants):
            return {
                **state,
                "rfi_xyz": constants[f"{prefix}/rfi_xyz"],
                "rfi_xyz_nodes": constants[f"{prefix}/rfi_xyz_nodes"],
                "rfi_phase": constants[f"{prefix}/rfi_phase"],
                "rfi_delay_poly_us": constants[f"{prefix}/rfi_delay_poly_us"],
            }

        return forward

    def validate_and_test(self):
        """Call this before using in JIT context"""
        pass

    @measure_runtime
    def _compute_rfi_path(self):

        # The path at the fit's nodes, the same way FixedOrbitFine forms it at the
        # fine samples. The nodes are laid out like a cell's fine samples --
        # fine_offsets puts the cell's own sample at index n // 2, at offset
        # zero -- so the centre node is the expansion point exactly, and the
        # node times at that offset are the data-grid times themselves.
        dt = fine_offsets(self.n_path_nodes, self.int_time)  # (n_nodes,), seconds
        times_jd_nodes = (self.times_jd[:, None] + secs_to_days(dt)[None, :]).ravel()
        rfi_xyz_nodes = np.asarray(
            get_satellite_positions(self.orbit_records, times_jd_nodes)
        )
        ants_xyz = itrs_to_gcrs_sf(self.ants_itrf, times_jd_nodes)
        ants_uvw = tracking_uvw(self.ants_itrf, times_jd_nodes, self.phase_centre)
        # The geometric delay at the nodes, in microseconds, with the sign that
        # makes the phase 2 pi f tau -- as FixedOrbitFine's phase and the fine-grid
        # route's rfi_delay_us (PR #144) have it.
        c = 299792458.0
        delay_nodes = -get_rfi_path_numpy(rfi_xyz_nodes, ants_uvw, ants_xyz) / c * 1e6
        # (n_rfi, n_ant, n_time * n_nodes), microseconds
        # The source position at each cell centre: the data-grid counterpart of
        # FixedOrbitFine's fine-grid rfi_xyz, and all the data grid has a use for.
        self.rfi_xyz_nodes = rfi_xyz_nodes.reshape(self.n_rfi, self.n_time, self.n_path_nodes, 3)
        self.rfi_xyz = self.rfi_xyz_nodes[:, :, self.n_path_nodes // 2]

        # The phase is reduced from the full delay, but the polynomial is of the
        # delay *relative to the array mean* at each sample: a term common to
        # every antenna cancels in the phase difference a baseline sees, and
        # what is left -- microseconds, tens of nanoseconds per second -- is
        # what a float32 kernel can carry across a cell to a fraction of a turn.
        # The full delay's change across a cell is ~1e4 wavelengths.
        delay_diff = delay_nodes - delay_nodes.mean(axis=1, keepdims=True)

        # One polynomial per cell through its nodes, at their nominal offsets
        # from the cell centre. The times the positions were actually
        # propagated at jitter about those -- the float64 JD resolves ~20 us --
        # but a sample's jitter is the same for every antenna, so it cancels in
        # the phase *difference* a visibility sees, to a fraction of a
        # millimetre of differential path.
        cells = delay_diff.reshape(self.n_rfi, self.n_ant, self.n_time, self.n_path_nodes)
        rfi_delay_poly_us = fit_path(cells, dt, self.path_order)
        # (n_rfi, n_ant, n_time, n_path)

        # The reduced phase at the channel and cell centres, in float64, from
        # the full delay at the cell's own sample: the unreduced phase is ~1e6
        # turns, which is why the kernel is handed this and the delay's change
        # separately rather than left to form it. MHz times microseconds is
        # cycles; reduced to a turn, it is FixedOrbitFine's phase at that sample.
        centre = delay_nodes.reshape(self.n_rfi, self.n_ant, self.n_time, self.n_path_nodes)[
            ..., self.n_path_nodes // 2
        ]
        turns = (self.freqs[None, None, :, None] / 1e6) * centre[:, :, None, :]
        rfi_phase = 2.0 * np.pi * (turns % 1)
        # (n_rfi, n_ant, n_freq, n_time)

        if sharding_enabled():
            dtype = jnp.zeros((), dtype=None).dtype  # match the active precision
            self.rfi_phase = make_global(rfi_phase.astype(dtype), rfi_sharding())
            self.rfi_delay_poly_us = make_global(rfi_delay_poly_us.astype(dtype), rfi_sharding())
        else:
            self.rfi_phase = jnp.array(rfi_phase)
            self.rfi_delay_poly_us = jnp.array(rfi_delay_poly_us)
        self.n_path = self.rfi_delay_poly_us.shape[-1]

    def _set_outputs(self):

        self.state_outputs = {
            "rfi_xyz": self.rfi_xyz,
            "rfi_xyz_nodes": self.rfi_xyz_nodes,
            "rfi_phase": self.rfi_phase,
            "rfi_delay_poly_us": self.rfi_delay_poly_us,
        }

    def _validate_dimensions(self):
        """Ensure all setup operations completed successfully"""

        assert_attr_shape(self, "rfi_xyz", (self.n_rfi, self.n_time, 3))
        assert_attr_shape(
            self, "rfi_xyz_nodes", (self.n_rfi, self.n_time, self.n_path_nodes, 3)
        )
        assert_attr_shape(
            self, "rfi_phase", (self.n_rfi, self.n_ant, self.n_freq, self.n_time)
        )
        assert_attr_shape(
            self, "rfi_delay_poly_us", (self.n_rfi, self.n_ant, self.n_time, self.n_path)
        )


def _gcrf_positions_split(sats, whole, fraction):
    """The LEO batch propagator with split dates, including its frame rotation."""
    def propagate(sat, jd, fr):
        r, v, _ = sgp4jax.propagate_jd_leo(sat, jd, fr)
        return sgp4jax.teme_to_gcrf(r, v, jd, fr)

    return vmap(vmap(propagate, (None, 0, 0)), (0, None, None))(
        sats, whole, fraction
    )


class NoDragOrbitFine(Component):

    Config = TrajectoryConfig
    requires_double = True
    required_inputs = {}  # No inputs needed
    output_shapes = {
        "rfi_xyz": ("n_rfi", "n_time_fine", 3),
        "elements": ("n_rfi", 6),  # Also output elements for downstream use
    }

    # Add parameter specifications
    parameters = {"rfi_orbit_base": ("n_rfi", 6)}

    def setup(self, config):
        """All validation and error-prone operations here"""
        self.require_double(config)
        try:
            # Store only what's needed for forward computation
            self.times_jd = config.times_jd
            self.times_jd_fine = config.times_jd_fine
            self.n_time_fine = config.n_time_fine

            self.n_rfi = config.n_rfi
            self.ric_cov = jnp.diag(jnp.array([0.73, 1.31, 0.54, 0.1, 0.1, 0.1])**2)/1e4

            # Reuse the resolution the preflight check already made and enforced
            # coverage on: re-resolving here could reach a different satellite set
            # from the one the run was checked against, and would repeat the
            # provider work. Falls back to resolving when there is no preflight
            # (standalone component use and tests).
            self.elements, epoch_jd, self.norad_ids, tles = fetch_standard_orbital_elements(
                config.times_jd,
                config.norad_ids,
                extra_orbit_dir=getattr(config, "extra_orbit_dir", None),
                extra_orbit_max_age_days=getattr(config, "extra_orbit_max_age_days", None),
                resolution=getattr(config, "tle_resolution", None),
            )
            self.bstar = self.elements[:, 0]
            self.elements = self.elements[:, 1:] # Remove the bstar drag element
            self.sat_epoch = epoch_jd - 2433281.5
            self.epoch_jd_whole = jnp.floor(epoch_jd)
            self.epoch_jd_frac = epoch_jd - self.epoch_jd_whole

            # Do expensive setup operations once
            self._compute_prior_params()
            self._compute_init_params()
            self._set_outputs()

            # Validate dimensions
            self._validate_dimensions()

        except Exception as e:
            raise RuntimeError(f"{self.__class__.__name__} setup failed: {e}")

    
    def sats_init(self, elements):

        def sat_init(sat_epoch, bstar, ecco, argpo, inclo, mo, no_kozai, nodeo, jdsatepoch, jdsatepochF):
            sat_rec = sgp4init(
                gravity, sat_epoch, 
                bstar,
                0.0, 0.0,  # ndot, nddot (fixed)
                ecco, argpo, inclo, mo, no_kozai, nodeo,
                jdsatepoch, jdsatepochF,
            )

            return sat_rec

        inclo, nodeo, ecco, argpo, mo, no_kozai = elements.T

        sats = vmap(sat_init)(
            self.sat_epoch, 
            self.bstar,
            ecco, 
            argpo, 
            inclo, 
            mo, 
            no_kozai, 
            nodeo, 
            self.epoch_jd_whole, 
            self.epoch_jd_frac
        )

        return sats

    def build_set_params(self):
        n_rfi = self.n_rfi

        def set_params(state):

            state["rfi_orbit_base"] = standard_normal("rfi_orbit_base", (n_rfi, 6))

            return state

        return set_params

    def build_constants(self):
        return {
            "times_jd_whole": JulianDate(self.times_jd_fine).whole,
            "times_jd_fraction": JulianDate(self.times_jd_fine).fraction,
            "L_rfi_orbit": self.L_rfi_orbit,
            "mu_rfi_orbit": self.mu_rfi_orbit,
        }

    def build_forward(self):
        """Return pure, JIT-compatible function"""
        prefix = self.prefix
        forward_transform = self.forward_transform
        sats_init = self.sats_init

        def forward(params, state, constants):
            # Pure JAX operations only
            L_orbit = constants[f"{prefix}/L_rfi_orbit"]
            mu_orbit = constants[f"{prefix}/mu_rfi_orbit"]

            elements = forward_transform(params["rfi_orbit_base"], L_orbit, mu_orbit)

            sats = sats_init(elements)
            rfi_xyz, _ = _gcrf_positions_split(
                sats, constants[f"{prefix}/times_jd_whole"],
                constants[f"{prefix}/times_jd_fraction"],
            )
            rfi_xyz = rfi_xyz * 1e3

            state = {**state, "elements": elements, "rfi_xyz": rfi_xyz}

            return state

        return forward

    def validate_and_test(self):
        """Call this before using in JIT context"""
        pass

    def _compute_prior_params(self):

        sats = self.sats_init(self.elements)    
        kepler_cov = vmap(sgp4jax.cov_ric_to_elements, (None, 0, 0, 0))(self.ric_cov, sats, self.epoch_jd_whole, self.epoch_jd_frac)

        self.L_rfi_orbit = vmap(jnp.linalg.cholesky)(kepler_cov)
        self.mu_rfi_orbit = self.elements

    def _set_outputs(self):

        self.state_outputs = {
            "elements": jnp.zeros((self.n_rfi, 6)),
            "rfi_xyz": jnp.zeros((self.n_rfi, self.n_time_fine, 3)),
        }

    def forward_transform(self, base_params, L, mu):

        params = vmap(affine_transform_full)(base_params, L, mu)

        return params

    def inv_transform(self, params, L, mu):

        base_params = vmap(jnp.linalg.solve)(L, params - mu)

        return base_params

    def _compute_init_params(self):

        self.init_rfi_orbit = self.mu_rfi_orbit

        self.init_rfi_orbit_base = self.inv_transform(
            self.init_rfi_orbit, self.L_rfi_orbit, self.mu_rfi_orbit
        )

        self.init_params = {"rfi_orbit": self.init_rfi_orbit}
        self.init_params_base = {"rfi_orbit_base": self.init_rfi_orbit_base}

    def _validate_dimensions(self):
        """Ensure all setup operations completed successfully"""

        orbit_shape = (self.n_rfi, 6)

        assert_attr_shape(self, "mu_rfi_orbit", orbit_shape)
        assert_attr_shape(self, "L_rfi_orbit", (self.n_rfi, 6, 6))
        assert_attr_shape(self, "init_rfi_orbit", orbit_shape)
        assert_attr_shape(self, "init_rfi_orbit_base", orbit_shape)


class OrbitFine(Component):

    Config = TrajectoryConfig
    requires_double = True
    required_inputs = {}  # No inputs needed
    output_shapes = {
        "rfi_xyz": ("n_rfi", "n_time_fine", 3),
        "elements": ("n_rfi", 7),  # Also output elements for downstream use
    }

    # Add parameter specifications
    parameters = {"rfi_orbit_base": ("n_rfi", 7)}

    def setup(self, config):
        """All validation and error-prone operations here"""
        self.require_double(config)
        try:
            # Store only what's needed for forward computation
            self.times_jd = config.times_jd
            self.times_jd_fine = config.times_jd_fine
            self.n_time_fine = config.n_time_fine

            self.n_rfi = config.n_rfi
            self.ric_cov = jnp.diag(jnp.array([0.73, 1.31, 0.54, 0.1, 0.1, 0.1])**2)/1e4

            # Reuse the resolution the preflight check already made and enforced
            # coverage on: re-resolving here could reach a different satellite set
            # from the one the run was checked against, and would repeat the
            # provider work. Falls back to resolving when there is no preflight
            # (standalone component use and tests).
            self.elements, epoch_jd, self.norad_ids, tles = fetch_standard_orbital_elements(
                config.times_jd,
                config.norad_ids,
                extra_orbit_dir=getattr(config, "extra_orbit_dir", None),
                extra_orbit_max_age_days=getattr(config, "extra_orbit_max_age_days", None),
                resolution=getattr(config, "tle_resolution", None),
            )
            self.sat_epoch = epoch_jd - 2433281.5
            self.epoch_jd_whole = jnp.floor(epoch_jd)
            self.epoch_jd_frac = epoch_jd - self.epoch_jd_whole


            # Do expensive setup operations once
            self._compute_prior_params()
            self._compute_init_params()
            self._set_outputs()

            # Validate dimensions
            self._validate_dimensions()

        except Exception as e:
            raise RuntimeError(f"{self.__class__.__name__} setup failed: {e}")
    
    def sats_init(self, elements):

        def sat_init(sat_epoch, bstar, ecco, argpo, inclo, mo, no_kozai, nodeo, jdsatepoch, jdsatepochF):
            sat_rec = sgp4init(
                gravity, sat_epoch, 
                bstar,
                0.0, 0.0,  # ndot, nddot (fixed)
                ecco, argpo, inclo, mo, no_kozai, nodeo,
                jdsatepoch, jdsatepochF,
            )

            return sat_rec

        bstar, inclo, nodeo, ecco, argpo, mo, no_kozai = elements.T

        sats = vmap(sat_init)(
            self.sat_epoch, 
            bstar,
            ecco, 
            argpo, 
            inclo, 
            mo, 
            no_kozai, 
            nodeo, 
            self.epoch_jd_whole, 
            self.epoch_jd_frac
        )

        return sats

    def build_set_params(self):
        n_rfi = self.n_rfi

        def set_params(state):

            state["rfi_orbit_base"] = standard_normal("rfi_orbit_base", (n_rfi, 7))

            return state

        return set_params

    def build_constants(self):
        return {
            "times_jd_whole": JulianDate(self.times_jd_fine).whole,
            "times_jd_fraction": JulianDate(self.times_jd_fine).fraction,
            "L_rfi_orbit": self.L_rfi_orbit,
            "mu_rfi_orbit": self.mu_rfi_orbit,
        }

    def build_forward(self):
        """Return pure, JIT-compatible function"""
        prefix = self.prefix
        forward_transform = self.forward_transform
        sats_init = self.sats_init

        def forward(params, state, constants):
            # Pure JAX operations only
            L_orbit = constants[f"{prefix}/L_rfi_orbit"]
            mu_orbit = constants[f"{prefix}/mu_rfi_orbit"]

            elements = forward_transform(params["rfi_orbit_base"], L_orbit, mu_orbit)

            sats = sats_init(elements)
            rfi_xyz, _ = _gcrf_positions_split(
                sats, constants[f"{prefix}/times_jd_whole"],
                constants[f"{prefix}/times_jd_fraction"],
            )
            rfi_xyz = rfi_xyz * 1e3

            state = {**state, "elements": elements, "rfi_xyz": rfi_xyz}

            return state

        return forward

    def validate_and_test(self):
        """Call this before using in JIT context"""
        pass

    def _compute_prior_params(self):

        sats = self.sats_init(self.elements)
        # kepler_cov shape: (n_rfi, 6, 6)
        kepler_cov = vmap(sgp4jax.cov_ric_to_elements, (None, 0, 0, 0))(self.ric_cov, sats, self.epoch_jd_whole, self.epoch_jd_frac)

        bstar_cov = 1e-6

        # Prepend a bstar row/column to each (6, 6) covariance → (n_rfi, 7, 7)
        def _prepend_bstar(cov_6x6):
            return jnp.block([
                [jnp.array([[bstar_cov]]), jnp.zeros((1, 6))],
                [jnp.zeros((6, 1)),        cov_6x6           ],
            ])

        kepler_cov = vmap(_prepend_bstar)(kepler_cov)  # (n_rfi, 7, 7)

        self.L_rfi_orbit = vmap(jnp.linalg.cholesky)(kepler_cov)
        self.mu_rfi_orbit = self.elements

    def _set_outputs(self):

        self.state_outputs = {
            "elements": jnp.zeros((self.n_rfi, 7)),
            "rfi_xyz": jnp.zeros((self.n_rfi, self.n_time_fine, 3)),
        }

    def forward_transform(self, base_params, L, mu):

        params = vmap(affine_transform_full)(base_params, L, mu)

        return params

    def inv_transform(self, params, L, mu):

        base_params = vmap(jnp.linalg.solve)(L, params - mu)

        return base_params

    def _compute_init_params(self):

        self.init_rfi_orbit = self.mu_rfi_orbit

        self.init_rfi_orbit_base = self.inv_transform(
            self.init_rfi_orbit, self.L_rfi_orbit, self.mu_rfi_orbit
        )

        self.init_params = {"rfi_orbit": self.init_rfi_orbit}
        self.init_params_base = {"rfi_orbit_base": self.init_rfi_orbit_base}

    def _validate_dimensions(self):
        """Ensure all setup operations completed successfully"""

        orbit_shape = (self.n_rfi, 7)

        assert_attr_shape(self, "mu_rfi_orbit", orbit_shape)
        assert_attr_shape(self, "L_rfi_orbit", (self.n_rfi, 7, 7))
        assert_attr_shape(self, "init_rfi_orbit", orbit_shape)
        assert_attr_shape(self, "init_rfi_orbit_base", orbit_shape)


#: The RIC axes, in the order the per-axis options and the deviation carry them.
RIC_AXES = ("radial", "in-track", "cross-track")


def _check_per_ric_axis(value) -> Tuple[float, float, float]:
    """Three positive numbers, one per RIC axis, from a list of three or one number for all."""
    if _is_plain_ordered_sequence(value) and getattr(value, "ndim", 1) == 0:
        value = value.item()
    if _is_plain_ordered_sequence(value):
        if hasattr(value, "ndim") and value.ndim != 1:
            raise ValueError(
                f"takes a 1-D list of 3 entries or a single number; got {value!r}"
            )
        items = value.tolist() if hasattr(value, "tolist") else list(value)
        if len(items) != 3:
            raise ValueError(
                f"takes 3 entries, one per axis in the order {list(RIC_AXES)}, or a "
                f"single number for all three; got {len(items)}: {value!r}"
            )
        return tuple(_check_positive_float(v) for v in items)
    return (_check_positive_float(value),) * 3


PerRICAxis = Annotated[Tuple[float, float, float], BeforeValidator(_check_per_ric_axis)]


def ric_basis(rfi_xyz: Array, times: Array) -> Array:
    """The radial, in-track and cross-track unit vectors along each satellite's path.

    Parameters
    ----------
    rfi_xyz : Array (n_rfi, n_time, 3)
        Positions in an inertial frame (GCRS), in metres.
    times : Array (n_time,)
        Their times, in seconds; at least two.

    Returns
    -------
    Array (n_rfi, n_time, 3, 3)
        The rotation from RIC to that frame: column ``j`` is the ``j``-th RIC axis,
        so ``basis @ d_ric`` is the offset ``d_ric`` written in the frame.

    The velocity is a central difference of the positions (one-sided at the ends),
    since the fixed orbits output none. Radial is along ``r``, cross-track along
    ``r x v`` and in-track ``c x r``, so only the orbital plane the difference spans
    orients the basis, and the difference's error along the track turns no axis.
    """
    vel = jnp.gradient(rfi_xyz, times, axis=1)
    r_hat = rfi_xyz / jnp.linalg.norm(rfi_xyz, axis=-1, keepdims=True)
    h = jnp.cross(rfi_xyz, vel)
    c_hat = h / jnp.linalg.norm(h, axis=-1, keepdims=True)
    i_hat = jnp.cross(c_hat, r_hat)
    return jnp.stack([r_hat, i_hat, c_hat], axis=-1)


class OrbitDeviationConfig(StrictConfigModel):
    """Configuration for :class:`OrbitDeviation`."""

    std_m: PerRICAxis = Field(
        default=(100.0, 1000.0, 300.0),
        description=(
            "Prior standard deviation of the offset on the (radial, in-track, "
            "cross-track) axes, in metres, or one number for all three. The default is "
            "the scale of a LEO TLE's error near its epoch, largest along the track."
        ),
    )
    corr_time_s: Union[PerRICAxis, Literal["half_duration"]] = Field(
        default="half_duration",
        description=(
            "Time, in seconds, over which the offset stays correlated, per RIC axis or "
            "one number for all three: the knee of each axis's power spectrum. "
            "'half_duration' uses half the observation."
        ),
    )
    gamma: PositiveFloat = Field(
        default=5.0,
        description="Power-law roll-off exponent past the knee, shared by the three axes.",
    )
    cutoff: CutoffFloat = Field(
        default=1e-6,
        description=(
            "Relative power below which a time mode is dropped from the latent grid; "
            "the retained spectrum is re-normalised after the cut."
        ),
    )
    time_pad_factor: FloatGe1 = Field(
        default=2.0,
        description="Zero-padding factor along the time axis of the Fourier domain (>= 1).",
    )


class OrbitDeviation(Component):
    """A Gaussian-process offset of each satellite from its orbit, in its RIC frame, on the data grid.

    The orbit places each satellite on the path its orbit record propagates
    to. Where that path is wrong by more than a fraction of a fringe, the RFI
    phase is wrong with it, and only a complex amplitude can take up the
    difference. This component moves each satellite off the upstream
    ``rfi_xyz_nodes`` -- :class:`FixedOrbit`'s positions at the nodes its delay
    polynomial is fitted through -- by ``R(t) d(t)``: ``d`` is one real Gaussian
    process in time per satellite per radial, in-track and cross-track axis, and
    ``R(t)`` the rotation from that frame to the GCRS the positions are in
    (:func:`ric_basis`).

    It runs between the orbit and the phase calculation,
    ``trajectory.FixedOrbit`` -> ``trajectory.OrbitDeviation`` ->
    ``trajectory.PhaseCalculationRFI``, which the dependency sort arranges
    whatever order they are listed in.

    Each axis's prior is the same Fourier GP the RFI amplitude uses
    (:mod:`tabascal.fft_gp`), in the real signal space: the data-grid time axis
    padded by ``time_pad_factor``, with the spectrum normalised so the deviation
    has standard deviation ``std_m`` metres on that axis. The nodes sit on a
    regular grid ``int_time / n_path_nodes`` apart, laid out as a fine grid of
    ``n_path_nodes`` samples per cell, so the GP is supersampled onto them. The
    three axes share one latent grid, the modes the shortest ``corr_time_s``
    keeps. It starts at zero deviation, which reproduces the orbit exactly.

    The orbit's ``rfi_phase`` and ``rfi_delay_poly_us`` are stale once the
    satellites move, so the model must also hold a phase calculation (see
    ``invalidates``). ``rfi_xyz`` is rewritten as the moved cell centres and
    ``rfi_orbit_dev`` is the deviation there, ``(n_rfi, n_time, 3)``.
    """

    requires_double = True
    required_inputs = {"rfi_xyz_nodes": ("n_rfi", "n_time", "n_path_nodes", 3)}
    output_shapes = {
        "rfi_xyz_nodes": ("n_rfi", "n_time", "n_path_nodes", 3),
        "rfi_xyz": ("n_rfi", "n_time", 3),
        "rfi_orbit_dev": ("n_rfi", "n_time", 3),
    }
    invalidates = ("rfi_phase", "rfi_delay_poly_us")

    Config = OrbitDeviationConfig

    parameter_shapes = {"rfi_orbit_dev_base": ("n_rfi", 3, "n_k_time_dev")}

    def setup(self, config):
        """All validation and error-prone operations here"""
        self.require_double(config)
        try:
            self.std = list(self.config.std_m)
            corr_time = self.config.corr_time_s
            if corr_time == "half_duration":
                extent = float(np.max(config.times) - np.min(config.times))
                corr_time = ((extent if extent > 0.0 else float(config.int_time)) / 2,) * 3
            self.corr_time = list(corr_time)
            self.gamma = self.config.gamma
            self.cutoff = self.config.cutoff
            self.time_pad_factor = self.config.time_pad_factor

            self.n_rfi = config.n_rfi
            self.n_time = config.n_time
            self.int_time = float(config.int_time)
            times = np.asarray(config.times, dtype=np.float64)
            # Relative to the first sample: only differences enter the basis.
            self.times = times - times[0]

            self._compute_gp_params()
            self._compute_init_params()
            self._set_outputs()

        except Exception as e:
            raise RuntimeError(f"{self.__class__.__name__} setup failed: {e}")

    def _gp_init(self, n_nodes: int):
        """``latent_to_signal_init`` onto ``n_nodes`` nodes per cell: the latent
        grid does not depend on the count, only the pads and crop onto it do."""
        return latent_to_signal_init(
            [self.n_time],
            [self.int_time],
            [self.time_pad_factor],
            [n_nodes],
            1.0,
            [max(self.k0s)],
            [self.gamma],
            self.cutoff,
            signal_type="real",
        )

    def _compute_gp_params(self):

        # One latent grid for all three axes: the cut of the broadest spectrum,
        # which with a shared gamma is the shortest correlation time's.
        self.k0s = [float(knee_from_corr_scale(t)) for t in self.corr_time]
        _, self.ks, _, _ = self._gp_init(1)
        # Each axis's own spectrum on that grid, normalised so the deviation's
        # variance, sum(P) for Hartley coefficients, is std**2.
        pk_axes = jnp.stack(
            [pow_spec_nd(self.ks, 1.0, [k0], [self.gamma]) for k0 in self.k0s]
        )
        pk_axes = pk_axes / jnp.sum(pk_axes, axis=1, keepdims=True)
        pk_axes = pk_axes * jnp.asarray(self.std)[:, None] ** 2
        self.n_k_time_dev = pk_axes.shape[1]
        self.sigma_rfi_orbit_dev = jnp.sqrt(pk_axes)  # (3, n_k_time_dev)
        assert_attr_shape(self, "sigma_rfi_orbit_dev", (3, self.n_k_time_dev))

        print("\nOrbit deviation specs")
        print(f"std (m)        : {self.std}  ({', '.join(RIC_AXES)})")
        print(f"corr_time (s)  : {self.corr_time}")
        print(f"(gamma, cutoff): ({self.gamma}, {self.cutoff:.1e})")
        print(f"n_k_time       : {self.n_k_time_dev}")

    def _compute_init_params(self):
        zeros = jnp.zeros((self.n_rfi, 3, self.n_k_time_dev))
        self.init_params = {"rfi_orbit_dev": zeros}
        self.init_params_base = {"rfi_orbit_dev_base": zeros}

    def build_set_params(self):
        shape = (self.n_rfi, 3, self.n_k_time_dev)

        def set_params(params):
            params["rfi_orbit_dev_base"] = standard_normal("rfi_orbit_dev_base", shape)
            return params

        return set_params

    def build_constants(self):
        return {"sigma_rfi_orbit_dev": self.sigma_rfi_orbit_dev}

    def build_forward(self):
        """Return pure, JIT-compatible function"""
        prefix = self.prefix
        n_time, int_time, times = self.n_time, self.int_time, self.times
        gp_init = self._gp_init

        def forward(params, state, constants):
            base = state["rfi_xyz_nodes"]
            n_rfi, _, n_nodes, _ = base.shape
            if n_time * n_nodes < 2:
                raise ValueError(
                    "OrbitDeviation's RIC basis needs a velocity, so at least two "
                    f"positions, but the orbit has {n_time} cell of {n_nodes} node: "
                    "give trajectory.FixedOrbit and trajectory.PhaseCalculationRFI "
                    "path_nodes: 3."
                )
            # The node count is the orbit's option, static here: the pads and
            # node times onto it are formed while tracing, on concrete values.
            with jax.ensure_compile_time_eval():
                _, _, pads, ss_idxs = gp_init(n_nodes)
            node_times = (times[:, None] + fine_offsets(n_nodes, int_time)[None, :]).ravel()

            def to_signal(latent):
                return latent_to_signal(latent, pads, ss_idxs, signal_type="real")

            sigma = constants[f"{prefix}/sigma_rfi_orbit_dev"]
            dev_k = sigma[None] * params["rfi_orbit_dev_base"]
            # (n_rfi, 3, n_time * n_nodes) -> (n_rfi, n_time * n_nodes, 3)
            dev_ric = jnp.swapaxes(vmap(vmap(to_signal))(dev_k), 1, 2)

            flat = base.reshape(n_rfi, n_time * n_nodes, 3)
            basis = ric_basis(flat, jnp.asarray(node_times))
            moved = (flat + jnp.einsum("stij,stj->sti", basis, dev_ric)).reshape(base.shape)
            centre = n_nodes // 2
            dev_centre = dev_ric.reshape(base.shape)[:, :, centre]

            return {
                **state,
                "rfi_xyz_nodes": moved,
                "rfi_xyz": moved[:, :, centre],
                "rfi_orbit_dev": dev_centre,
            }

        return forward

    def _set_outputs(self):
        # Placeholders: the forward writes all three from the orbit's nodes, whose
        # count is the orbit's option and so is not known here.
        self.state_outputs = {
            "rfi_xyz_nodes": jnp.zeros((self.n_rfi, self.n_time, 1, 3)),
            "rfi_xyz": jnp.zeros((self.n_rfi, self.n_time, 3)),
            "rfi_orbit_dev": jnp.zeros((self.n_rfi, self.n_time, 3)),
        }


def get_satellite_states(records: list, times_jd, dt_s: float = 0.05) -> Tuple[NDArray, NDArray]:
    """GCRS positions (m) and velocities (m/s) of satellites at *times_jd*.

    The velocity is the central difference of the positions over ``+-dt_s``
    rather than Skyfield's own, which differs from the derivative of its GCRS
    position by ~1e-6 relative -- enough to leave a centimetre in a Hermite
    path between knots 10 s apart."""
    times_jd = JulianDate(times_jd)
    step = secs_to_days(np.array([-dt_s, 0.0, dt_s]))
    jd3 = (times_jd[:, None] + step[None, :]).ravel()
    pos = np.asarray(get_satellite_positions(records, jd3)).reshape(len(records), -1, 3, 3)
    vel = (pos[:, :, 2] - pos[:, :, 0]) / (2 * dt_s)
    return pos[:, :, 1], vel


def hermite_path(t: Array, t0: float, h: float, pos: Array, vel: Array) -> Array:
    """Cubic Hermite interpolation of one satellite's path at times ``t``.

    ``pos`` and ``vel`` ``(n_knots, 3)`` are the position and velocity at knots
    ``t0 + k h``. Differentiable in ``t``; outside the knots the end cubic is
    extended."""
    n_knots = pos.shape[0]
    s = (t - t0) / h
    i = jnp.clip(jnp.floor(s).astype(jnp.int32), 0, n_knots - 2)
    u = (s - i)[..., None]
    h00 = (1 + 2 * u) * (1 - u) ** 2
    h10 = u * (1 - u) ** 2
    h01 = u**2 * (3 - 2 * u)
    h11 = u**2 * (u - 1)
    return h00 * pos[i] + h10 * h * vel[i] + h01 * pos[i + 1] + h11 * h * vel[i + 1]


class OrbitTimeOffsetConfig(StrictConfigModel):
    """Configuration for :class:`OrbitTimeOffset`."""

    std_s: PositiveFloat = Field(
        default=5.0,
        description="Prior standard deviation of each satellite's time offset along its orbit, in seconds.",
    )
    rate_std_s_per_hour: Optional[PositiveFloat] = Field(
        default=None,
        description=(
            "Prior standard deviation of a linear drift of the offset, in seconds per hour "
            "about the observation's middle. null fits a constant offset only."
        ),
    )
    max_offset_s: PositiveFloat = Field(
        default=60.0,
        description=(
            "How far past the observation, in seconds, the path is tabulated for the "
            "offset to reach. Beyond it the end cubic is extended."
        ),
    )
    knot_spacing_s: PositiveFloat = Field(
        default=10.0,
        description="Spacing of the tabulated positions and velocities, in seconds.",
    )
    init: Literal["scan", "zero"] = Field(
        default="scan",
        description=(
            "Where the fit starts: 'scan' sets each satellite's offset to the minimum "
            "of the model's loss over a grid of offsets, one satellite at a time with "
            "the others at their current values, repeated scan_passes times; 'zero' "
            "starts at the record's own orbit. A gradient fit from zero finds an "
            "offset of more than a few fringes only by luck."
        ),
    )
    scan_range_s: PositiveFloat = Field(
        default=8.0,
        description="Half-width of the scanned offsets, in seconds (at most max_offset_s).",
    )
    scan_step_s: PositiveFloat = Field(
        default=0.1,
        description=(
            "Step of the scanned offsets, in seconds: finer than the offset that "
            "moves a satellite by a fringe on the longest baseline."
        ),
    )
    scan_passes: int = Field(
        default=2, ge=1,
        description="Times to sweep the satellites in turn; a second pass corrects the ones a stronger neighbour masked.",
    )

    @model_validator(mode="after")
    def _scan_within_reach(self):
        if self.init == "scan" and self.scan_range_s > self.max_offset_s:
            raise ValueError(
                f"scan_range_s ({self.scan_range_s}) is wider than max_offset_s "
                f"({self.max_offset_s}), past which the path is not tabulated."
            )
        if self.init == "scan" and self.scan_step_s > self.scan_range_s:
            raise ValueError(
                f"scan_step_s ({self.scan_step_s}) is wider than scan_range_s "
                f"({self.scan_range_s}), so the scan would try zero alone."
            )
        return self


class OrbitTimeOffset(Component):
    """Moves each satellite along its own orbit by a fitted time offset, on the data grid.

    An orbit record's error grows mostly along the track: the satellite is early
    or late on nearly the right orbit. Over an observation that is close to one
    time offset ``tau`` per satellite, optionally drifting linearly. This
    component replaces the upstream ``rfi_xyz_nodes`` ``x(t)`` with
    ``x(t) + p(t + tau) - p(t)``, where ``p`` is the record's path, tabulated at
    setup (positions and velocities from Skyfield every ``knot_spacing_s``) and
    interpolated by cubic Hermite in JAX, so ``tau`` carries a gradient. At zero
    offset the positions are unchanged exactly. Adding the difference rather
    than replacing the positions lets it compose with :class:`OrbitDeviation`.

    It runs between ``trajectory.FixedOrbit`` and ``trajectory.PhaseCalculationRFI``.
    """

    requires_double = True
    required_inputs = {"rfi_xyz_nodes": ("n_rfi", "n_time", "n_path_nodes", 3)}
    output_shapes = {
        "rfi_xyz_nodes": ("n_rfi", "n_time", "n_path_nodes", 3),
        "rfi_xyz": ("n_rfi", "n_time", 3),
        "rfi_time_offset_s": ("n_rfi",),
    }
    invalidates = ("rfi_phase", "rfi_delay_poly_us")
    # OrbitDeviation also moves rfi_xyz_nodes, in a frame it builds from the path
    # it is given, so the two do not commute: the offset along the orbit first.
    runs_before = ("trajectory.OrbitDeviation",)

    Config = OrbitTimeOffsetConfig

    parameter_shapes = {"rfi_time_offset_base": ("n_rfi",)}

    def setup(self, config):
        self.require_double(config)
        try:
            self.std = float(self.config.std_s)
            rate = self.config.rate_std_s_per_hour
            self.rate_std = None if rate is None else float(rate) / 3600.0  # s per s
            self.parameter_shapes = {"rfi_time_offset_base": ("n_rfi",)}
            if self.rate_std is not None:
                self.parameter_shapes["rfi_time_rate_base"] = ("n_rfi",)

            self.n_rfi = config.n_rfi
            self.n_rfi_real = int(getattr(config, "n_rfi_real", config.n_rfi))
            self.n_time = config.n_time
            self.int_time = float(config.int_time)
            times = np.asarray(config.times, dtype=np.float64)
            self.times = times - times[0]
            self.t_mid = 0.5 * (self.times[0] + self.times[-1])

            h = float(self.config.knot_spacing_s)
            reach = float(self.config.max_offset_s) + self.int_time
            n_knots = int(np.ceil((self.times[-1] + 2 * reach) / h)) + 1
            self.knot_t0 = -reach
            self.knot_h = h
            knot_secs = self.knot_t0 + h * np.arange(n_knots)
            times_jd = JulianDate(config.times_jd)
            knots_jd = (times_jd[:1][:, None] + secs_to_days(knot_secs)[None, :]).ravel()
            pos, vel = get_satellite_states(config.orbit_records, knots_jd)
            # Host arrays: under sharding they are split over the sources from
            # here (RFI_AXIS_NAMES), never held whole on one device.
            self.knot_pos = pos  # (n_rfi, n_knots, 3)
            self.knot_vel = vel

            zeros = jnp.zeros((self.n_rfi,))
            self.init_params = {"rfi_time_offset": zeros}
            self.init_params_base = {"rfi_time_offset_base": zeros}
            if self.rate_std is not None:
                self.init_params["rfi_time_rate"] = zeros
                self.init_params_base["rfi_time_rate_base"] = zeros

            print("\nOrbit time offset specs")
            print(f"std (s)          : {self.std}")
            print(f"rate std (s/h)   : {rate}")
            print(f"knots            : {n_knots} every {h} s")

            self.state_outputs = {
                "rfi_xyz_nodes": jnp.zeros((self.n_rfi, self.n_time, 1, 3)),
                "rfi_xyz": jnp.zeros((self.n_rfi, self.n_time, 3)),
                "rfi_time_offset_s": zeros,
            }
        except Exception as e:
            raise RuntimeError(f"{self.__class__.__name__} setup failed: {e}")

    def build_set_params(self):
        n_rfi, has_rate = self.n_rfi, self.rate_std is not None

        def set_params(params):
            params["rfi_time_offset_base"] = standard_normal("rfi_time_offset_base", (n_rfi,))
            if has_rate:
                params["rfi_time_rate_base"] = standard_normal("rfi_time_rate_base", (n_rfi,))
            return params

        return set_params

    def refine_init(self, init_params, loss):
        """Scan each real satellite's offset over the model's loss (``init: scan``).

        The grid is ``-scan_range_s .. scan_range_s`` in ``scan_step_s``; each
        satellite in turn takes the grid point of least loss with the others at
        their current values, and the sweep is repeated ``scan_passes`` times.
        A satellite moves only where the loss strictly improves. Every other
        parameter stays at its initial value, so the scan sees whatever the RFI
        amplitude starts as: a matched-filter or estimated amplitude carries the
        fringes it is scanned against, a zero one does not and leaves the offsets
        where they started. Padded sources are dark and stay at zero. It runs in
        ``Model``, before ``opt.init_jitter``, which then perturbs the scanned
        start like any other. The cost is ``scan_passes * n_rfi_real * n_grid``
        forward evaluations of the loss (322 per satellite at the defaults).
        """
        if self.config.init != "scan":
            return init_params
        key = "rfi_time_offset_base"
        step, reach = float(self.config.scan_step_s), float(self.config.scan_range_s)
        # Inside the range: the last whole step that fits, not a rounded one.
        n_steps = int(np.floor(reach / step * (1 + 1e-12)))
        grid = step * np.arange(-n_steps, n_steps + 1)
        dtype = init_params[key].dtype
        base = np.asarray(init_params[key], dtype=np.float64).copy()

        def at(b):
            return float(loss({**init_params, key: jnp.asarray(b, dtype=dtype)}))

        start = current = at(base)
        for _ in range(self.config.scan_passes):
            for s in range(self.n_rfi_real):
                trial = np.repeat(base[None], len(grid), axis=0)
                trial[:, s] = grid / self.std
                values = np.array([at(b) for b in trial])
                best = int(np.nanargmin(values))
                # Only a strict improvement moves it: where the loss cannot tell
                # the offsets apart -- a dark source, a zero amplitude -- the
                # start stays rather than the grid's first point winning a tie.
                if values[best] < current:
                    base[s], current = trial[best, s], values[best]
        print("\nOrbit time offset scan")
        print(f"offsets (s)      : {np.round(base[: self.n_rfi_real] * self.std, 3).tolist()}")
        print(f"loss             : {start:.6e} -> {current:.6e}")
        return {**init_params, key: jnp.asarray(base, dtype=dtype)}

    def build_constants(self):
        return {"knot_pos": self.knot_pos, "knot_vel": self.knot_vel}

    def build_forward(self):
        prefix = self.prefix
        times, int_time, t_mid = self.times, self.int_time, self.t_mid
        std, rate_std = self.std, self.rate_std
        t0, h = self.knot_t0, self.knot_h

        def forward(params, state, constants):
            base = state["rfi_xyz_nodes"]
            n_rfi, n_time, n_nodes, _ = base.shape
            node_t = jnp.asarray(times[:, None] + fine_offsets(n_nodes, int_time)[None, :])
            tau = std * params["rfi_time_offset_base"]  # (n_rfi,)
            shift = tau[:, None, None] * jnp.ones_like(node_t)[None]
            if rate_std is not None:
                rate = rate_std * params["rfi_time_rate_base"]
                shift = shift + rate[:, None, None] * (node_t - t_mid)[None]

            def one(sh, pos, vel):
                # One evaluation of both, so equal times round equally and a
                # zero offset leaves the positions exactly as they were.
                both = hermite_path(jnp.stack([node_t + sh, node_t]), t0, h, pos, vel)
                return both[0] - both[1]

            delta = vmap(one)(shift, constants[f"{prefix}/knot_pos"], constants[f"{prefix}/knot_vel"])
            moved = base + delta
            return {
                **state,
                "rfi_xyz_nodes": moved,
                "rfi_xyz": moved[:, :, n_nodes // 2],
                "rfi_time_offset_s": tau,
            }

        return forward


class PhaseCalculationRFIConfig(PathFitConfig):
    """Configuration for :class:`PhaseCalculationRFI`."""


class PhaseCalculationRFI(Component):
    """:class:`FixedOrbit`'s phase and delay polynomial, computed in JAX from the state.

    The data-grid twin of :class:`PhaseCalculationRFIFine`. It reads the source
    positions at the path-fit nodes, ``rfi_xyz_nodes``, and forms what
    :class:`FixedOrbit` forms from them at setup: ``rfi_phase`` at the channel
    and cell centres, reduced to a turn, and ``rfi_delay_poly_us``, the
    least-squares polynomial through each cell's delay relative to the array
    mean. Since it is a differentiable function of the positions, a component
    that moves them (:class:`OrbitDeviation`) can be fitted through
    :class:`~tabascal.components.rfi_vis.AnalyticVis`, which then runs its
    kernels for the phase and delay tangents as well as the signal's.

    It refits through the orbit's nodes, so ``path_order`` and ``path_nodes``
    must lay out the same node count as ``trajectory.FixedOrbit``'s; a config
    where they differ is refused when it loads. Double precision only: the
    unreduced phase is ~1e6 turns.
    """

    Config = PhaseCalculationRFIConfig

    requires_double = True
    required_inputs = {"rfi_xyz_nodes": ("n_rfi", "n_time", "n_path_nodes", 3)}
    output_shapes = {
        "rfi_phase": ("n_rfi", "n_ant", "n_freq", "n_time"),
        "rfi_delay_poly_us": ("n_rfi", "n_ant", "n_time", "n_path"),
    }

    parameters = {}

    def setup(self, config):
        """All validation and error-prone operations here"""
        self.require_double(config)
        try:
            self.n_rfi = config.n_rfi
            self.n_ant = config.n_ant
            self.n_freq = config.n_freq
            self.n_time = config.n_time
            self.n_path_nodes = self.config.effective_path_nodes
            int_time = float(config.int_time)

            # The antennas at the nodes, as FixedOrbit forms them.
            dt = fine_offsets(self.n_path_nodes, int_time)
            times_jd = JulianDate(config.times_jd)
            times_jd_nodes = (times_jd[:, None] + secs_to_days(dt)[None, :]).ravel()
            self.ants_xyz = jnp.asarray(itrs_to_gcrs_sf(config.ants_itrf, times_jd_nodes))
            self.ants_w = jnp.asarray(
                tracking_uvw(config.ants_itrf, times_jd_nodes, config.phase_centre)[..., -1]
            )
            # fit_path's least-squares map from a cell's nodes to the delay and
            # its derivatives at the centre, (n_path, n_nodes).
            self.fit = jnp.asarray(fit_path(np.eye(self.n_path_nodes), dt, self.config.path_order).T)
            self.n_path = self.fit.shape[0]
            self.freq_mhz = jnp.asarray(np.asarray(config.freqs, dtype=np.float64) / 1e6)

            self._set_outputs()
            n_nodes_total = self.n_time * self.n_path_nodes
            assert_attr_shape(self, "ants_xyz", (self.n_ant, n_nodes_total, 3))
            assert_attr_shape(self, "ants_w", (self.n_ant, n_nodes_total))

        except Exception as e:
            raise RuntimeError(f"{self.__class__.__name__} setup failed: {e}")

    def build_set_params(self):

        def set_params(params):
            return params

        return set_params

    def build_constants(self):
        return {
            "ants_xyz": self.ants_xyz,
            "ants_w": self.ants_w,
            "fit": self.fit,
            "freq_mhz": self.freq_mhz,
        }

    def build_forward(self):
        """Return pure, JIT-compatible function"""
        prefix = self.prefix
        n_nodes, n_time = self.n_path_nodes, self.n_time

        def forward(params, state, constants):
            xyz = state["rfi_xyz_nodes"]
            if xyz.shape[2] != n_nodes:
                raise ValueError(
                    f"PhaseCalculationRFI fits through {n_nodes} nodes per cell, but "
                    f"rfi_xyz_nodes has {xyz.shape[2]}: give it the orbit's path_order "
                    "and path_nodes."
                )
            n_rfi = xyz.shape[0]
            ants_xyz = constants[f"{prefix}/ants_xyz"]
            ants_w = constants[f"{prefix}/ants_w"]
            xyz = xyz.reshape(n_rfi, n_time * n_nodes, 3)
            # The path and delay as FixedOrbit has them: range plus w, and the
            # delay in microseconds with the sign that makes the phase 2 pi f tau.
            path = jnp.linalg.norm(ants_xyz[None] - xyz[:, None], axis=-1) + ants_w[None]
            delay = (-path / 299792458.0 * 1e6).reshape(n_rfi, -1, n_time, n_nodes)

            rel = delay - jnp.mean(delay, axis=1, keepdims=True)
            rfi_delay_poly_us = rel @ constants[f"{prefix}/fit"].T

            turns = constants[f"{prefix}/freq_mhz"][None, None, :, None] * delay[..., n_nodes // 2][:, :, None, :]
            rfi_phase = 2.0 * jnp.pi * (turns % 1)

            return {**state, "rfi_phase": rfi_phase, "rfi_delay_poly_us": rfi_delay_poly_us}

        return forward

    def _set_outputs(self):
        self.state_outputs = {
            "rfi_phase": sharded_rfi_zeros(
                (self.n_rfi, self.n_ant, self.n_freq, self.n_time), None
            ),
            "rfi_delay_poly_us": sharded_rfi_zeros(
                (self.n_rfi, self.n_ant, self.n_time, self.n_path), None
            ),
        }


def tracked_radec(phase_centre: dict, times_jd: NDArray):
    """RA/Dec of date, in degrees per time, that the visibilities are tracked to.

    The direction to pair with :func:`tabascal.time.gast_deg`. ``phase_centre``
    holds the J2000 (ICRS) ``ra`` and ``dec`` that :func:`tabascal.ms.read_ms`
    converts the Measurement Set's phase centre to. Tracking always follows its
    apparent place of date via :func:`tabascal.time.apparent_radec_of_date`.

    Returns
    -------
    (np.ndarray, np.ndarray)
        RA and Dec in degrees, one per input time.
    """

    times_jd = JulianDate(times_jd).atleast_1d()
    return apparent_radec_of_date(phase_centre["ra"], phase_centre["dec"], times_jd)


def tracking_uvw(ants_itrf: NDArray, times_jd: NDArray, phase_centre: dict) -> NDArray:
    """Antenna uvw toward the phase centre as :func:`tracked_radec` places it.

    ``w`` is the phase-tracking term: this is the one place it is built, for the
    forward model and the :mod:`tabascal.rfi_estimate` paths alike.

    Returns
    -------
    Array (n_ant, n_time, 3)
        uvw relative to the first antenna, in metres.
    """

    times_jd = JulianDate(times_jd)
    ra, dec = tracked_radec(phase_centre, times_jd)
    gh0 = (gast_deg(times_jd) - ra) % 360

    return np.transpose(itrf_to_uvw_numpy(ants_itrf, gh0, dec), axes=(1, 0, 2))


def itrs_to_gcrs_sf(pos_itrs: NDArray, times_jd: NDArray) -> NDArray:

    # skyfield must always receive numpy (it divides by AU as a python int, which
    # overflows int32 if a jax f32 array is passed under jax_enable_x64=False).
    pos_itrs = np.asarray(pos_itrs)
    times_jd = JulianDate(times_jd)

    t_sf = skyfield_time(times_jd)

    pos_gcrs = np.stack(
        [ITRSPosition(Distance(m=pos)).at(t_sf).position.m.T for pos in pos_itrs]
    )

    return pos_gcrs


def _pad_rfi_sources(tles_df):
    """Pad the fetched TLE set to a multiple of the device count under sharding.

    The RFI axis is split evenly across devices, so when the satellite count does not
    divide, the last satellite's row is duplicated up to :func:`padded_rfi_count`.
    Padded sources are made *dark* by the RFI signal components (zero prior mean and
    zero init on their amplitude latents): the visibility contribution is quadratic in
    the amplitude, so both their signal and their gradient are exactly zero and the
    solve is unchanged. Both orbital-element fetch paths (TabConfig and the SGP4
    components' own re-fetch) go through here, so every consumer sees the same padded
    count. No-op single-device or when the count already divides.
    """
    n_pad = padded_rfi_count(len(tles_df)) - len(tles_df)
    if n_pad == 0 or len(tles_df) == 0:
        return tles_df
    import pandas as pd
    return pd.concat([tles_df, *([tles_df.iloc[[-1]]] * n_pad)], ignore_index=True)


def _orbit_records(tles_df) -> list[dict]:
    """The resolved frame as a list of raw records, one per source, in row order.

    This is what propagation and replay both consume. It used to be an
    ``(n_sat, 2)`` array of TLE line pairs, which an OMM record cannot fill —
    it has no lines, only elements. Passing the records themselves lets
    :func:`_earth_satellite` and
    :func:`tabascal.orbit.save_orbits_for_reuse` each ask the record what it is.
    """
    return tles_df.to_dict(orient="records")


#: Element columns the SGP4/Kepler propagators consume, in the order they expect.
_ELEMENT_COLUMNS = [
    "SEMIMAJOR_AXIS",
    "ECCENTRICITY",  # ecco
    "INCLINATION",  # inclo
    "RA_OF_ASC_NODE",  # nodeo
    "ARG_OF_PERICENTER",  # argpo
    "MEAN_ANOMALY",  # mo
]


def _no_satellites():
    """Empty element arrays for a model that configures no satellites.

    A satellite-free model is a legitimate configuration — ``norad_ids: []`` is
    the shipped default, and :func:`tabascal.orbit_config.model_requires_tles` is
    what rejects the case where the *model* needs TLEs but none were given. This
    path must therefore produce an empty RFI model rather than be reported as a
    resolution failure.
    """
    return (
        jnp.zeros((0, len(_ELEMENT_COLUMNS))),
        jnp.zeros((0,)),
        [],
        [],
    )


def _requested_nothing(norad_ids) -> bool:
    return norad_ids is None or not len(np.atleast_1d(np.asarray(norad_ids)))


def _require_tles(tles_df, norad_ids) -> None:
    """Validate the resolved TLEs against the requested NORAD IDs.

    Resolution is all-or-nothing, so by the time a frame reaches here every
    requested ID should be present; this is the defence in depth that stops an
    incomplete set reaching the model by another route. An empty frame would
    otherwise surface as an opaque pandas ``KeyError`` on the element columns, and
    a partial one would silently shrink the RFI model — degrading subtraction with
    no visible signal.

    Callers screen out the "nothing was requested" case first, so an empty frame
    reaching here always means a genuine failure to resolve.
    """
    requested = sorted({int(n) for n in np.atleast_1d(np.asarray(norad_ids))})
    if not len(tles_df):
        raise TLEError(
            f"No TLEs could be resolved for NORAD IDs {requested}. "
            "Check that the IDs are valid, and that either the extra TLE "
            "directory covers them or the SatChecker service is reachable."
        )
    resolved = {int(n) for n in tles_df["NORAD_CAT_ID"]}
    missing = sorted(set(requested) - resolved)
    if missing:
        raise TLEError(
            f"TLEs could not be resolved for {len(missing)} of {len(requested)} "
            f"requested satellites: NORAD IDs {missing}. TABASCAL does not "
            f"subtract an incomplete satellite model: supply their TLEs via "
            f"--extra-orbit-dir, relax remote_max_age_days on the trajectory "
            f"component deliberately, or remove these IDs from its norad_ids."
        )


def fetch_orbital_elements(
    times_jd=None,
    norad_ids=None,
    extra_orbit_dir=None,
    extra_orbit_max_age_days=None,
    resolution=None,
):
    """Orbital elements for the RFI model.

    *resolution* is the :class:`~tabascal.orbit.TLEResolution` the preflight check
    already produced; passing it is the normal path and guarantees the model is
    built from exactly the records whose coverage and ages were checked. Without
    it the satellites are resolved here instead, for callers that have no
    preflight (the components' own re-fetch, and tests).
    """
    tles_df, norad_ids = _resolved_frame(
        resolution,
        times_jd,
        norad_ids,
        extra_orbit_dir,
        extra_orbit_max_age_days,
    )
    if _requested_nothing(norad_ids):
        return (*_no_satellites(), 0)
    _require_tles(tles_df, norad_ids)
    # Real (unpadded) source count is the number of rows the fetch actually returned,
    # captured before padding. Inferring it from the padded id list (e.g. counting
    # distinct ids) is wrong when the real sources already contain a repeated NORAD id.
    n_rfi_real = len(tles_df)
    tles_df = _pad_rfi_sources(tles_df)

    elements = jnp.atleast_2d(tles_df[_ELEMENT_COLUMNS].values)
    epoch_jd = jnp.atleast_1d(tles_df["EPOCH_JD"].values)  # type: ignore
    norad_ids = list(tles_df["NORAD_CAT_ID"].values)
    orbit_records = _orbit_records(tles_df)

    return elements, epoch_jd, norad_ids, orbit_records, n_rfi_real

def _resolved_frame(
    resolution,
    times_jd,
    norad_ids,
    extra_orbit_dir,
    extra_orbit_max_age_days,
):
    """The element frame plus the ID list it must cover, from either source."""
    if resolution is not None:
        return resolution.frame(), list(resolution.requested)
    tles_df = get_tles_by_id(
        norad_ids,
        times_jd,
        extra_orbit_dir=extra_orbit_dir,
        extra_orbit_max_age_days=extra_orbit_max_age_days,
    )
    return tles_df, norad_ids


def fetch_standard_orbital_elements(
    times_jd=None,
    norad_ids=None,
    extra_orbit_dir=None,
    extra_orbit_max_age_days=None,
    resolution=None,
):
    """Orbital elements for the SGP4 propagators.

    Unlike :func:`fetch_orbital_elements` this deliberately has no empty-request
    escape: only the SGP4/Kepler trajectory components call it, and those are
    exactly the components ``model_requires_tles`` refuses to configure without
    satellites. Reaching here with nothing requested is a real failure.
    """
    tles_df, norad_ids = _resolved_frame(
        resolution,
        times_jd,
        norad_ids,
        extra_orbit_dir,
        extra_orbit_max_age_days,
    )
    _require_tles(tles_df, norad_ids)
    tles_df = _pad_rfi_sources(tles_df)

    # tles_df carries the OMM-style element columns derived locally by
    # satchecker_client.records.record_elements (degrees, rev/day, km), plus
    # NORAD_CAT_ID, EPOCH_JD, and whichever raw columns the record's kind has.

    # SGP4 MINIMUM REQUIREMENTS:
    # To propagate an orbit using SGP4, you need:
    # - EPOCH (reference time)
    # - MEAN_MOTION (revolutions/day)
    # - ECCENTRICITY (0-1)
    # - INCLINATION (degrees)
    # - RA_OF_ASC_NODE (degrees)
    # - ARG_OF_PERICENTER (degrees)
    # - MEAN_ANOMALY (degrees)
    # - BSTAR (drag term, 1/ER)
    # - NORAD_CAT_ID (for identification)

    elements = jnp.atleast_2d(
        tles_df[
            [
                "BSTAR", # bstar
                "ECCENTRICITY", # ecco
                "ARG_OF_PERICENTER", # argpo
                "INCLINATION", # inclo
                "MEAN_ANOMALY", # mo
                "MEAN_MOTION", # no_kozai
                "RA_OF_ASC_NODE", # nodeo
            ]
        ].values
    )
    rev_per_day_to_rad_per_min = 1440.0 / (2.0 * jnp.pi)
    elements = elements.at[:, 2:5].set(jnp.deg2rad(elements[:, 2:5]))
    elements = elements.at[:, -1].set(jnp.deg2rad(elements[:, -1]))
    elements = elements.at[:, -2].set(elements[:, -2] / rev_per_day_to_rad_per_min)
    # bstar, ecco, argpo, inclo, mo, no_kozai, nodeo
    # (inclo, nodeo, ecco, argpo, mo, no_kozai)
    elements = jnp.stack([
        elements[:,0], 
        elements[:,3], elements[:,6], 
        elements[:,1], elements[:,2], 
        elements[:,4], elements[:,5],
        ], axis=1
    )    
    epoch_jd = jnp.atleast_1d(tles_df["EPOCH_JD"].values)  # type: ignore
    norad_ids = list(tles_df["NORAD_CAT_ID"].values)
    orbit_records = _orbit_records(tles_df)

    return elements, epoch_jd, norad_ids, orbit_records
