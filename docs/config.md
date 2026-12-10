# Configuration File

TABASCAL makes use of a configuration file to fully define the model used, what satellites to include and what inference to do. The configuration file is in YAML format using only the most basic constructs and types. It is strictly validated on load using Pydantic v2 schemas: unknown keys are rejected, and every component declares its own validated input schema.

Top-level sections are limited to `model`, `data`, `plots`, and `opt`, beside the one top-level key `seed`. Any optional top-level section left omitted (or set to `null`) takes its schema defaults. Model-specific configuration — satellite trajectories and orbit settings, RFI signal priors, RFI visibility kernels, astronomical sky models, and antenna gains — is compartmentalised inside `model.components`, directly under each component entry.

**`null` means "none" or "off", and only where that is a setting** — `min_elevation_deg: null` is no elevation mask, `data.noise_jy: null` is no override of the MS's noise. It never means "the default": a default is had by leaving the key out, and writing `null` on an option that has no "none" is an error naming the key and its default. An option whose default is computed from the observation names the computation instead (`fov_deg: primary_beam`, `corr_freq_hz: half_band`, `ref_ant: auto`).

**An option that carries a unit names it**, as a suffix: `std_jy`, `corr_freq_hz`, `corr_time_s`, `min_elevation_deg`, `phase_std_deg`, `amp_std_pct`, `data.freq_hz`, and the inline source fields `ra_deg`, `I_jy`, `ref_freq_hz`. A key without one is dimensionless, a count, a path or a choice.

## Model

The forward model used by TABASCAL is modular and configurable directly in the `model` section of the configuration file. Each entry in `model.components` is either a single-key mapping from `<module>.<Class>` to that component's options, or a bare `<module>.<Class>` string (or empty mapping) when all of the component's options take their defaults. An example is shown below.

```yaml
model:
  precision: double
  components:
    # RFI Phase
    - trajectory.OrbitFine:
        norad_ids: [20452, 38833, 45854]
        min_elevation_deg: 0
    - trajectory.PhaseCalculationRFIFine
    # RFI Signal
    - rfi_signal.ComplexRFIVarAntFine:
        corr_freq_hz: 1e6
        corr_time_s: 24
    # RFI Visibility
    - rfi_vis.RiemannVisFine:
        n_int_freq: 1
        time_int_factor: 1
    # Astronomical Visibility
    - ast_vis.GPVisAst:
        fov_deg: 5
    # Gains
    - gains.UnitaryGains
```

**The order the components are listed in does not matter**: they run in dependency order, which tabascal works out from what each one reads and writes. `trajectory.PhaseCalculationRFIFine` runs after `trajectory.OrbitFine` because it reads the positions the latter writes, and the gains run after every sky and RFI term because they read the visibilities those add up. A list already in a valid order runs in the order written, and a run's saved `config.yaml` records the order it ran in. Each component is a class which defines its configuration schema (`Config`), parameters (if any), initialisation, prior distribution, and forward model. The component modules are located in [`tabascal/components/`](https://github.com/epfl-radio-astro/tabascal/tree/main/tabascal/components). The model component given in the configuration file should use the canonical `module.Class` syntax (for example `trajectory.OrbitFine` refers to {class}`~tabascal.components.trajectory.OrbitFine` in [`tabascal/components/trajectory.py`](https://github.com/epfl-radio-astro/tabascal/blob/main/tabascal/components/trajectory.py)). It is the only spelling: the `module:Class` form older configs used is refused.

Every RFI component that works on the fine time-frequency grid carries a `Fine`
suffix: `trajectory.` `FixedOrbitFine`, `PhaseCalculationRFIFine`,
`NoDragOrbitFine`, `OrbitFine`; `rfi_signal.` `ComplexRFIVarAntFine`,
`ComplexRFIConstAntFine`; `rfi_vis.` `RiemannVisFine`,
`RiemannVisVariableFine`. The names without the
suffix are no longer accepted, so a config or import written before the rename,
including a saved run's YAML, needs the suffix added. Four of those names now
belong to the data-grid route instead: `trajectory.FixedOrbit`,
`trajectory.PhaseCalculationRFI`, `rfi_signal.ComplexRFIVarAnt` and
`rfi_signal.ComplexRFIConstAnt`, used with
`rfi_vis.AnalyticVis` (see [Analytic RFI visibilities](analytic_rfi_vis.md)).
An old config that lists them beside a `RiemannVis*` component is refused at
validation time, naming the grids.

Each component declares the state keys it reads and the keys it writes. A component that writes a key it also reads adds into it (`ast_vis.GPVisAst` and `ast_vis.DiscreteSkyVis` both add into `vis_ast`), and such components keep the order they were listed in among themselves. The exception is a pair that does not commute: `trajectory.OrbitTimeOffset` is sorted ahead of `trajectory.OrbitDeviation`, which both move the satellite's positions. A list that leaves out a component another one needs is rejected by name when the configuration is validated, before anything is computed, saying which key is missing and what produces it.

A model takes **at most one** orbit `trajectory.*`, one `rfi_signal.*`, one `rfi_vis.*` and one `gains.*` component. A second of any of them does not combine with the first: a second RFI signal replaces `rfi_A`, leaving the first one's parameters fitting nothing; a second RFI visibility component adds the RFI into `vis_rfi` again; a second gain replaces `vis_obs`. So each setting of the RFI grid (`n_int_freq`, `time_int_factor`, the RFI pad factors) is given in exactly one place. Astronomical visibility components are the exception: `ast_vis.GPVisAst` and `ast_vis.DiscreteSkyVis` both add into `vis_ast`, and are meant to be combined.

### Precision

TABASCAL runs in **single precision (fp32) by default**. It is set in the same
`model` section:

```yaml
model:
  precision: single   # default; or "double" for fp64
```

* `single` (default). Halves device-memory use (~2×), which raises the largest
  problem size that fits on a GPU. On GPUs with first-class fp64 (e.g.
  Hopper/GH200) it is **not** faster in wall-clock — the win is memory capacity,
  not speed.
* `double`. Required by some components, and recommended when fitting satellite
  trajectories, as the differentiable orbit models need fp64 accuracy.

The following components run in **double precision only** and raise a clear
error under `single`, so set `model.precision: double` to use them:

* `trajectory.PhaseCalculationRFIFine`
* `trajectory.PhaseCalculationRFI`
* `trajectory.OrbitTimeOffset`
* `trajectory.OrbitDeviation`
* `trajectory.NoDragOrbitFine`
* `trajectory.OrbitFine`

Both `backend` implementations of `rfi_vis.RiemannVisFine` (`jax` and the
compiled `ffi`, see [RFI-visibility kernels](kernels.md)) run in either precision, as do the
astronomical Gaussian process `ast_vis.GPVisAst` and both gain components,
`gains.ConstGains` and `gains.UnitaryGains`.

## Data

The `data` section of the configuration file includes only a few options to select the data to use. An exhaustive example is given below.

```yaml
data:
  out_dir:
  truth_zarr:
  ms_path: path/to/ms_file.ms
  data_col: DATA
  freq_hz:
  corr: xx
  noise_jy:
  gain_table:
  exclude_flagged: false
  save_rfi_per_sat: false
```

* `out_dir`: Where the run writes: each run creates its own directory under `<out_dir>/runs/`, holding its `config.yaml`, `run.json`, log, `plots/` and `results/` — see [Output](output.md). Also available as the `-od` flag, which takes precedence. Defaults to the directory `ms_path` names, so a run on real data needs neither — products land beside the visibilities. Given *without* an `ms_path` it is read as a tab-sim simulation directory, and the MS and truth zarr are looked for inside it at `<out_dir>/<out_dir name>.ms` and `.zarr`, which is the layout `sim-vis` writes. Naming neither an MS nor a directory is the one combination that cannot be resolved. Note that `-od` moves the outputs but *not* the MS when `ms_path` names one; `-ms` is how a run is moved onto other visibilities. (Renamed from `sim_dir`, which meant the inputs and the outputs at once — see [#207](https://github.com/epfl-radio-astro/tabascal/issues/207).)
* `truth_zarr`: The tab-sim simulation truth, read when an astronomical or RFI signal component sets `init: truth` or when `plots.truth` is enabled. Defaults to `<MS directory>/<MS name>.zarr` — beside the visibilities, which is where `sim-vis` writes the two together — so a simulation needs it only when its truth has been moved away from its MS. A real observation has none: with any of those three options set, a missing truth stops the run before it fits, naming which option asked for it; with none of them set it is a printed "No tab-sim truth available" and the run proceeds.
* `ms_path`: Path to the Measurement Set (MS) to run on. This can also be given at runtime of `tabascal` with the `-ms` flag, which takes precedence over the config. Leave both unset and the MS is looked for at `<out_dir>/<out_dir name>.ms`, the layout `sim-vis` writes — so a simulation can name the directory instead. Real data wants this key, since an MS taken from a telescope has no relationship to the name of the directory it happens to sit in.
* `data_col`: The data column within the MS file to use as the observed data. Default is `DATA` but can be any column that exists in the MS file except those the run's exports write: `CORRECTED_DATA`, the `TAB_*` result columns, and, with `save_rfi_per_sat: true`, the per-satellite `TAB_RFI_<NORAD>` columns. Such a run is refused before it starts — see [Output](output.md).
* `corr`: This is the correlation product to run on, default `xx`. It is matched against the MS's `POLARIZATION::CORR_TYPE` **by identity, not by position**, so it names the correlation you want rather than an axis index: `yy` selects YY whether the MS holds all four correlations or only that one. Linear (`xx`, `xy`, `yx`, `yy`), circular (`rr`, `rl`, `lr`, `ll`) and Stokes (`i`, `q`, `u`, `v`) names are accepted. Requesting a correlation the MS does not hold is an error naming what it does hold.
* `freq_hz`: A single frequency in Hz to read instead of the whole band; the nearest channel is used. The request must fall inside the band — a frequency more than half a channel beyond the nearest centre is an error rather than a silent read of the edge channel, since `argmin` always returns a channel and a units slip would otherwise pass unnoticed. `null` (the default) reads every channel. `SIGMA_SPECTRUM` is narrowed to the same channel, so the noise cannot come back on a channel the visibilities did not.
* `skip_ms_write`: Leave the run's results in the zarr and skip copying them into the Measurement Set. Default `false`. A fit writes its products twice — once into `results/`, and again into the MS's data columns — and on a large observation the second copy is a substantial part of a run that is otherwise finished. With this set the run stops after the zarr, and `tab2MS` copies the same products across later, so nothing is lost and the choice is deferred rather than made in advance. Useful when the MS is on slow or shared storage, when several fits are being compared and only one of them will be kept, or when the MS is read-only. Also available as the `--skip-ms-write` flag, which turns it on whatever the config says; the flag only enables, so a config with it set true is not overridden by leaving the flag off.
* `row_chunk`: The number of MS rows read and written per chunk, or `null` (the default) to leave dask-ms's own chunking alone. It is a throughput and memory knob with no effect on results: a larger chunk means fewer, bigger reads, which is usually faster until the chunk stops fitting comfortably in host memory. The right value depends on the machine and the file rather than on the observation, which is why there is no default worth shipping — leave it unset unless MS I/O is measurably costing you. Must be a positive whole number if given.
* `noise_jy`: The per-visibility noise in Jy. **Leave it null to use the MS's own noise columns**, which are read *per baseline*, and *per channel* where the MS resolves them that far, rather than averaged to one number: the antennas of a real array differ in sensitivity and a bandpass is not flat, so a single value mis-weights every visibility. On a real low-frequency array the per-baseline `SIGMA` has been measured to span a factor of ~30, so a scalar under-weights the quietest baselines by up to ~200x. It matters most when fitting gains, because the per-antenna noise correlates with the per-antenna gain (on the same data, `sigma_a ~ amplitude_a^0.76`, R = 0.96) — a uniform-noise likelihood cannot tell a loud antenna from a noisy one, so the fitted gain absorbs the noise structure.

  With `noise_jy: null` the noise is resolved from the MS, most specific column first:

  | column | shape read | constant in time | varying in time |
  |---|---|---|---|
  | `SIGMA_SPECTRUM` | `(row, chan, corr)` | `(n_bl, n_freq)` — per baseline **and** channel | `(n_bl, n_freq, n_time)` |
  | `SIGMA` | `(row, corr)` | `(n_bl,)` — per baseline | `(n_bl, 1, n_time)` — per baseline **and** timestep |

  The column is checked against the MS's **whole** channel axis before any single-channel selection is applied: a `SIGMA_SPECTRUM` that covers a different number of channels from `DATA` is a disagreement about the observation, and narrowing both to one channel would let it pass without settling which is right.

  **The time axis is kept only when it carries something.** Each column is read cell by cell — per baseline for `SIGMA`, per (baseline, channel) for `SIGMA_SPECTRUM` — and a cell whose rows are all bit-identical is one measurement written into every row: it collapses to that value, so an MS with a uniform `SIGMA` weights exactly as it always did. If any cell's rows differ, the column is saying the noise changed over the observation, and the whole column is kept time-resolved. There is no tolerance and no threshold: an MS that writes a constant noise writes the identical value in every row, and a column that varies is taken at **face value**, because nothing here can tell a corrupted row from a timestep on which the noise really was different — both are a positive, finite number the MS wrote down. One odd-but-finite row is therefore enough to make a column vary, and it is kept rather than median-ed away. Validity masking applies either way: a non-positive or non-finite entry is never a measurement. The read prints one line when it finds time variation, saying the noise is being kept time-resolved. A time-resolved `SIGMA` is `(n_bl, 1, n_time)` and never `(n_bl, n_time)` — whenever the observation has as many channels as timesteps, nothing in that shape says which axis is which, and every consumer would weight the visibilities by the wrong one in silence.

  Where a column does collapse, it collapses with a median per cell, over the rows that carry a value — non-positive and non-finite rows are dropped before the median, not after it, so a few invalid rows cannot cost a baseline the rows that measured it properly. Cells left with no valid value at all — dead baselines, flagged channels — take the median of the valid cells rather than a zero that would divide the likelihood by nothing, with a warning saying how many. In the time-resolved case the same fill runs one axis further out: an entry that measured nothing takes its own cell's median over the timesteps that did, and only a cell that measured nothing at all falls back on the median over the cells that did. Such cells are normally flagged, and a flagged cell is dropped from the likelihood whatever noise it was given; the fill itself does not read the flags, so an *unflagged* cell with no valid noise is included at the median. Take the warning as saying which cells to check rather than as a guarantee they carry no weight. `SIGMA_SPECTRUM` is optional in the MS format: if it is absent, unreadable, covers a different set of channels from the ones being read, or holds no positive finite value anywhere — a column that was never filled in — the read falls through to `SIGMA` with a warning. If neither column is usable nothing is invented — a noise scale invented on the spot would silently re-weight the entire fit — so the read warns and leaves the noise unset. Setting `noise_jy` is then what supplies it, and is how such an MS is run; left null, the run stops with an error naming this option.

  A scalar may still be given, applying to every visibility. `0` is rejected rather than treated as "no override" — zero noise divides the likelihood by nothing, so whichever was meant, say it. `true`/`false` are rejected too: YAML booleans reach `float()` as 1.0 and 0.0, and a run on a uniform 1 Jy noise nobody asked for is plausible enough to go unnoticed. A path to an `.npz` is also accepted, for a noise measured out of band; it must carry one of, most specific first:

  | key | shape | meaning |
  |---|---|---|
  | `sigma_bl_freq` | `(n_bl, n_freq)` | per-baseline, per-channel noise, used as given |
  | `sigma_bl` | `(n_bl,)` | per-baseline noise, used as given |
  | `s_ant` | `(n_ant,)` | per-antenna noise, combined as `sqrt(s_p^2 + s_q^2) / sqrt(2)` |

  `sigma_bl` and `s_ant` must be one-dimensional, `s_ant` must cover every antenna the observation's baselines are formed from, and the values read must be real, positive and finite: every entry of `sigma_bl_freq` or `sigma_bl`, and, for `s_ant`, every antenna this observation actually correlates. A file of per-antenna noise may legitimately cover a whole array, and an entry for an antenna these baselines never use cannot mis-weight anything, so those entries are deliberately not policed. A complex array is rejected rather than read as its real part, and so are boolean and string arrays — only an integer or floating-point array is read as a noise, since `astype(float)` would otherwise turn a file of flags into a uniform 1 Jy and parse a file of text into whatever the strings spell. An override is used exactly as given, so it is *not* repaired the way an MS column is: a file carrying an entry that is not a noise is rejected, naming the key and how many entries offend, rather than having part of the user's own answer filled in for them. The median fill above applies to the MS columns only. No override is time-resolved — there is no key for a time axis, and a scalar, per-baseline or per-(baseline, channel) override applies to every timestep — so an MS whose noise genuinely varies over the observation is best read from its own columns.

  The values are checked again after conversion to the precision the run works in (`model.precision`). Under single precision a value like `1e-50` underflows to zero — which would divide the likelihood by nothing — and `1e40` overflows to infinity, so a file that is valid as written but not at the run's precision is an error naming the dtype, not a silent re-weighting.

  **`noise_jy` is in the frame of `data_col`, i.e. before `gain_table` is applied.** With a gain table, leave it null and let the MS's `SIGMA` carry the noise rather than pre-scaling it by hand — the table is divided out of the noise as well as the data, so a value given here would be scaled a second time.

* `gain_table`: Path to a CASA calibration table — from `gaincal`, `flux-calibrate`, or anything else that writes one — or an ordered list of them. The gains are divided out of the visibilities **and the noise** once, when the MS is read:

  ```
  vis_obs   = DATA  / (g_p conj(g_q))
  sigma_cal = SIGMA / |g_p conj(g_q)|
  ```

  so everything downstream — priors, the RFI and astronomical models, chi², and the results written back to the MS — lives in one frame, the calibrated one, and the gains are applied once instead of on every forward pass. Carrying the noise with the data is the point of using a table rather than scaling the data by hand: get it wrong and chi² is off by `|g|²`. Scale `ast_vis.GPVisAst`'s `std_jy` by k alongside it if you are setting a width by hand rather than measuring it.

  The division happens in memory, so `data_col` on disk is untouched and still raw. The results writer therefore removes the same layer again when it writes the `TAB_*` columns and the weights; the run hands it this list automatically, and `tab2MS` reads it from the run's record, with `-gt` naming tables that have moved since — see [Output](output.md).

  A table is solved on whatever `(frequency, time)` grid the calibrator chose, so it is placed on the observation's grid first. Matching is **by value**, not by index — a time within 1 ms and a channel within 1e-6 of the band centre frequency count as the same sample — which is what lets a table solved on a master MS apply to a subset carved out of it, in whatever channel order the subset was written. The times matched are the MS's own `TIME` column on the scale it declares (`times_mjd`), not the UTC-normalised `times_jd`, because a caltable's `TIME` is a copy of the MS's: declared frame to declared frame is exact, where the UTC coordinate of a TAI-declared MS is 37 s away.

  Where the grids do not coincide the gains are interpolated **linearly in amplitude and unwrapped phase, never in real and imaginary parts**: two unit gains 60° apart average to `|g| = 0.87` in real/imag, so the data would be divided by a gain no antenna ever had and the flux scale would move by 13 %. The phase is unwrapped in **two dimensions** — along frequency within each timestep, and then the timesteps onto one another by whole turns — and stays a real surface through both interpolation stages, `exp(i·phase)` being applied once at the end. A `B` table winds across the band through a residual delay and around the ±π branch cut in time, so interpolating the stored angles across such a step averages the two sides of the cut into a gain pointing the wrong way; rebuilding a complex gain between the two stages loses the branch just as badly, and tears the band by a whole turn at whichever channel crossed the cut. **Beyond the solved range the edge value is held**: a table that does not reach the start of the observation calibrates it with the earliest solution it does have.

  **The table has to sample the phase below half a turn, and nothing here can check that it did.** Unwrapping recovers a phase only where the solutions sample it: a genuine change of more than π between two adjacent solved samples — between two solved channels, or between two solution intervals of a phase slewing faster than the calibration cadence follows — is simply not in the table, because complex solutions carry the phase modulo 2π. Such a step aliases to the shorter branch and is taken as such: a true `0 → 1.5π` evolution between two solutions interpolates to `−0.25π` half way, not `+0.75π`. This is the same assumption `np.unwrap` makes, applied coherently across the band rather than channel by channel, and it is undetectable from the data — it is a requirement on the calibration that produced the table (solve finely enough in both axes), not something the interpolation can warn about. A step of exactly π is the boundary case, and is left as written rather than turned into a half turn of the opposite sign.

  A flagged or zero solution is an *absence*, not a value: the interpolation bridges across it from the solutions either side, exactly as it bridges a coordinate the table never sampled. Only an antenna with no valid solution anywhere has nothing to interpolate from — its gain is 1 and its visibilities are flagged, **even when `exclude_flagged: false`**, since a visibility nobody calibrated is not data.

  With a list, **each table is interpolated onto the observation's grid and only then are they composed**, `g_total = Π gᵢ` in the order given. The two orders disagree: two amplitudes ramping 1 → 3 give `2 × 2 = 4` half way when each is interpolated first, and `(1 + 9) / 2 = 5` when the product is interpolated, which is an artefact of fitting a quadratic with a straight line.

  Each table prints one coverage line as it is read, giving the fractions of the observation's samples whose gain was taken exactly from a solution, interpolated between solutions, held from an edge, or left unsolved — a table that turns out to cover the observation mostly by extrapolation says so rather than being applied in silence. Each sample is classified by the support it was actually built from, so a table whose solutions run along a diagonal reports the edge-holds it really performed rather than the rectangle its two axes span. The coverage line is also what catches a table whose `TIME` was written on some other unit or scale, which is assumed rather than read: it would report no exact cover at all.

* `exclude_flagged`: Leave the samples the MS flags out of the likelihood. Default `false`, because a strong emitter some other task flagged is often exactly the data tabascal is here to recover. The flags are read either way: `ast_vis.GPVisAst`'s `std_jy: data` measures the sky from the samples nothing flagged, whatever this says.
* `save_rfi_per_sat`: Also store the fitted RFI visibility **split per satellite** in the results `.zarr`, as `rfi_vis_src (sample, src, bl, freq, time)` with a `norad_id` coordinate naming the satellite behind each `src`. Default `false`.

  It is a diagnostic for astronomical signal leaking into the RFI model: a genuine satellite is a clean streak in exactly one per-source image, while a feature that appears in several is sky flux the model has split across satellites — which reduced chi² is blind to, since the split costs it nothing. Write the sources into MS columns with [`tabascal rfi-per-sat`](output.md) and image one at a time.

  Off by default because it is not free. The stored array is `n_rfi` times the size of `rfi_vis`, and filling it costs `n_rfi` extra evaluations of the run's own RFI-visibility op — one per satellite, each over the whole source axis with the other satellites' amplitudes held at zero, which is what keeps the evaluation inside the RFI-axis sharding rather than gathering the fine grids onto one device. That is a few forward passes' worth of work at the end of a fit, not a second fit, but it is `n_rfi` × the *storage* forever.

  **The multiplier is on disk only.** Each `(sample, satellite)` block is written into the results zarr as it is evaluated — the store is created before the first evaluation and filled one chunk at a time — so the decomposition is never assembled in memory. What it adds to the writing process is a small multiple of one block, `sizeof(rfi_vis) / n_sample`, whatever `n_rfi` is: the block on the device, its copy on the host, and whatever the chunk write buffers. On disk it is chunked one satellite per chunk, so reading or imaging a single source does not pull the rest of them in either.

  Padded sources are not stored: under sharding the satellite list is padded to a multiple of the device count with dark dummies, and only the real satellites get a `src` slice. The sources sum back to `rfi_vis` exactly in exact arithmetic; in floating point the split re-associates the op's single reduction over (source, integration sample), which is round-off on fitted grids (~2e-16 relative in double, ~6e-8 in single) but is bounded by the *fine-grid* terms rather than by the coarse visibilities — see [the per-satellite columns](output.md) for the case where those two differ by everything.

## Plots

The `plots` section defines which plots of predictions to create. These produced plots are saved in the run directory's `plots/`, their file names prefixed with the run's `-n` name. These are defined as follows

```yaml
plots:
  init: True
  truth: False
  prior: True
  prior_samples: 100
```

The above configuration will plot the predictions for the initial parameters and the prior distributions. To plot the prediction from the prior, 100 samples will be drawn from the prior and then pushed through the forward model to get a predicition. The `truth` plots can only be included if TABASCAL is being run on a simulation created with `sim-vis`.

`losses: True` plots the run's [optimiser trace](#optimiser-trace) to `<name>_opt_loss.pdf`, against iteration on the left and wall-clock time on the right: the loss, and with `opt.trace_path` set the reduced chi-squared and, on a simulation, the RMSEs too.

## Seed

```yaml
seed: 1
```

`seed` is the one random seed of the run, a top-level key. Absent takes the default, 1, and any integer, 0 included, is the seed it says. Anything else — `null`, `true`, `1.5`, `"7"` — is an error naming `seed`. The run key is `PRNGKey(seed)`, and each component that draws folds its own fixed tag into it: `ast_vis.GPVisAst` with `init: sample` draws under `ast` and `rfi_signal.*` with `init: sample` under `rfi`, so adding or removing a component never shifts another's draw. A sampled start is therefore not the one earlier versions drew, even with the seed unset: astronomical sampling used to draw from `PRNGKey(1)` and RFI sampling from a separate seed `123` (GitHub #256). With neither init set to `sample` the fit makes no random draw and the seed changes nothing; prior plots (`plots.prior`) still draw from it, but they never touch the fit. The run header says which of these apply.

The fit is always the maximum a posteriori (MAP) optimisation below; `opt.max_iter: 0` skips it and writes only the prediction at the initial parameters.

## Optimisation

The `opt` section gives the parameters for the optimiser. An example is given below.

```yaml
opt:
  epsilon: 1e-1
  max_iter: 10000
  optimizer: null
  schedule: null
  stop: null
  checkpoints: null
  init_jitter: null
  trace_path: null
```

* `epsilon`: This is the optimiser step size
* `max_iter`: The number of optimiser steps in all, default `1000`. `0` runs no fit.
* `optimizer`: Which optax optimiser to run and with which settings, or `null` (the default) for `adabelief` with optax's defaults. See [Optimiser](#optimiser).
* `schedule`: Step-size schedule across the fit, or `null` (the default) to hold `epsilon` constant. See [Step-size schedule](#step-size-schedule).
* `stop`: End the fit once the loss stops moving, or `null` (the default) to run every step.
* `checkpoints`: Steps after which to write the parameters to a file, or `null` (the default) for none.
* `init_jitter`: A seeded perturbation added to the start before the fit, or `null` (the default) for none. See [Start jitter](#start-jitter).
* `trace_path`: Path of an `.npz` file to record the optimiser's per-iteration metrics to, with its loss and time, or `null` (the default) for the loss and time alone in `results/trace.npz`. A relative path is taken inside the run's directory, so each run keeps its own trace; an absolute one is used as given. See [Optimiser trace](#optimiser-trace).

### Optimiser

`optimizer` names the optax optimiser, with or without a schedule. A name alone takes optax's defaults; a mapping adds that optimiser's scalar arguments under their optax names, and `clip_norm`, which clips the gradient's global norm before the optimiser sees it. The step size is always `epsilon` (or the schedule), never an argument here.

```yaml
opt:
  optimizer: adam
  # optimizer: {name: adabelief, b1: 0.95, eps: 1e-12}
  # optimizer: {name: adamw, weight_decay: 1e-4, clip_norm: 1.0}
  # optimizer: {name: sgd, momentum: 0.9, nesterov: true}
```

The section is checked when the config loads: an unknown optimiser, schedule `kind` or key is an error then, not at the start of the fit. The names are `adabelief`, `adam`, `adamw`, `amsgrad`, `nadam`, `radam`, `adamax`, `yogi`, `lion`, `lamb`, `novograd`, `rmsprop`, `sgd` and `adagrad`. An argument the optimiser does not take is refused by name at run start, with the list it does take. So is a number outside the range the optimiser's update is defined on: the decay rates (`b1`, `b2`, `b3`, `decay`) and `momentum` must lie in `[0, 1)`, `eps` must be above 0, `eps_root`, `weight_decay` and the initial accumulators `>= 0`, and `radam`'s `threshold` above 4, each as the run's precision holds it. `rmsprop` does not take `centered` and `bias_correction` together. A mapping without `name` is `adabelief`.

### Step-size schedule

The fit runs one optimiser for all `max_iter` steps so its moments carry through every step and the step compiles once. When `schedule` is `null` (the default), the step size stays at `epsilon`; setting `schedule` varies it over the `max_iter` steps.

```yaml
opt:
  epsilon: 0.2
  max_iter: 2000
  schedule: {kind: step, boundaries: [1000], factor: 0.1}  # 10x drop halfway
  # schedule: {kind: exponential, final_factor: 0.01}      # 0.2 -> 0.002, smoothly, by step 2000
  # schedule: {kind: cosine, final_factor: 0.0}            # half a cosine from 0.2 to 0
  # schedule: {kind: linear, final_factor: 0.1}            # a straight line from 0.2 to 0.02
  # schedule: {kind: step, boundaries: [500, 1500], factor: [0.3, 0.1]}  # 0.2, 0.06, 0.006
  # schedule: {kind: cosine, warmup_steps: 100}            # up from 0 over 100 steps, then the cosine
  # schedule: {kind: constant}
```

* `step`: multiplies the step size by `factor` (default 0.1) after each step in `boundaries`, so the first N steps of `boundaries: [N]` run at `epsilon`. `factor` is one number for every boundary or a list with one per boundary. The boundaries must increase and stay below `max_iter`.
* `exponential`: `epsilon * final_factor ** (step / max_iter)`, with `0 < final_factor <= 1`.
* `cosine`: half a cosine from `epsilon` down to `final_factor * epsilon` (default 0) at `max_iter`.
* `linear`: a straight line from `epsilon` down to `final_factor * epsilon` (default 0) at `max_iter`.

Every kind also takes `warmup_steps` (default 0) and `warmup_factor` (default 0): the first `warmup_steps` steps rise linearly from `warmup_factor * epsilon` to `epsilon`, and the schedule starts from there. The decays still end at `max_iter`, so they run over the `max_iter - warmup_steps` steps left, and `step` boundaries still count from the start of the fit, so they must come after the warmup.

`stop: {window: W, rtol: r, min_steps: M}` ends the fit after step n once n is at least M and 2W, and the mean loss over steps n-W+1..n differs from the mean over the W steps before by at most r times the latter's magnitude. The loss is the negative log posterior per data point, so with a large constant offset in it a relative change is smaller than the change in fit; choose `rtol` with a trace of the loss to hand.

`checkpoints: [1000, 2000, 4000]` writes the parameters after each of those steps to `checkpoints/<map_pred name>_step<N>.npz` in the run's `results` directory, so one long run can be scored at several step counts. `tabascal.opt_schedule.load_checkpoint(path)` returns `(params, step, trace_loss)`, the parameters keyed as the model names them, which `Predictive` takes. `trace_loss` is the trace's loss for that step, which the step evaluated before its own update, so it lines a checkpoint up with the trace but is not the loss at the saved parameters. A step the fit does not reach because `stop` ended it first is not written.

### Start jitter

A config whose inits are all deterministic (e.g. `init: matched-filter` on `rfi_signal`, `init: prior` on `ast_vis.GPVisAst`, `init: prior` on `gains.ConstGains`) makes no random draw: its start does not depend on `seed` (reruns differ at most by the backend's round-off, see #273), so they cannot show how far apart two fits of the same data land. `init_jitter` adds a draw to the start, so an ensemble over `seed` can.

```yaml
opt:
  init_jitter: 0.05                                 # every block, absolute
  # init_jitter: {rfi: {relative: 0.01}, ast: 0.05} # per block
```

Every fitted parameter is a standard-normal latent, so an **absolute** scale is in units of the prior width: `0.05` moves each latent by 5 % of its prior standard deviation. A **relative** scale is a fraction of the rms of that block's own start, for starts such as the matched filter's that sit far from the prior mean; it is an error on a block that starts at zero, where it would add nothing. A number applies to every block, and a mapping names blocks, each either a parameter name (`rfi_k_r_base`) or its prefix up to an underscore (`rfi`), the longest match winning. Blocks a mapping leaves out are not jittered, and a block that names no parameter is an error.

The rms is taken without squaring the start itself, so a block near either end of its dtype's range keeps its jitter. A block made only of subnormal values may read as zero on a backend that flushes them, and a relative jitter on it is then refused as a zero start.

Each parameter draws from `seed` under the tag `init_jitter` folded with its own name, so its jitter does not depend on the other parameters, and is independent of a sampled start (`init: sample`). The jitter is applied before the init prediction, so `init_pred` is the start the fit actually took, and the run header names it. With `init_jitter` null nothing is drawn and the start is the very arrays the components built, as without the key.

### Optimiser trace

Two models cannot be compared on their loss curves. The loss is a negative log *joint*, so its prior term scales with the latent dimension of whichever parameterisation is running — `gains.UnitaryGains`, which fits no gain at all, and `gains.ConstGains`, which fits $2 n_\text{ant} - 2$ parameters, do not put their losses on a common scale. And loss *per iteration* hides the cost of an iteration, so a model that converges in fewer but more expensive steps looks better than it is.

Every run records, once per optimiser iteration, its loss and the wall-clock time the iteration finished, in `trace.npz` in the run's `results` directory. That costs nothing measurable: the optimiser reads every loss back from the device anyway, and the time is one clock read after it.

Setting `trace_path` adds the metrics fixed by the data rather than by the parameterisation, and writes the trace to that path instead. The metrics are read out of the same forward pass as the loss, so they cost a few elementwise reductions per iteration rather than a second evaluation of the model; on an SKA-Low run of 128 stations and 8 channels on a GH200 that was about 2 ms a step, or 1.4% of the optimiser's time. They do take a separately compiled step, so with `trace_path` left `null` the optimiser runs the same compiled step as it always did and its result is unchanged.

Set the `TAB_LOSS_TRACE` environment variable to override `trace_path` for a single run, for tracing a config that should not be edited. Under multiple processes every process computes the metrics or none does — they all evaluate the same model and must run the same program — and one file is written, by the first process.

The file is written once, at the end of the run, and holds one array per key, each of length `max_iter` (or fewer when `stop` ends the fit) with one entry per iteration:

| Key | Present | Meaning |
|---|---|---|
| `loss` | always | The optimiser's own loss, the negative log joint divided by `vis_obs.size` |
| `time_s` | always | Seconds from the start of the first iteration to the end of this one, measured after the device sync that reads the loss — so it bounds work completed, not work dispatched. The first iteration includes the step's compilation; the step compiles once per fit. A checkpoint write or a `stop` check after a step is not in that step's time but in the next one's, if another step runs; neither after the last step, nor writing the trace file, is in any |
| `chi2` | with `trace_path` | Reduced chi-squared of the observed visibilities, flag-masked and weighted by the resolved noise, exactly as the value printed at init and opt |
| `vis_ast_nrmse` | with `trace_path` and truth | RMSE of the recovered astronomical visibilities against the simulation truth, over the representative noise |
| `vis_rfi_nrmse` | with `trace_path` and truth | RMSE of the recovered RFI visibilities against the simulation truth, over the representative noise |

The `nrmse` keys need a truth to score against, so they appear only on a dataset simulated with `sim-vis`. Every entry is recorded at the parameters that produced that iteration's gradient, i.e. *before* its update — so the first entry is the value at the initialisation, and the last is one update behind the reported optimum.

## Astronomical Signal

The astronomical visibility Gaussian process is configured directly under `ast_vis.GPVisAst` inside `model.components`. An example is shown below.

```yaml
model:
  components:
    - ast_vis.GPVisAst:
        init: prior
        mean: zeros
        freq_pad_factor: 2.0
        time_pad_factor: 2.0
        transform: dft
        baseline_block_size: auto
        cutoff: 1e-6
        std_jy: data
        corr_freq_hz: null
        fov_deg: 5
        gammas: [5, 5]
```

* `init`: Where the parameters start. `prior`, the default, starts at the prior mean, i.e. at whatever `mean` is set to; `sample` draws one realisation of the prior's *shape* — note that it is narrower than the prior itself by a factor of √2, which [#217](https://github.com/epfl-radio-astro/tabascal/issues/217) tracks, and is why it is not the default; `data` starts at the observed visibilities themselves, RFI and all, attributed to the sky; `zeros` starts at an identically zero sky; and `truth` starts at the simulated astronomical visibilities. `zeros` and `prior` are the same starting point at the default `mean: zeros`, and part company once the prior mean is the data. `truth` reads the tab-sim `.zarr` beside the measurement set, so it is only possible on a dataset simulated with `sim-vis` — as is `plots.truth`, which reads the same truth; a config asking for either without a readable zarr stops before the run starts rather than deep inside component setup.
* `mean`: The mean of the prior distribution: `zeros`, the default, or `data`, the observed visibilities.
* `freq_pad_factor`: This defines the size of the padding used when modelling the signal in the Fourier domain. The signal is modelled in the Fourier domain where periodicity is assumed on some interval. If `freq_pad_factor: 1.0` is given then the interval is the interval of the data itself and will lead to periodic solutions.
* `time_pad_factor`: This defines the padding used in the time axis of the signal. It is the time axis equivalent to `freq_pad_factor`. It also sets how slow a variation the sky model can follow: the padded axis's modes are spaced `1 / (n_time_pad * int_time)`, and a baseline whose maximum fringe rate is below the first of them has every mode but the zero one suppressed by its prior, so its sky is fitted as all but constant in time. The shortest baselines fringe slowest, so they set what is needed. `auto` pads until the first mode reaches the slowest baseline's fringe rate, and no less than `2.0`, which keeps the ends of the observation clear of the periodic wrap-around when every baseline is fast enough to need nothing; the factor it came to is written back to the run's config. With a number, the run prints the slowest and fastest fringe rates and the factor `auto` would choose. The time modes that survive `cutoff` grow in proportion to the padding, and under `transform: fft` so does the padded grid; the default `transform: dft` never forms the grid, so a large factor costs it only the extra modes.
* `transform`: How the latent modes become visibilities. `dft`, the default, applies one small matrix per axis, sized by the modes that survive `cutoff`: the pad, the inverse transform and the crop are one linear, separable map, so the padded Fourier grid is never formed and the largest array is the visibilities themselves. `fft` pads the modes up to the padded grid, inverse-transforms it and crops the padding away. The two agree to round-off in value and in gradient. They differ in cost: the matrices cost the surviving modes times the data length on each axis, where the FFT pays for the whole padded grid. The sky is smooth in frequency, so with `corr_freq_hz` set to a bandwidth near the observed one only a few delay modes survive and `dft` is the faster at every band width, as well as the lighter.

    `corr_freq_hz: null` is the exception. No roll-off keeps every delay mode, the frequency matrix becomes square in the channel count, and on a wide band `fft` is the faster. Set `corr_freq_hz` on any wide band, which [its entry](#astronomical-signal) asks for anyway.

* `baseline_block_size`: The number of baselines `GPVisAst` transforms per step of its scan over the baseline axis: `auto`, the default, picks it from the transform; a whole number sets it outright, under either transform; `null` puts every baseline in a single step. It is purely a memory strategy: baselines are independent, so the result does not depend on it, and unlike the RFI scans there is no checkpoint on the body — the transform is affine in the parameters, so its derivative is a linear map with no primal intermediates to store.

    Under `transform: fft`, doing every baseline at once holds an `(n_bl, n_freq_pad, n_time_pad)` array several times over — most of it discarded by the crop. Each padded axis is `n + 2 * floor(n * (pad_factor - 1) / 2)`, so at the default factor of `2.0` it is about twice the data axis. The scan replaces `n_bl` in that shape with the block, and `auto` sizes the block so that one step's padded grid stays inside a fixed budget. Under `transform: dft` the only transient is the intermediate of two matrix products, so `auto` is a single step over every baseline -- the scan has nothing large left to bound, and its stack of per-step outputs is a cost of its own.

  Under `fft`, `auto` exists because a block that does not bind costs scan steps for nothing. On a narrow band a fixed block splits the baselines into many steps with no memory saved; sized from the grid, such an observation runs in one step, and a wide band still blocks.
* `cutoff`: This is the relative cutoff for Fourier components. The power spectrum is calculated and a mode is kept when its value is above `cutoff` times the largest **on each axis**, reducing the number of parameters to fit. It does not change the *width* of the prior: the normalisation to `std_jy` happens after the cut, so changing it changes how many modes are fitted, and with them the correlation structure the prior can express, but not how much sky flux it expects. It must be a positive number **below 1**, since it is relative to the largest mode on each axis and at 1 every mode is cut. Defaults to `1e-6`.

The prior covariance parameters (`std_jy`, `corr_freq_hz`, `fov_deg`, `gammas`) sit flat on `ast_vis.GPVisAst` (just as `std_jy`, `corr_freq_hz`, `corr_time_s`, and `gammas` sit flat on [`rfi_signal.*`](#rfi-signal)). Unknown keys are rejected by name rather than ignored, so a `gamma` written for `gammas` is caught immediately on load.

The astronomical and RFI GP priors differ in two ways: `GPVisAst` takes its time scale as a **field of view** (`fov_deg`), because a sky source's coherence time is its fringe rate, where an emitter's is a property of the emitter and is given directly as `corr_time_s`; and `corr_freq_hz: null` means no roll-off at all on `GPVisAst`, whereas `rfi_signal.*` uses `corr_freq_hz: half_band` for half the observed band.

The parameters of the covariance are defined as

* `std_jy`: The width of the prior on the astronomical visibilities, in Jy — the standard deviation of the *complex* visibility about its prior mean, $\sqrt{E|V-\mu|^2}$. At the default `mean: zeros` that is exactly `rms|V|`. Under `mean: data` the prior is centred on the observed visibilities and `std_jy` is the scatter allowed around them rather than the total amplitude, which is then $\sqrt{\mathtt{std}^2 + |\mu|^2}$. The power spectrum is normalised to it, so this *is* the prior width: not its square, not its square root, and not a constant times it.

  **`data`, the default**, measures it for you: `rms|V|` per baseline over the samples nothing has flagged. At the default `mean: zeros` that is exactly what `std_jy` is defined as, so there is no conversion in between (under `mean: data` the two differ, since the prior is then centred on the visibilities rather than on zero), and it gives one width per baseline rather than one for all of them.

  **It measures whatever is in the unflagged samples, RFI included.** Where the contamination has been flagged, the estimate is the sky. Where it has not, the estimate is the contamination: on the shipped 8A simulation, whose RFI is unflagged because modelling it is the job, `data` returns about 11 Jy against a true sky under 3. It prints what it measured and warns when nothing -- neither the MS nor the gain table -- excludes a single sample. Note that it reads the MS's flags directly, **whatever `data.exclude_flagged` is set to**, along with the samples no gain table could calibrate — those answer different questions. `data.exclude_flagged` decides whether tabascal declines to *fit* a flagged sample; this decides where it is willing to *measure a clean sky* from. A strong emitter flagged by some other task is exactly the data tabascal is here to recover, so you want it in the likelihood and out of the amplitude estimate, and that is what you get. An uncalibratable sample is out of both: it kept a unity gain where its neighbours were divided by a real one, so it is not on the same flux scale as the data around it. [#220](https://github.com/epfl-radio-astro/tabascal/issues/220) tracks estimating it from the RFI model's own view of which samples are clean, which is what would make the default estimate the sky rather than the sky plus whatever sits on top of it.

  **To set it by hand**, take the visibility amplitude in a channel with no visible RFI. The shipped configs are set from the true sky of the simulation each runs on, at half the widest baseline's amplitude, so every baseline's sky sits inside 2 σ of the prior. Covering the widest at 1 σ instead was measurably worse on both counts: on the FixedOrbitFine case it cost 17 % of the astronomical accuracy (NRMSE 0.2089 against 0.1784) and raised the coherent bias from 1.2 σ to 1.8 σ. Where no such channel exists, the amplitude of the shortest baselines is the usual stand-in, since they see the most sky flux and the least resolved structure. It is a prior width, not a measurement, so being within a factor of a few is enough — what matters is that it is the right order of magnitude and that it means the same thing from one config to the next.

  **Why it is a width and not a power.** `cutoff` exists to drop modes that carry no power, and `gammas` and `fov_deg` shape the roll-off; none of them is a statement about how bright the sky is, so none of them moves this number. The spectrum is normalised to `std_jy` after the cut, which is what makes that true.

  Every baseline gets this width. The time-axis knee is that baseline's own maximum fringe rate, so each baseline's spectrum is normalised separately; unnormalised, the shipped configuration spans a factor of 1.23 across its baselines.

  It is a deliberately weak, generic prior rather than a model of the sky: a real sky puts more correlated flux on short baselines than on long ones, which resolve it out, so giving every baseline the width you read off the shortest ones is permissive on the longest. That permissiveness is what lets an astronomical model absorb RFI, so it is worth knowing about; [#219](https://github.com/epfl-radio-astro/tabascal/issues/219) tracks giving the width a baseline-length envelope. The alternative — letting the width fall out of each baseline's fringe-rate knee — is not better: that varies with temporal bandwidth, which is not sky amplitude either.

  [`rfi_signal.*`'s `std_jy`](#rfi-signal) means the same thing — the typical `rms|V|` in Jy — so one measurement sets either prior. What differs is internal: `vis_ast` is the modelled quantity, while `rfi_A` is a per-antenna amplitude the visibility is quadratic in, so the RFI prior takes a square root that this one does not. In both components the number you read off the data is the number you write down.
* `corr_freq_hz`: The bandwidth, in Hz, over which the astronomical signal stays correlated. It sets the knee along the frequency axis, and that axis is a **delay**: the modes there are `fftfreq(n_freq, chan_width)`, in inverse Hz, so the knee is `1 / (2 * pi * corr_freq)` seconds — the same conversion `rfi_signal.*`'s `corr_freq_hz` makes. `null`, the default, is no roll-off along that axis at all: every delay mode is kept and none is preferred.

  It has **no effect on a single-channel observation**, where the only delay mode is zero, which is why every shipped config leaves it unset. On a wide band it is worth setting: the sky is smooth in frequency, so its power belongs at low delay, and the value to give is a bandwidth comparable to the one observed rather than a narrow one. A useful sanity check: the delay axis only runs out to `1 / (2 * chan_width)` — 2.4 µs for 209 kHz channels, whatever the channel count — and the knee sits at `k0 = 1 / (2 * pi * corr_freq)`. Comparing the two says how much of the axis the roll-off touches. At `corr_freq = chan_width / pi` (67 kHz for those channels) the knee lands exactly on the far end, where the outermost mode is still suppressed to 0.32 of the peak: that is where the roll-off bites hardest across the band, not where it stops mattering. It takes about ten times smaller — under 7 kHz — before the outermost mode is within 3 % of the peak and the axis is effectively flat. A correlation bandwidth of one observed band puts the knee at `1 / (pi * n_freq)` of the axis, keeping the lowest delays and cutting the rest, which is what a sky smooth in frequency should look like.

* `fov_deg`: The field of view in degrees used to set the maximum astronomical fringe rate (the knee `k0` of the time-axis power spectrum). It is the *full* field of view, i.e. the angular diameter out to the first null of the primary beam; the maximum source offset from the phase centre is `fov_deg / 2`. `primary_beam`, the default, is the primary-beam field of view of the telescope, `2 * 1.22 * lambda / D` (null-to-null), from the dish diameter `D` and frequency read from the MS file.
* `gammas`: The rate of drop off in the power spectrum. As $\gamma \rightarrow \infty$, the power spectrum tends to a Gaussian with width set by `corr_freq_hz` in the frequency axis and inferred from `fov_deg` in the time axis.

### A fixed sky of discrete sources

The GP sky above is flexible: it has per-baseline freedom, so a free per-antenna gain can be absorbed into it and is a flat direction of the likelihood. A source with a *known* position, flux and shape is rigid, and so anchors the gain. That sky needs two components: {class}`~tabascal.components.ast_signal.FixedDiscreteSky` (which requires `point_sources`) to read the catalogue and {class}`~tabascal.components.ast_vis.DiscreteSkyVis` (`source_block_size`, `uvw_sign`) to turn it into visibilities:

```yaml
model:
  components:
    - ast_signal.FixedDiscreteSky:   # runs before DiscreteSkyVis, which reads it
        point_sources:
          - {name: Fornax A, ra_deg: 50.6738, dec_deg: -37.2083, I_jy: 750.0, ref_freq_hz: 154.0e6, alpha: -0.77}
    - ast_vis.GPVisAst               # optional
    - ast_vis.DiscreteSkyVis:
        source_block_size: 128
    - gains.UnitaryGains
```

`FixedDiscreteSky` writes the sky into the model state and `DiscreteSkyVis` reads it, so `FixedDiscreteSky` runs first, wherever it is listed. `DiscreteSkyVis` *accumulates* into `vis_ast` rather than assigning it, so it composes with `ast_vis.GPVisAst` — with both listed, `vis_ast` is the GP plus the fixed sources, and since `vis_ast` is zeroed before the components run the two may be given in either order. Neither component has any free parameters.

Sources are either the inline list above or a path to an OSKAR sky model file:

```yaml
model:
  components:
    - ast_signal.FixedDiscreteSky:
        point_sources: /path/to/sky.osm
```

The inline form requires `ra_deg`, `dec_deg` and `I_jy`, and optionally takes `name`, `ref_freq_hz`, `alpha`, `Q_jy`, `U_jy`, `V_jy`, `rm_rad_m2`, `fwhm_major_arcsec`, `fwhm_minor_arcsec` and `position_angle_deg`. Each name carries its unit, which is the unit of the OSKAR column of the same quantity. That list is exhaustive and case-sensitive: any other field is an error rather than being ignored, since a typo would otherwise change the source in silence — `fwhm_maj` for `fwhm_major_arcsec` would leave a Gaussian modelled as a point. An optional field is left out to take its default; `null` and any other unreadable value (`alpha: ""`, `ref_freq_hz: false`) is an error rather than a fallback to the default. The file form is the OSKAR sky model, which is what [Karabo](https://github.com/i4Ds/Karabo-Pipeline) emits: one source per line, fields separated by whitespace and/or commas, `#` starts a comment, and blank lines are skipped.

`I` is the *integrated* flux of the source, and that is what appears on a zero-length baseline in any direction — there is no `1/n` applied to it. (The measurement equation carries the sky *brightness* as `B/n`, because the solid-angle element is `dl dm / n`; for a discrete source of integrated flux `S` the brightness is `S` times a delta function of solid angle, and the two factors of `n` cancel exactly.)

| # | Column | Units | Meaning |
|---|---|---|---|
| 1 | RA | deg | Right ascension |
| 2 | Dec | deg | Declination |
| 3 | I | Jy | Stokes I at the reference frequency |
| 4 | Q | Jy | Stokes Q |
| 5 | U | Jy | Stokes U |
| 6 | V | Jy | Stokes V |
| 7 | Reference frequency | Hz | Frequency at which the Stokes fluxes are quoted |
| 8 | Spectral index | — | `alpha` in `I(nu) = I (nu / nu_ref)**alpha` |
| 9 | Rotation measure | rad/m² | |
| 10 | FWHM major | arcsec | Gaussian major axis; `0` for a point source |
| 11 | FWHM minor | arcsec | Gaussian minor axis; `0` for a point source |
| 12 | Position angle | deg | Major-axis position angle, north through east |

A row need not carry all twelve fields, but only three lengths are meaningful, and they follow OSKAR's own fixed-format reader:

* **3 to 9 columns** — the leading columns above, with the rest defaulting to zero. `ra dec I` is a valid flat-spectrum point source.
* **11 columns** — the *legacy* layout: columns 1-8 as above, then FWHM major, FWHM minor and position angle, with no rotation measure (it defaults to zero). This is not the 12-column layout with one field missing; read as though it were, the major axis lands in the rotation-measure column and a perfectly ordinary Gaussian is rejected as polarised.
* **12 columns** — the full modern layout.

**10 columns, or 13 and more, are rejected**: 10 is a half-specified shape (a major axis with no minor axis or position angle) and 13+ is not the format.

Two points about the columns themselves:

* **Polarisation is parsed but not modelled.** A non-zero Stokes Q, U or V, or a non-zero rotation measure, is *rejected* with an error naming the source, rather than being silently dropped. The whole format is accepted so that modelling polarisation later ([issue #151](https://github.com/epfl-radio-astro/tabascal/issues/151)) widens what these values mean rather than changing what the file may contain.
* **A spectral index needs a reference frequency.** A non-zero spectral index with no positive reference frequency is an error, since falling back to a flat spectrum would put the source at the wrong flux in every channel with nothing in the output to say so. A zero spectral index is a flat spectrum and needs no reference frequency.

A source with a non-zero FWHM is an elliptical Gaussian, which multiplies the point-source visibility by the uv-plane envelope

$$G(u,v) = \exp\left(-\frac{\pi^2}{4\ln 2}\left(a^2 u'^2 + b^2 v'^2\right)\right)$$

for FWHM $a$ (major) and $b$ (minor) in radians, where $(u', v')$ is the baseline in wavelengths rotated into the source frame, $u' = u\sin\phi + v\cos\phi$ along the major axis and $v' = u\cos\phi - v\sin\phi$ along the minor axis. The position angle $\phi$ follows the radio convention, measured from north (the $m$ axis) through east (the $l$ axis), so `position_angle_deg: 0` puts the major axis north-south and a north-south baseline is the one that resolves the source out. A zero FWHM gives $G = 1$ exactly, so points and Gaussians are the same code path and the same component.

A source more than 90 degrees from the phase centre is modelled as given, not rejected — the w term is computed exactly over the whole sphere — but it raises a warning naming the sources, since in practice it means a swapped or mis-signed coordinate rather than a real field.

* `source_block_size`: The number of sources `DiscreteSkyVis` handles per step of its scan over the catalogue, a whole number defaulting to `128`. The geometric delay array is `(n_bl, n_time, n_src)`, which for a large catalogue is the biggest array in the model; the scan replaces `n_src` in that shape with `source_block_size`, at the cost of recomputing each block in the backward pass. It is purely a memory strategy — the result does not depend on it.

* `uvw_sign`: The sign applied to each of the $u$, $v$ and $w$ axes of the measurement set's `UVW` column before `DiscreteSkyVis` uses it — three values, each exactly `+1` or `-1`, defaulting to `[-1, -1, -1]`.

The visibility equation above is written for the baseline $b = \mathrm{ANTENNA2} - \mathrm{ANTENNA1}$, but a `UVW` column may hold either that baseline or its negative, depending on the software that wrote it, and nothing in the data says which. The default negates because that is what `tab-sim` writes — `bl_uvw = ants_uvw[a1] - ants_uvw[a2]`, the same convention tabascal uses to form baselines internally — so on simulated data the fixed sky lands on top of the simulated sources. A measurement set from another toolchain may carry the opposite convention, and then the right value is `[1, 1, 1]`; the per-axis form is there for the rarer case of a column that differs on only some axes.

Getting it wrong is not obvious from the fit. Negating all three axes conjugates every visibility, which is the sky mirrored through the phase centre: the fixed sources sit in the wrong place, and since that corruption is smooth it is largely what a gain solved against a fixed sky will absorb, leaving the optimisation looking converged. The correct value is a property of the dataset rather than of the model, so it is worth establishing once per instrument or pipeline — for instance by checking the `UVW` column against the antenna positions and `ANTENNA1`/`ANTENNA2` of the same row, or by imaging a bright known source and confirming it is not reflected through the phase centre.

Note that the catalogue fluxes are in the same scale as the data the model is fit to. With data calibrated to Jy these are physical Jy; without that, the data are in raw correlator units and a Jy catalogue flux is meaningless.


## RFI signal

The RFI signal prior is configured directly on the `rfi_signal.*` component (`ComplexRFIVarAnt`, `ComplexRFIVarAntFine`, `ComplexRFIConstAnt`, or `ComplexRFIConstAntFine`), while integration and kernel options sit on the `rfi_vis.*` component (`RiemannVisFine`, `RiemannVisVariableFine`, or `AnalyticVis`), and satellite NORAD IDs, orbit-record resolution policies, and elevation masking live on the `trajectory.*` component (`FixedOrbit`, `FixedOrbitFine`, `OrbitFine`, or `NoDragOrbitFine`).

The prior is a Gaussian process in the Fourier domain rather than over a dense covariance matrix. That is a numerical requirement and not a preference: a Cholesky factorisation's jitter is absolute, so at the variance this prior carries it regularises far too weakly and returns NaN in single precision.

```yaml
model:
  components:
    - trajectory.FixedOrbitFine:
        norad_ids: [20452, 38833, 45854]
        min_elevation_deg: 0
    - rfi_signal.ComplexRFIVarAntFine:
        init: sample
        mean: zeros
        freq_pad_factor: 2.0
        time_pad_factor: 2.0
        cutoff: 1e-6
        std_jy: data
        corr_freq_hz: 1e6
        corr_time_s: 24
        gammas: [5, 5]
    - rfi_vis.RiemannVisFine:
        n_int_freq: 1
        time_int_factor: 1
        backend: ffi        # baseline_block_size is read with backend: jax only
```

All parameters on `rfi_signal.*` that overlap with `ast_vis.GPVisAst` have the same definition, except that `init` and `mean` accept `est` and `matched-filter`:

* `std_jy`: The width of the prior on the RFI signal, in Jy: the RFI's typical `rms|V|`. **The same quantity as [`ast_vis.GPVisAst`'s `std_jy`](#astronomical-signal)** — read an amplitude off the data and write it here, for either prior.

  The two get there by different arithmetic, and this is where what the number *means* differs. `vis_ast` *is* the modelled quantity, so the astronomical prior's width is the latent's width. `rfi_A` is a per-antenna amplitude and the visibility is quadratic in it ($V^\text{RFI}_{pq} = A_p A_q^*e^{i\Delta\phi}$), so the per-antenna width is $\sqrt{\texttt{std}}$ and carries units of $\sqrt{\text{Jy}}$. Both translations are internal: the number you write is `rms|V|` in Jy in both components.

  The spectrum is normalised to `std_jy` after the cut and after the roll-off, so — exactly as on the astronomical side — `gammas` and `cutoff` change which modes are fitted and how they correlate, not how much RFI the prior expects. (`sum(pk)` is `std / 2`; the factor is the complex latent, see `_LATENT_POWER`.)

  **It is one source's width, and it is stated for `rfi_signal.ComplexRFIVarAnt` (and `ComplexRFIVarAntFine`).** The normalisation `sum(pk) = std / 2` is exact and survives the transform: `latent_to_signal` pads the coefficients, inverts with `norm="forward"` and crops, so each retained coefficient reaches every output point with unit magnitude and $E\lvert A\rvert^2 = 2\sum \texttt{pk} = \texttt{std}$. For independent antennas that gives $E\lvert V_{pq}\rvert^2 = \texttt{std}^2$. Padding and cropping change which modes exist and how they correlate, not the amplitude.

  It is an *expectation*, so any one observation scatters around it — by more where the correlation structure leaves fewer independent samples in the grid, which is a property of the spectrum rather than of the normalisation.

  It is also the **instantaneous** visibility of a **zero-mean, unmasked** source: the width the prior is on, not a prediction of what a run will see. Three model steps sit in between, all of them deliberate:

  * A non-zero `mean` — `data`, `est`, `matched-filter` — adds its own power, $E\lvert V_{pq}\rvert^2 = (\texttt{std} + \lvert m_p\rvert^2)(\texttt{std} + \lvert m_q\rvert^2)$ for mean amplitudes $m$. Sources then carry non-zero mean visibilities as well, so their total no longer generally scales as $\sqrt{N}$.
  * `min_elevation_deg` (on the `trajectory.*` component) zeroes a source while it is below the cut, so one visible for a fraction $f$ of the observation shows $\texttt{std}\sqrt{f}$ across the whole of it — and one that never rises, exactly zero.
  * The visibility kernels average the fine grid, and fringes that turn within an integration cancel there.

  Two further factors sit between it and the RFI a run realises even at zero mean, and neither is corrected for. They are properties of the model, and correcting them would make the same number mean different widths in different configurations:

  * **N satellites realise $\sqrt{N}$ times it**, for `ComplexRFIVarAnt` (and `ComplexRFIVarAntFine`). The width applies to each source and their visibilities add — in quadrature, because each source has zero mean visibility. Three satellites at `std_jy: 10` expect a total RFI near 17 Jy. `ComplexRFIConstAntFine`'s sources do *not* add in quadrature: each has a non-zero mean visibility $E[V_s] = \texttt{std}\,e^{i\phi_s}$, so they add coherently by however much the geometric phases align.
  * **`rfi_signal.ComplexRFIConstAnt` (and `ComplexRFIConstAntFine`) realises another $\sqrt{2}$.** It broadcasts one amplitude to every antenna, so its visibility is $\lvert A\rvert^2$ where `ComplexRFIVarAnt`'s is $A_p A_q^*$ with independent draws, and $E\lvert A\rvert^4 = 2(E\lvert A\rvert^2)^2$.

  Both are pinned by tests that sample each component through its own antenna structure.

  `data` measures it from the observed visibilities, the same measurement `ast_vis.GPVisAst`'s `std_jy: data` makes — the same function, in fact. Two things differ, and only one of them is a choice:

  * It is a **scalar**, since this prior normalises a single spectrum where the astronomical model carries a width per baseline.
  * **The MS's flags are kept.** The astronomical estimate excludes them because whatever a flag means, the sample is not clean sky. The reverse does not follow: a flag says *something is wrong here*, not *RFI is here*, and a dead antenna is neither RFI nor a scale to set an RFI prior from. Measuring the flagged samples is also biased high even when they are RFI, wherever the flagger thresholds on amplitude: the flagged half is then the bright half — on the shipped 8A simulation that returns 1.54x the true RFI where measuring everything returns 1.015x. Samples no gain table could calibrate *are* dropped, which is the one exclusion both priors share.

  It measures the **total** RFI and hands it to each source, so it does not correct for the $\sqrt{N}$ above: on an N-satellite run the prior is that much wider than what was measured. Deliberate — a number and a measurement that produced different priors would be worse — and stated here because it is the one place the two `std_jy: data` options differ in effect rather than only in mask.

  It also tends to sit above the RFI itself, since the sky and the noise are in the visibilities too — tends to, not always: the sky and the RFI can cancel coherently on a given sample. A good one exactly where it matters — RFI that dominates the sky dominates the measurement — and far too wide where the RFI is faint, which is the mirror of the astronomical estimate's own limitation. [#220](https://github.com/epfl-radio-astro/tabascal/issues/220) is what fixes both.

  On the shipped 8A simulation, whose three satellites give a true RFI `rms|V|` of 11.0 Jy: `data`, the default, measures 11.2 per source and the prior realises about 19. `max_vis` sets 46.4 per source, which carries the same $\sqrt{3}$ and realises about 80. Roughly **1.8x** the true RFI against **7.3x** — both figures on the same footing, which is the comparison that matters.

  `max_vis` is twice the largest visibility in the observation, and was the default until it was measured against `data`. That is a *maximum* where this key says *typical* — 46.4 Jy against a true RFI `rms|V|` of 11.0 on the shipped 8A simulation, where `data` gives 11.2. [#227](https://github.com/epfl-radio-astro/tabascal/issues/227) tracks making it a statistic this key's name describes.

* `init` / `mean`: `matched-filter` estimates the per-satellite light curves directly from the visibilities the run has already loaded, by matched-filtering them against the known satellite trajectory phase, and seeds the RFI amplitude with them. It is the same seed as `est` without the file: no imaging step, no `est` file, and no matching of light curves to satellites by name, since the estimator is handed the trajectory component's `norad_ids` and returns the curves in that order. See [Estimating the light curves from the data](#estimating-the-light-curves-from-the-data).

The remaining parameters on `rfi_signal.*`, `trajectory.*`, and `rfi_vis.*` are:

* `corr_freq_hz`, `corr_time_s`, `gammas` (on `rfi_signal.*`):

  * `corr_freq_hz`: the bandwidth, in Hz, over which the RFI signal stays correlated, setting the knee along the frequency axis. That axis is a delay, so the knee is `1 / (2 * pi * corr_freq)` seconds — the same conversion `ast_vis.GPVisAst`'s `corr_freq_hz` makes. `half_band` is **half the observed band**, which is *not* what the astronomical `corr_freq_hz: null` means: that one is no roll-off at all. The difference is which default declines to commit. Note that a flat delay spectrum is **not** a smooth signal: equal power at every delay leaves the channels uncorrelated, its normalised channel covariance being `[1, 0, 0, ...]`. So the astronomical null states no frequency structure rather than gentle structure — which costs nothing on the single-channel observations every shipped config runs, and is exactly why [`ast_vis.GPVisAst`'s `corr_freq_hz`](#astronomical-signal) tells you to set a value on a wide band. An emitter is coherent over some band by construction, so here half the observation is the least-committal guess that is still a coherence scale.
  * `corr_time_s`: the time, in seconds, over which the RFI signal stays correlated, setting the knee along the time axis. `half_duration` is half the observation. It is given as a time where the astronomical block asks for `fov_deg`, because an emitter's coherence time is a property of the emitter, while a sky source's is its fringe rate — a consequence of how far off axis it sits rather than a number to pick.
  * `gammas`: the roll-off exponent on the frequency and time axes, in that order. Defaults to `[5, 5]` on every `rfi_signal.*` component, matching `ast_vis.GPVisAst`.

* `cutoff` (on `rfi_signal.*`): the relative power below which a k-mode is dropped from the latent grid. It therefore sets the number of fitted RFI parameters, which the run prints as `(n_k_fq, n_k_tm)` beside the resolved values — and nothing about what the prior believes, since the spectrum is normalised to `std_jy` after the cut. It is relative to the largest mode on each axis, so it must be below `1` — at `1` every mode is cut and nothing is left to fit. Below 1 is necessary rather than sufficient: a value near enough to 1 to round to it in the working precision cuts everything too, which the run refuses with a message naming the cutoff rather than a shape error from inside the transform. Defaults to `1e-6` on every `rfi_signal.*` component, matching `ast_vis.GPVisAst`.

* `min_elevation_deg` (on `trajectory.*`): Elevation in degrees below which a satellite's RFI signal is held at zero, so it is only modelled while it is up. The default is `0`, which masks a satellite exactly while it is below the geometric horizon. Set it to `null` to disable masking entirely and model every satellite over the whole observation.

  The schema default is `0`, so **omitting the key means `0`, not no mask**. Running with no mask at all takes an explicit `min_elevation_deg: null`.

  While a satellite is below the horizon it contributes no signal, but an unmasked model still carries a full set of free parameters for it over those times. Those parameters have no signal of their own to constrain them, so they are free to absorb signal that belongs elsewhere — the astronomical sky, or another RFI source — to the extent that the RFI signal prior admits it and the fringe rates overlap. Masking removes the parameters rather than relying on the fit to leave them alone. This is why `0` rather than `null` is the default: a satellite below the horizon is not a modelling choice, it is simply not there. It shows in the image domain: an unmasked run can reconstruct a static feature near the horizon out of those parameters, which the mask removes.

  On the fine-grid route (`*Fine` components) the mask zeroes the signal itself. On the analytic route (`rfi_vis.AnalyticVis`) it zeroes each satellite's visibility per cell after interpolation instead: the signal is left continuous, so a visible cell next to the horizon still interpolates through its hidden neighbours, and only those neighbours' amplitudes are constrained there.

  Each satellite gets its own in-view window, evaluated on the observation time grid and expanded over each integration, so an integration is never partially masked. Setup fails if a satellite is never above the cut, since it would then be modelled nowhere. `tabascal light-curve` is the exception: it is measuring rather than fitting, so a satellite that never rose comes back as a zero curve, named in a warning, and the satellites that were up are still measured.

  Raising the cut above `0` additionally excludes the low-elevation part of each pass, where the fringe rate is lowest and the overlap with other components is therefore greatest. How far to raise it is observation-dependent and is not currently calibrated, so no value above `0` is recommended here. Note that masking is about which parameters exist, not about subtraction quality, and reduced $\chi^2$ is largely insensitive to it — judge the effect on the recovered sky model.

On the fine-grid route (`rfi_vis.RiemannVisFine` and `rfi_vis.RiemannVisVariableFine`), the RFI signal is modelled on a grid finer than the data, then averaged back down onto it. The fine grid is `n_freq * n_int_freq` by `n_time * n_int_time`, where each count is the number of fine samples per data cell on that axis. The two axes are configured differently, because only one of them can be estimated: there is no observable that fixes the frequency count, so `n_int_freq` is given directly, while the time count follows from how fast the RFI fringe winds and is therefore derived rather than written down. `time_int_factor` scales that derivation. **There is no `n_int_time` key.** With `rfi_vis.AnalyticVis` there is no fine time grid, so `time_int_factor`, `min_time_bins` and `max_time_bins` are not part of its schema.

* `n_int_freq` (on `rfi_vis.*`): This is the amount of over-sampling in the frequency domain that is used and then averaged back down to the data sampling rate. It therefore determines the number of samples per frequency channel that are used in the averaging to correctly calculate the fringe-winding loss (band-smearing). Band-smearing can be caused by both the phase variation over the channel width due to the geometric phase as well as the intrinsic signal of the RFI sources. The default is `1`, i.e. no over-sampling.
* `time_int_factor` (on `rfi_vis.RiemannVisFine`, `rfi_vis.RiemannVisVariableFine`): In the time axis the number of integration samples needed to accurately model fringe-winding loss (time-smearing) is calculated based solely on the fringe rate due to the movement of the RFI source as well as the signal to noise ratio with

$$N^T_\text{int} \geq  \pi \nu_F \Delta t \sqrt{\frac{\lvert V^\text{RFI}_\text{inst} \rvert}{6 \sigma_n}}$$

where $N^T_\text{int}$ is the number of integration samples used per time step, $\Delta t$ is the integration time for a single sample, $\nu_F$ is the fringe frequency of the source due to its movement, $\lvert V^\text{RFI}_\text{inst} \rvert$ is the instantaneous RFI visibility amplitude, and $\sigma_n$ is the visibility noise of a single data point. This parameter (`time_int_factor`) determines the factor by which to increase this oversampling.

The estimate is per baseline, since $\nu_F$ is, and `TabConfig.estimate_rfi_sampling` then reduces it to the single fine-grid count: the count is the largest per-baseline rate, rounded up to a size with enough divisors for the stride binning that groups baselines by how finely each needs to be sampled. On `rfi_vis.RiemannVisVariableFine`, `min_time_bins` (default `1`) and `max_time_bins` (default `30`) bound the number of quantile levels the grouping places, which caps the number of stride groups rather than guaranteeing that many — distinct levels can round onto the same stride. Those two keys exist only on `RiemannVisVariableFine` (`RiemannVisFine` uses uniform sampling and does not take them). With no satellites configured there is no fringe rate to estimate from at all, every baseline falls back to a single required sample, and the count comes out at `2`. So the effective count is not exactly `time_int_factor` times the formula above: the factor scales the per-baseline rates going in, and the binning decides what comes out. The value actually used is printed during setup.

* `baseline_block_size` (on `rfi_vis.RiemannVisFine`): The number of baselines `RiemannVisFine` calculates per step of its scan over the baseline axis, a whole number defaulting to `128`. The Riemann sum is formed on a `(n_bl, n_rfi, n_freq_fine, n_time_fine)` fine grid before anything is reduced, which is `n_rfi * n_int_freq * n_int_time` times the size of the visibilities it reduces to and, under reverse-mode automatic differentiation, is what the tape holds; the scan replaces `n_bl` in that shape with `baseline_block_size`, or with `n_bl` itself where that is smaller, and recomputes each block in the backward pass rather than keeping it. It is purely a memory strategy — baselines are independent, so the result does not depend on it — at the cost of recomputation and of one scan step per block. `null` is the setting for a single block over every baseline: the checkpoint stays, so the backward pass still recomputes the fine grid instead of storing it, but the grid is formed whole. That bounds the tape and not the peak, and it is the setting that trades the memory back for the scan's step overhead. Only `RiemannVisFine` with `backend: jax` reads it, so setting it under `ffi` is an error rather than a silent no-op: the FFI kernels bound the same term inside the compiled kernel, and `RiemannVisVariableFine` carries its own baseline grouping. See [RFI-visibility kernels](kernels.md#memory).
* `backend` (on `rfi_vis.RiemannVisFine`, `rfi_vis.RiemannVisVariableFine`): which implementation the `rfi_vis` component runs. `jax` is the visibility written in JAX and differentiated by it; `ffi` is the compiled op of `ri-kernels`, with its own JVP and transpose, which is faster and bounds its memory itself. `ffi` is the default for every component. See [RFI-visibility kernels](kernels.md).

The data-grid route, `trajectory.FixedOrbit` with `rfi_vis.AnalyticVis` (see [Analytic RFI visibilities](analytic_rfi_vis.md)), has its own fields directly on those two components:

* `path_order` (on `trajectory.FixedOrbit`, and on `trajectory.PhaseCalculationRFI`, which refits the delay through the orbit's nodes and must lay out as many as it does): the degree, 0 to 3, of the polynomial in time through each cell's geometric delay that `FixedOrbit` writes. The kernel keeps the delay's derivatives up to the third, so a higher degree is refused rather than dropped.
* `path_nodes` (on the same two): how many samples per cell that polynomial is fitted through, an odd number of at least `path_order + 1`, spaced symmetrically about the cell centre. `auto`, the default, is `4 * path_order + 1`, close to the least-squares fit over the whole cell.
* `stencil`, `segments`, `terms`, `cubic_terms`, `scratch_mb` (on `rfi_vis.AnalyticVis`): each a whole number. `stencil` (0 to 4) is the half-width $h$ of the signal interpolant, the polynomial through the $2h + 1$ nearest cells on each axis; `0` holds each cell's value. `segments` (1 to 1024), `terms` (1 to 32) and `cubic_terms` (0 to 8; `0` drops the cubic phase) set the expansion of the closed-form time integral: the defaults are the measured speed/accuracy trade, and `segments: 4, terms: 16` is the conservative setting. `scratch_mb` (at least 1) bounds the GPU coefficient scratch in MiB. Other keys are refused.

### RFI light curve estimates

`est` (on `rfi_signal.*`) points at a measured light curve file, used by `init: est` and `mean: est` to seed the RFI signal. It is required by either of them and refused without one, since a path nothing reads is almost always a forgotten `init: est`. This is the interchange format between tabascal and whatever measures the light curves, so it is deliberately strict.

The file is either a **`.zarr` store** (read with `xarray.open_zarr`) or a **`.npz`**, and must contain all four of

| name | shape | contents |
|---|---|---|
| `light_curves` | `(n_src, n_time, n_freq)`, **real** | apparent flux per source, in **Jy** |
| `norad_ids` | `(n_src,)` | NORAD id of each row of `light_curves` |
| `times` | `(n_time,)` | **UTC** Modified Julian Date, in **days**, strictly increasing |
| `freqs` | `(n_freq,)` | frequency in **Hz**, strictly increasing |

and should also carry

| name | shape | contents |
|---|---|---|
| `time_scale` | scalar | `"utc"` — the scale `times` is on. A store attribute in the zarr form, an array in the npz |

In the zarr form the four required names are coordinates or variables of `light_curves`, whose dimensions must be exactly `norad_ids`, `times` and `freqs` — declared in any order, since they are identified by name and transposed on read. `time_scale` is a store attribute. A minimal writer:

```python
import numpy as np, xarray as xr

xr.Dataset(
    {"light_curves": (("norad_ids", "times", "freqs"), curves)},
    coords={"norad_ids": np.array([25544, 27386]), "times": times_mjd_utc, "freqs": freqs_hz},
    attrs={"time_scale": "utc"},
).to_zarr("light_curves.zarr")
```

`time_scale` is checked, not merely recorded: a file declaring anything other than `utc` is **refused** rather than converted, since the reader cannot know what another writer meant by it and converting there would make the reader a second place the format's scale is decided. Fix the file instead — rewrite `times` as UTC MJD (`tabascal.time.to_utc_mjd`) and stamp `utc`.

A file that carries no `time_scale` is read as UTC with a warning. Light-curve files written by tabascal before the stamp existed took their `times` from the measurement set's `TIME` column *as declared*, so one written from a UTC-declared MS — the overwhelmingly common case — is already correct, while one written from a TAI- or TT-declared MS is offset by the leap seconds and is indistinguishable from a correct file. **Regenerate any estimate measured on a non-UTC MS** with `tabascal light-curve`; the rest can be left alone or re-stamped.

**Rows are matched to satellites by NORAD id, never by position**, so the order of sources in the file does not have to match the trajectory component's `norad_ids`. **Samples are interpolated onto the observation's own time and frequency grid**, so the file's sampling does not have to match the observation either.

Both are strict because their failure modes are silent. A light curve attached to the wrong satellite still has the right shape and still optimises — it just seeds the prior from another satellite. A file whose sampling is assumed rather than declared is resampled wrongly by an unknown amount. Neither surfaces as an error, only as a worse fit, so a file that cannot state which satellite and which sample times it describes is rejected rather than guessed at.

Times are absolute (MJD on a stated scale) rather than seconds from the start of a particular observation, so a light curve is interpretable on its own and can be reused across measurement sets covering the same pass. Both halves of that matter, and the stated scale is **UTC**. A Julian day number is a number until a scale says what it counts: a Measurement Set declares the scale of its `TIME` column in a `MEASINFO` record and is free to declare TAI, whose numbers name instants 37 s from the ones the same numbers name on UTC. An axis written on whatever the measuring MS happened to declare would be reusable only against another MS that happened to declare the same thing — and would be resampled by the difference without anything raising. tabascal reads the observation's own times onto UTC before sampling an estimate, and `tabascal light-curve` writes them the same way, so both ends of the format are on one scale.

`light_curves` is a **flux in Jy**, not the modelled amplitude `rfi_A`. The RFI visibility is quadratic in `rfi_A` ($V^\text{RFI}_{pq} = A_p A_q^* e^{i\Delta\phi}$), so `rfi_A` carries units of $\sqrt{\text{Jy}}$ and the estimate is seeded with $\sqrt{\lvert \text{light\_curves} \rvert}$. Supplying an amplitude where a flux is expected is squared away silently, so the value is wrong rather than the shape — give the flux the source would show in the visibilities, on the same scale as `rfi_signal.*`'s `std_jy`.

Some further details:

* `light_curves` must be **real** — the magnitude $\lvert \hat{S} \rvert$. A complex array is rejected rather than truncated: the cast to float64 would keep $\text{Re}(\hat{S})$ and drop $\text{Im}(\hat{S})$ behind nothing but a numpy warning, which on an uncalibrated column discards most of the signal without changing the shape of the result. `tabascal light-curve` writes the magnitude under this name and keeps the native complex estimate alongside it as `light_curves_complex`, which the reader ignores.
* Each satellite must appear **exactly once**. A repeated NORAD id has no single answer to which row belongs to it, and resolving that by file order is the thing id-matching exists to avoid, so it is rejected — merge the passes or drop one before using the file as an estimate.
* Labels that are not integer NORAD ids never match a satellite and are dropped, so a file may carry named sources (e.g. `Fornax A`) alongside the satellites without filtering beforehand, and those may repeat freely.
* **Samples outside the file's coverage are zero**, on either axis — the file says nothing there, which is the same "no signal known" convention the elevation mask uses. An axis of length 1 is held constant instead, since a single sample carries no gradient to interpolate along; a single-frequency light curve therefore applies across the whole band rather than being zeroed outside it.
* **The file does not have to cover every satellite in the fit.** Satellites with no light curve are initialised at zero and named in a warning, so light curves can be measured for a subset — the bright or well-characterised sources — while the rest are still modelled and fitted, just without an informative starting point. It is an error only if *no* configured satellite is found, which would otherwise silently reduce the whole estimate to zeros.
* A file written by `tabascal light-curve --fit-offset` carries the along-track offset fit beside the curves: `tau_best` `(n_src,)`, `tau_grid` `(n_tau,)`, `z2_tau` `(n_src, n_tau, n_freq)`, `z2_best`, `best_chan`, `significance`, `null_mean`, `null_std`, `detected` `(n_src,)` bool, `r_best` `(n_src, n_time, n_freq)` and `offset_threshold_sigma`. Readers of the format ignore all of them. `tau_best` is not a diagnostic, though: it is the along-track offset each curve was *extracted at*, so a run seeded from such a file has to model the same trajectory — through the epoch-shifted records of the next bullet — or it fits a light curve measured on one trajectory against a model of another. See [Fitting the along-track time offset](usage.md#fitting-the-along-track-time-offset).

### Estimating the light curves from the data

`init: matched-filter` on `rfi_signal.*` needs no file at all: it measures the light curves from the visibilities the run has already loaded. For a satellite on a known trajectory the RFI contribution to baseline $(p, q)$ is $A_p A_q^* e^{i(\phi_p - \phi_q)}$ with $\phi$ the geometric phase, so the unit-modulus template $T_{pq} = e^{i(\phi_p - \phi_q)}$ de-rotates it. The maximum-likelihood estimate of the source visibility at each channel and timestep is the inverse-variance-weighted, de-rotated baseline average

$$\hat{S}[f, t] = \frac{\sum_{pq} w_{pq} T_{pq}^{*} V_{pq}}{\sum_{pq} w_{pq}}, \qquad w_{pq} = \frac{1}{\sigma_{pq}^2},$$

with standard error $1/\sqrt{\sum w}$. The satellite's fringe adds coherently after de-rotation while the sky and the noise do not, so $\hat{S}$ isolates the satellite, and $\sqrt{\lvert \hat{S} \rvert}$ is the per-antenna amplitude the model is seeded with — the same quantity `est` reads out of a file.

The weights are the run's own noise, resolved per baseline and per channel as far as the MS resolves it (see `data.noise_jy`); the template carries no gain. Uniform weights on an array whose antennas differ in sensitivity would over-weight the loud baselines. With no usable noise anywhere the curves are still measured, but they are then both unweighted and *unscaled*: the error and the z statistic come back as NaN rather than as a floor derived from a noise nobody stated. Flagged samples and autocorrelations are excluded, a satellite is not filtered for while it is below `min_elevation_deg` (those times seed at zero, exactly as the elevation mask holds them there), and a channel and timestep where every baseline is flagged seeds at zero rather than at a measured value.

The same estimate is available as a standalone tool, `tabascal light-curve`, which writes it in the interchange format above so it can seed a later run through `est`. See [Usage](usage.md#extracting-rfi-light-curves).

The z statistic reported alongside the curves reads `Re(S_hat)` and so assumes
the column is phase calibrated. The magnitude statistic reported beside it is
robust to a phase common to every baseline, but not to an uncalibrated antenna
gain, which decorrelates the coherent sum and shrinks the estimate itself — see
[Usage](usage.md#extracting-rfi-light-curves).

Two limitations are worth knowing. The estimator assumes the satellite is exactly where its orbit record says it is: a position error scatters the per-baseline phases and costs coherence, which shows as an under-estimated flux rather than as an error. And it does not filter the astronomical signal out first, so a bright source in the field contributes to $\hat{S}$ wherever its fringe rate overlaps the satellite's.

## Satellites and trajectories

Satellite selection, orbit-record resolution policies, and elevation masking live directly on the orbit `trajectory.*` component in `model.components` (`trajectory.FixedOrbit`, `trajectory.FixedOrbitFine`, `trajectory.OrbitFine`, or `trajectory.NoDragOrbitFine`). An example is shown below.

```yaml
model:
  components:
    - trajectory.FixedOrbit:
        norad_ids: [20452, 38833, 45854]
        norad_ids_path: null
        extra_orbit_dir: null
        extra_orbit_max_age_days: null
        remote_max_age_days: 3
        cache_reuse_max_age_days: 1
        min_elevation_deg: 0
```

* `norad_ids`: List of the NORAD IDs of the satellites to include. TABASCAL requests the record whose epoch is closest to the observation from the [IAU CPS SatChecker](https://satchecker.cps.iau.org/) service (via the [satchecker-client](https://satchecker-client.readthedocs.io/) package) — its `get-nearest-omm` endpoint for observations from 2026-07-12 onwards and `get-nearest-tle` before that, falling back to the other archive if the first has nothing acceptable. Cache misses run concurrently with a bounded five-worker pool; no account or credentials are required. **Every ID listed here must resolve to an acceptable record**: otherwise preflight stops before reading the visibilities and names each failure. TABASCAL never silently drops a configured satellite from the RFI model.

  An empty list (or `null`) is rejected whenever a satellite trajectory component (`FixedOrbit`, `FixedOrbitFine`, `OrbitFine`, `NoDragOrbitFine`) is present without `norad_ids_path` (or CLI `-np`). To run an astronomical-only model with no satellites, simply omit the trajectory and RFI components from `model.components`.
* `norad_ids_path`: Optional path to a text file of NORAD IDs, one per line; blank lines and `#` comments are ignored and malformed lines are reported with their line number. When set it takes precedence over `norad_ids`, and the `-np/--norad-path` CLI flag takes precedence over both.
* `extra_orbit_dir`: Optional path to an additional directory of local orbit files, searched **per NORAD ID before** the managed cache and SatChecker. Every `*.json` file in the directory is considered; files must be pandas-oriented JSON tables carrying either `NORAD_CAT_ID`, `TLE_LINE1` and `TLE_LINE2`, or `NORAD_CAT_ID`, `EPOCH` and the seven OMM element columns. The kind is inferred, so a Space-Track `gp`/`gp_history` export drops in unconverted. For each requested satellite the valid record whose epoch is closest to the observation is chosen — by epoch distance, regardless of format — and, if it is accepted (see `extra_orbit_max_age_days`), it wins outright and no service call is made for that satellite. Files that cannot be read or lack either required column set are skipped. Records that fail validation are rejected, allowing that satellite to fall through to the managed cache and SatChecker. Legacy date-named files and the bundled Space-Track fixtures remain supported. This directory can be given at runtime with the `--extra-orbit-dir` flag. tabascal can also write one itself: `tabascal light-curve --fit-offset --write-shifted-tle DIR` saves the detected satellites' records with their epochs moved by the fitted along-track offset, so a run pointed at `DIR` models the corrected trajectory rather than the one the elements arrived with, and `tabascal search` writes the same records for every satellite it detects — see [Records with a fitted time offset](orbits.md#records-with-a-fitted-time-offset). The search also sets this key for you: the `trajectory.FixedOrbit` component snippet it emits names the directory it wrote, with `extra_orbit_max_age_days: null`. (The `ORBIT_CACHE_DIR` environment variable is a different thing: it relocates where the *managed cache* is stored, and is not an additional source of records.)
* `extra_orbit_max_age_days`: Maximum allowed absolute difference, in days, between an `extra_orbit_dir` record's epoch and the observation epoch. `null` (default) applies no age limit, preserving exact replay of a run's `results/used_orbits.json`; `0` accepts an epoch match within TLE precision. A rejected local record falls through to the managed cache and SatChecker. The age comes from the record itself — line 1 for a TLE, the `EPOCH` field for an OMM — not from the filename or modification time.
* `remote_max_age_days`: Hard ceiling, in days, on how far a SatChecker or managed-cache record may be from the observation. A TLE's epoch is re-derived locally from line 1; an OMM has no lines, so its `EPOCH` field is used after being range-checked. Every accepted remote record's source, provider, endpoint, signed offset and absolute age is logged. `null` explicitly removes the ceiling.

  This ceiling is also what makes the endpoint fallback work. Neither SatChecker endpoint reports that it has nothing near the epoch requested — `get-nearest-omm` answers a pre-2026 request with its earliest record — so an over-age response is the signal that the record belongs to the other archive, and the other endpoint is then asked.

  **The default of `3` is provisional.** It is a hard backstop against obviously unsuitable remote records — for one observation, SatChecker's per-satellite fallback silently returned records ~31 days old, worth ~9,663 km of ISS position error — and *not* a claim that a three-day-old element set gives adequate positional accuracy. The calibrated, observation-specific suitability policy that should replace it is tracked in [issue #101](https://github.com/epfl-radio-astro/tabascal/issues/101); it may end up rejecting records younger than three days for some orbits and baselines, or accepting older ones where independently justified.
* `cache_reuse_max_age_days`: Request-avoidance threshold for the per-NORAD cache (default `1`). A cached record this close to the observation avoids a request. An older cached record triggers an exact-epoch nearest lookup — including against the fallback archive, since holding a stale record is not the same as the archive having answered — but remains an offline fallback if it is within `remote_max_age_days`. A response replaces it only when strictly closer to the observation. `null` always reuses the nearest acceptable cached record. When both limits are set, this value must not exceed the hard ceiling.

### Orbit deviation

`trajectory.OrbitDeviation` fits each satellite's offset from the orbit `trajectory.FixedOrbit` propagates, on the data grid, as a Gaussian process in time per satellite on each of the radial, in-track and cross-track axes; `trajectory.PhaseCalculationRFI` then forms the phase and the delay polynomial from the moved positions. See [Analytic RFI visibilities](analytic_rfi_vis.md#orbit-deviation) for the component list. Both run in double precision only. It starts at zero offset, which is the orbit exactly. Its options:

* `std_m`: the prior standard deviation of the offset in metres, per axis in the order (radial, in-track, cross-track), or one number for all three. Default `[100, 1000, 300]`, the scale of a LEO TLE's error near its epoch, largest along the track. An offset well beyond it is barely fitted, so widen it when the records are known to be poor.
* `corr_time_s`: the time in seconds over which the offset stays correlated, per axis or one number, the knee of each axis's power spectrum. `half_duration`, the default, is half the observation.
* `gamma` (default `5`), `cutoff` (default `1e-6`) and `time_pad_factor` (default `2`): the roll-off past the knee, the relative power below which a mode is dropped, and the padding of the time axis, as for the RFI signal's prior.

### Orbit time offset

`trajectory.OrbitTimeOffset` fits each satellite's time offset along the orbit `trajectory.FixedOrbit` propagates, on the data grid; `trajectory.PhaseCalculationRFI` then forms the phase and the delay polynomial from the moved positions. It runs in double precision only, and ahead of `trajectory.OrbitDeviation` when both are used. See [Analytic RFI visibilities](analytic_rfi_vis.md#orbit-time-offset). Its options:

* `std_s`: the prior standard deviation of the offset in seconds. Default `5`.
* `rate_std_s_per_hour`: the prior standard deviation of a linear drift of the offset, in seconds per hour about the observation's middle. `null`, the default, fits a constant offset only.
* `max_offset_s`: how far past each end of the observation, in seconds, the path is tabulated. Default `60`. An offset beyond it extends the end cubic rather than following the orbit.
* `knot_spacing_s`: the spacing of the tabulated positions and velocities, in seconds. Default `10`, which interpolates a GPS orbit to ~10 µm and a LEO one to ~0.2 mm.
* `init`: `scan` (the default) starts each satellite at the minimum of the model's loss over a grid of offsets; `zero` starts at the record's own orbit.
* `scan_range_s` (default `8`), `scan_step_s` (default `0.1`) and `scan_passes` (default `2`): the half-width and step of the scanned offsets and the number of sweeps over the satellites. The range may not exceed `max_offset_s`, nor the step the range. The step should be finer than the offset that moves a satellite by a fringe across the array.

## Gains

Antenna gains are configured directly on the gain component in `model.components`. `gains.UnitaryGains` takes no options; `gains.ConstGains` defines the prior over the per-antenna gains and how they are initialised:

```yaml
model:
  components:
    - gains.ConstGains:
        init: prior
        fit: complex
        amp_mean: 1.0
        amp_std_pct: 10
        phase_mean_deg: 0.0
        phase_std_deg: 30
        ref_ant: auto
        fix_flux_scale: true
```

* `init`: How the gain parameters are initialised. `prior` (the default) starts at the prior mean; `est` starts at the measured gain in the file `est` names — see [A constant gain per antenna](#a-constant-gain-per-antenna).
* `est`: The measured gain `init: est` reads: an `.npz` or a calibration table. Required by `init: est` and refused without it.
* `amp_mean`: The centre of the prior over the gain amplitude. It must be positive and finite. `gains.ConstGains` fits the log amplitude, so it is the **median** of a lognormal — the centre in log space — and it is read only when `fix_flux_scale` is `false`. See below.
* `amp_std_pct`: The standard deviation of the prior over the gain amplitude, **as a percentage** of `amp_mean`. `amp_std_pct: 10` with `amp_mean: 1.0` is a 10 % spread. Defaults to **20**, a 20 % spread.
* `phase_mean_deg`: The mean of the prior over the gain phase, in **degrees**.
* `phase_std_deg`: The standard deviation of the prior over the gain phase, in **degrees**. Defaults to **180** — half a turn, which is effectively uniform over the circle. See below.
* `fit`, `ref_ant`, `fix_flux_scale`: Control which part of the gain is fitted and its gauge; see below.

**Absent means the default; `0` means zero.** Every optional key is defaulted when, and only when, it is absent — a written-down value is taken at its word, and `null` is an error. A zero width is an **error naming the key**, because it is a degenerate distribution rather than an absent one: it pins every gain to its mean and leaves the fit nothing to move. Negative and non-finite values are errors for the same reason.


### The default prior widths

`amp_std_pct` defaults to **20 %** and `phase_std_deg` to **180°**. Both are wide on purpose, because in these components the prior width is not only a prior. The fitted parameter is always a standard normal $z$, and the width is what carries it to the gain — directly in {class}`~tabascal.components.gains.ConstGains` ($\texttt{phase} = \texttt{mean} + \texttt{phase\_std}\cdot z$, and $|g| = e^{\texttt{amp\_std}\, z}$). A narrow prior is therefore a short lever. Under a per-coordinate optimiser the step in $z$ is set by `opt.epsilon` whatever the gradient is, so the phase moves by $\texttt{phase\_std} \cdot \texttt{epsilon}$ per iteration. At the old 1° default and the default `epsilon` of `1e-2` that is 0.01° an iteration: the whole 500-iteration budget could not cross a radian, and a run whose antennas genuinely differed by tens of degrees ended where it started, looking converged. `phase_std_deg` divides the phase on the way in as well (`ConstGains` reads a measured gain through it), so a narrow width also starts such a fit tens of $\sigma$ from the prior mean. ({class}`~tabascal.components.gains.UnitaryGains` fits no gain and accepts no options.)

**Why 180° is "effectively uniform".** The prior is Gaussian but the phase is an angle, so what the model sees is the *wrapped* normal,

$$p(\theta) = \frac{1}{2\pi}\left(1 + 2\sum_{k \ge 1} e^{-k^2\sigma^2/2}\cos k\theta\right),$$

which is uniform to within $2e^{-\sigma^2/2}$: **1.4 % at 180°**, and 5e-9 at 360°. The extra six decades of flatness buy nothing — no fit is sensitive to a 1.4 % tilt in the prior around the circle — and a full turn costs something, since the likelihood is $2\pi$-periodic in the phase and therefore periodic in $z$ with period $2\pi/\sigma$: doubling $\sigma$ halves that period and puts twice as many whole-turn copies of every optimum inside the prior's bulk. Half a turn is also the width at which $|z| \le 1$ covers the whole circle, so every phase — including one read from a calibration table — starts inside the prior rather than outside it.

**Set them explicitly when you know better.** These are the widths for an array you have no prior information about. A well-behaved instrument with a recent calibration justifies a much tighter prior, and tightening it is what makes the prior do work; leaving it at the default only says that the data should decide.

### A constant gain per antenna

{class}`~tabascal.components.gains.ConstGains` fits **one complex gain per antenna, constant over time and frequency** — the static direction-independent gain the array is known to have:

$$V^\text{OBS}_{pq} = g_p g_q^* \left( V^\text{AST}_{pq} + V^\text{RFI}_{pq} \right)$$

It adds only $2 n_\text{ant} - 2$ parameters, and unlike a *fixed* gain it is constrained by the data.

```yaml
model:
  components:
    - trajectory.FixedOrbit:
        norad_ids: [20452, 38833, 45854]
    - rfi_signal.ComplexRFIConstAnt   # not ComplexRFIVarAnt — see below
    - rfi_vis.AnalyticVis
    - ast_signal.FixedDiscreteSky:
        point_sources: /path/to/sky.osm
    - ast_vis.DiscreteSkyVis
    - gains.ConstGains:
        ref_ant: auto
        fix_flux_scale: true
```

**A gain is only identifiable against a model term it cannot deform**, which is what the component list above is for ([issue #124](https://github.com/epfl-radio-astro/tabascal/issues/124)):

* **Pair it with `rfi_signal.ComplexRFIConstAnt`** (or `ComplexRFIConstAntFine` on the fine grid). With the per-antenna RFI model `ComplexRFIVarAnt` or `ComplexRFIVarAntFine` the RFI amplitude $A_p$ is already free per antenna, so $g_p A_p (g_q A_q)^*$ is unchanged by $g_p \rightarrow c_p g_p$ together with $A_p \rightarrow A_p / c_p$: the gain is an exact flat direction of the RFI term and only the astronomical model constrains it. Setup **warns** when the two are combined rather than refusing — the pairing is a modelling rule, not a hard error — and names the flat direction.
* **The astronomical GP absorbs a gain the same way.** `ast_vis.GPVisAst` has per-baseline freedom, so a gain solved against it alone is a reparametrisation of an already-free `vis_ast`. A rigid sky — `ast_signal.FixedDiscreteSky` with `ast_vis.DiscreteSkyVis` — is what anchors the gain.

**The gauge.** The gain is purely *relative*: it carries no absolute flux scale and no absolute phase, and both are removed by construction rather than fitted.

* The overall **phase** is unobservable, so `ref_ant`'s phase is pinned to exactly 0 and the other $n_\text{ant} - 1$ phases are free.
* The overall **amplitude** is degenerate with the RFI source amplitude and the astronomical amplitude, so the log amplitudes are carried by $n_\text{ant} - 1$ parameters on an orthonormal basis of the zero-sum subspace, giving $\sum_p \log |g_p| = 0$, i.e. a geometric mean $|g|$ of exactly 1. Left free it simply drifts — in one earlier run it settled at a median $|g|$ of 0.70, with the sky model absorbing the reciprocal — which is a nuisance direction that buys nothing and slows convergence.

Both directions are removed from the **parameters**, not just from the value they map to. Writing $n_\text{ant}$ amplitude parameters and subtracting their mean would give the same gains and the same prior, but would leave the all-ones direction of that latent space invisible to every visibility: flat in the likelihood however much data there is, curved only by the prior. Such a coordinate wrecks the conditioning of the optimisation and makes a likelihood-only Fisher matrix singular, so there is no such coordinate.

The prior on $|g_p|$ is **lognormal**: `amp_std_pct` is used as the standard deviation of $\log|g|$, which agrees with a fractional spread to first order and keeps the gain positive by construction. `amp_mean` is the **median** of that prior — its centre in log space, and the value the fit starts at — rather than its arithmetic mean, which is the slightly larger $\texttt{amp\_mean} \cdot e^{\sigma^2/2}$ for $\sigma$ the log-space spread. And it is that **only when the flux scale is free**: under the zero-sum gauge the geometric mean of $|g|$ is 1 by construction and `amp_mean` merely sets the scale that `amp_std_pct`'s percentage is taken of, so a non-unit `amp_mean` with `fix_flux_scale: true` raises a warning saying so when the amplitude is fitted. A value that is not positive and finite is an error rather than a default.

* `fit`: Which part of the gain is fitted: `complex` (the default), `amplitude` or `phase`. A partial fit has $n_\text{ant} - 1$ parameters ($n_\text{ant}$ for amplitudes with the flux scale freed).

  The part left out is **held at the measured gain of `est`**, after the projection into the gauge described below. So `fit: amplitude` with `init: est, est: caltable.G` keeps the table's phases and solves for the amplitudes, and `fit: phase` the reverse. With `init: prior` (or unset) the held part is **unity** — $|g_p| = 1$, or a zero phase — whatever `amp_mean` or `phase_mean_deg` say; those set only where a *fitted* part starts. Holding a part also lifts the rules that exist only for fitting it: an amplitude-only fit has no free phase, so it accepts an array the unflagged baselines split into groups, and a phase-only fit has no free amplitude, so `fix_flux_scale: false` needs no fixed-flux sky there; it only decides whether a measured amplitude keeps its absolute scale.
* `ref_ant`: The antenna whose phase is pinned to 0. `auto` (the default) selects the first antenna with any unflagged data. An antenna every one of whose baselines is flagged everywhere is not constrained by any visibility, so it cannot be the reference the others are measured against, and naming one explicitly is an error rather than a silently unpinned fit.

  **One reference pins one connected group.** A phase is measured relative to another antenna's along a chain of baselines that carry data, so if the unflagged baselines split the array into groups that share no baseline, pinning `ref_ant` in one group leaves every other group's overall phase unconstrained. When the phase is fitted, setup computes the connected components of the unflagged baseline graph and **stops**, naming the groups, rather than fitting a model with a flat direction in it. Fit the groups separately, or flag the smaller ones out of the run. Heavy flagging is fine as long as what survives still connects the array.
* `fix_flux_scale`: Whether to keep the zero-sum log-amplitude constraint above. `true` is the default. `false` frees the overall amplitude and, when the amplitude is fitted, is accepted **only** with `ast_signal.FixedDiscreteSky` in `model.components`, since a fixed-flux sky is the one thing in the model that can set the scale; without it the run stops at validation time with the degeneracy spelled out. Nothing else changes: the phase reference is still pinned either way.

The absolute flux scale is assumed to be set by the data — e.g. by a `REAL_DATA_FLUXCAL` column, or by the fixed sky above — and if it ever needs fitting it belongs in a separate scalar component rather than in the gain.

**Initialising at a measured gain.** `init: est` on `gains.ConstGains` starts the fit at a gain measured elsewhere, read from the file `est` names — the same pair of keys `rfi_signal.*` reads its light curves with. It is a much better starting point than the prior mean:

```yaml
model:
  components:
    - gains.ConstGains:
        init: est
        est: /path/to/gains.npz     # or /path/to/caltable.B
```

* An **`.npz`** carrying the per-antenna gain under the key `gain`, shape `(n_ant,)` complex.
* A **calibration table**, read with {func}`~tabascal.ms.read_caltable` — one tabascal wrote with `tab2MS`, or one from CASA. A caltable is resolved over frequency and time and `ConstGains` is not, so it is reduced to the median $|g|$ and the mean phase direction over each antenna's valid samples, with a warning naming the largest deviation when the solutions actually do vary. Flagged solutions are dropped rather than counted as zero, and an antenna the table has no solution for at all falls back to unit gain, with a warning.

Either way the gain is **projected into the gauge** rather than taken as given: the mean log amplitude is subtracted (unless `fix_flux_scale: false`) and the phases are referenced to `ref_ant`. Projecting an already-projected gain changes nothing, so the same file can be handed back to a second run. A zero or non-finite gain is an error — the fit is in log amplitude, which such a value has no value at.

## Phase centre

Tracking always follows the phase centre's apparent place of date: annual aberration,
precession and nutation applied, paired with GAST. Every RFI trajectory component,
the RFI sampling estimate, matched-filter initialisation, `tabascal light-curve`
and `tabascal search` use this direction.

The centre is read from `FIELD::PHASE_DIR` for the field being read, in the frame
its `MEASINFO` `Ref` declares (`J2000`, `ICRS`, `B1950` or `GALACTIC`), and
converted once to ICRS. A missing `Ref` is read as J2000 with a warning. Other
frames, per-row frames (`VarRefCol`) and moving centres (`NUM_POLY > 0` or
`EPHEMERIS_ID >= 0`) are refused. In particular, `APP` is refused because a
constant apparent direction cannot be converted once to a fixed ICRS direction
without changing its tracking over the observation.
