# Trajectory Components

## Data grid - {class}`~tabascal.components.trajectory.FixedOrbit`

The fixed-orbit trajectory of {class}`~tabascal.components.trajectory.FixedOrbitFine`, written once per data cell for {class}`~tabascal.components.rfi_vis.AnalyticVis`: the phase at each channel and cell centre, and the geometric delay relative to the array mean with its first `path_order` time derivatives (`rfi_delay_poly_us`). See [Analytic RFI visibilities](../analytic_rfi_vis.md).

## Data grid - {class}`~tabascal.components.trajectory.OrbitTimeOffset`

A fitted time offset of each satellite along its own orbit, optionally drifting linearly, applied to the positions at the path-fit nodes. By default it starts from a scan of the model's loss over a grid of offsets. Like `OrbitDeviation` it leaves the phase and delay stale, so it needs `PhaseCalculationRFI` after it, and with `OrbitDeviation` it goes first. See [Orbit time offset](../analytic_rfi_vis.md#orbit-time-offset).

## Data grid - {class}`~tabascal.components.trajectory.OrbitDeviation`

A Gaussian-process offset of each satellite from `FixedOrbit`'s path in its radial, in-track and cross-track frame, applied to the positions at the path-fit nodes. It leaves the orbit's phase and delay stale, so it needs `PhaseCalculationRFI` after it. See [Orbit deviation](../analytic_rfi_vis.md#orbit-deviation).

## Data grid - {class}`~tabascal.components.trajectory.PhaseCalculationRFI`

`FixedOrbit`'s phase and delay polynomial, formed in JAX from the positions in the state, so that an offset from the orbit is differentiable through {class}`~tabascal.components.rfi_vis.AnalyticVis`. The data-grid twin of `PhaseCalculationRFIFine`.

