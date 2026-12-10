"""Test full Tabascal pipeline runs."""

import json
import logging
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from importlib.resources import files as _res_files
from pathlib import Path
from typing import Any

import pytest
import tabsim
import yaml


def _load_ci_module(path: Path):
    """Import a CI script by path; ci/ is not a package."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_rfi_simulations = _load_ci_module(Path(__file__).resolve().parents[1] / "ci" / "rfi_simulations.py")
#: The publisher's key, so the data looked up is the data it published.
compute_sha256 = _rfi_simulations.compute_sha256

#: The simulations the tests run on. Only these are downloaded, not the ReFrame
#: benchmark's, which share the HuggingFace branch and are far larger.
TEST_SIM_CONFIGS = sorted((Path(__file__).parent / "data").glob("sim_target*.yaml"))


def download_test_simulations() -> Path:
    """Download the published simulations of TEST_SIM_CONFIGS; see _copy_sim."""
    return _rfi_simulations.download_simulations(
        TEST_SIM_CONFIGS, f"tabsim_v{tabsim.__version__}"
    )


@pytest.fixture
def provide_test_data(tmp_path: Path) -> Path:
    """Pytest fixture to download test data from HuggingFace.

    Downloads RFI simulation data from the epfl-radio-astro/rfi-simulations dataset
    using a branch name based on the current tabsim version. Data is cached locally
    by HuggingFace (usually in ~/.cache/huggingface).
    If data cannot be downloaded from HuggingFace, it is generated with tabsim.

    Args:
        tmp_path: Pytest fixture providing temporary directory for test files

    Returns:
        Path to the local directory containing the downloaded test data
    """
    try:
        # Data is cached by HuggingFace, usually in ~/.cache/huggingface
        return download_test_simulations()
    except Exception as e:
        logging.warning(
            f"Download of pre-generated RFI simulation data failed for tabsim "
            f"version {tabsim.__version__}: {e}. Generating data with tabsim."
        )

        tabsim_script = Path(tabsim.__file__).parent / "scripts" / "sim_vis.py"

        for config_file in TEST_SIM_CONFIGS:
            input_hash = compute_sha256(config_file)
            logging.warning(f"Generating data for {config_file}.")

            result = subprocess.run(
                [
                    sys.executable,
                    str(tabsim_script),
                    "-c",
                    str(config_file),
                    "-sp",
                    str(tmp_path / input_hash),
                ],
                capture_output=True,
                text=True,
                cwd=tmp_path,
                check=False,
            )

            if result.returncode != 0:
                raise RuntimeError(
                    f"Data generation failed for {config_file}: {result.stderr}"
                )

        return tmp_path


def read_and_modify_yaml(
    new_data: dict[str, Any], input_path: Path, output_path: Path
) -> None:
    """Read a YAML file, update it with new data, and write to output path.

    Args:
        new_data: Dictionary of updates to merge into the YAML data
        input_path: Path to the input YAML file to read
        output_path: Path where the modified YAML will be written
    """
    # Use tabascal's loader so bare scientific-notation floats (e.g. 1e6, 209e3)
    # parse as floats rather than strings; the stock yaml.safe_load does not.
    from tabascal.config import yaml_load

    data = yaml_load(input_path)

    data.update(new_data)

    with open(output_path, "w") as f:
        yaml.dump(data, f)



@dataclass
class PipelineTestConfig:
    """Configuration for a single pipeline test case.

    Attributes:
        sim_file_name: Name of the simulation YAML configuration file
        components: List of component module specifications for the pipeline
        chi2_ref: Expected reduced chi-squared, tested with 1% relative tolerance.
            One value covers both precisions. The pre-#103 real-space model needed
            separate per-precision references because its fp32 convergence was
            architecture-dependent (ARM reached chi2 ~0.92 in ~100 iterations while
            x86 was still at ~1.13 there), which forced wide ``(lo, hi)`` bounds for
            single. The current Fourier model converges to the same point in fp32 as
            in fp64 -- measured agreement is 2.7e-5 relative, ~370x inside the 1%
            tolerance, and ARM/x86/GPU agree with each other to within 1.6e-6 in
            double and 1.3e-7 in single -- so the split bought nothing and was
            removed. All of those figures are current: every architecture was
            re-measured for the ast.gp_cov.std change.
        requires_double: True if any component only runs in double precision; the
            case is skipped under single precision (``--x64 false``).
        rfi_backend: ``rfi.backend`` of the ``rfi_vis`` component, merged into the
            template's ``rfi`` section; None leaves the component's default.
        config_overrides: Dictionary of overrides to the tabascal config file
        metrics_ref: Optional truth-based error references, keyed by quantity
            (``ast``/``rfi``/``gains``) then by metric name. Like ``chi2_ref`` these are
            precision-independent: every case measured identical values in fp32 and fp64
            to the printed precision. Available metrics are
            the RMSE family (``RMSE``, ``NRMSE(noise)``, ``NRMSE(signal)``), the
            mean-error / bias family (``|ME|``, ``NME(noise)``, ``NME(signal)``) and
            ``bias_significance`` (the bias in units of sigma). Each value follows the same
            scalar-or-``(lo, hi)`` tolerance convention as ``chi2_ref`` and is asserted at the
            opt point. Only the listed metrics are checked; omit the field (or a precision) to
            skip the assertion for that case.
    """
    sim_file_name: str
    components: list[str]
    chi2_ref: float | tuple[float, float]
    requires_double: bool = False
    rfi_backend: str | None = None
    config_overrides: dict = field(default_factory=dict)
    metrics_ref: dict[str, dict[str, float | tuple[float, float]]] = field(
        default_factory=dict
    )


def _build_pipeline_components(
    template_components: list[Any],
    target_specs: list[str],
    rfi_backend: str | None = None,
) -> list[Any]:
    """Build a compartmentalized component list for a pipeline test case.

    Preserves the parameter dictionaries from ``tests/data/tab_target.yaml``
    (NORAD IDs, RFI GP settings, integration factors, AST GP settings) while
    swapping component classes and optionally overriding ``backend`` on the
    ``rfi_vis.*`` component.
    """
    template_params: dict[str, dict[str, Any]] = {}
    for entry in template_components:
        if isinstance(entry, dict):
            ((ref, params),) = entry.items()
            module = ref.split(".")[0]
            template_params[module] = dict(params or {})

    built: list[Any] = []
    for spec in target_specs:
        module, _, cls_name = spec.partition(".")
        if module == "trajectory" and cls_name == "PhaseCalculationRFIFine":
            built.append(spec)
        elif module == "trajectory":
            built.append({spec: dict(template_params.get("trajectory", {}))})
        elif module == "rfi_signal":
            built.append({spec: dict(template_params.get("rfi_signal", {}))})
        elif module == "rfi_vis":
            params = dict(template_params.get("rfi_vis", {}))
            if cls_name == "AnalyticVis":
                params.pop("time_int_factor", None)
                params.pop("min_time_bins", None)
                params.pop("max_time_bins", None)
            if rfi_backend is not None:
                params["backend"] = rfi_backend
            built.append({spec: params} if params else spec)
        elif module == "ast_vis":
            built.append({spec: dict(template_params.get("ast_vis", {}))})
        elif module == "gains":
            built.append(spec)
        else:
            built.append(spec)
    return built


def _run_pipeline(
    provide_test_data: Path,
    tmp_path: Path,
    t_config: PipelineTestConfig,
    precision: str,
) -> tuple[int, str, str]:
    from tabascal.config import yaml_load

    data_dir = Path(__file__).parent / "data"
    config_template = data_dir / "tab_target.yaml"
    config_path = tmp_path / "tab_target.yaml"

    template = yaml_load(config_template)
    components = _build_pipeline_components(
        template["model"]["components"],
        t_config.components,
        rfi_backend=t_config.rfi_backend,
    )
    config_mod: dict = {
        "model": {"components": components, "precision": precision}
    }
    # Whole sections, not merged into the template's: read_and_modify_yaml
    # replaces top-level sections, and the reference values were measured that
    # way -- {"opt": {...}} overrides the template's opt section wholesale.
    config_mod.update(t_config.config_overrides)
    read_and_modify_yaml(config_mod, config_template, config_path)

    # A copy, not the cache: the run writes its results into the MS.
    input_src_dir = _copy_sim(provide_test_data, tmp_path / "sim", t_config.sim_file_name)

    tabascal_script = (
        Path(__file__).parent.parent / "tabascal" / "scripts" / "run_tabascal.py"
    )

    bundled_tle_dir = str(_res_files("tabascal").joinpath("data/tles"))
    # The run refuses orbit options a model with no trajectory cannot use.
    has_trajectory = any(c.startswith("trajectory.") for c in t_config.components)
    orbit_args = ["--extra-orbit-dir", bundled_tle_dir] if has_trajectory else []

    result = subprocess.run(
        [
            sys.executable,
            str(tabascal_script),
            "run",
            "-c",
            str(config_path),
            "-n",
            "pipe",
            "-od",
            str(input_src_dir),
            *orbit_args,
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    return result.returncode, result.stdout, result.stderr


def _check_value(value: float, ref: float | tuple[float, float], label: str, rel: float = 1e-2) -> None:
    """Compare a captured value against a reference.

    A scalar ``ref`` is matched with relative tolerance ``rel``; a ``(lo, hi)`` tuple is
    treated as inclusive bounds (used for single precision, whose convergence varies
    across architectures). Shared by the chi^2 and truth-metric assertions.
    """
    if isinstance(ref, tuple):
        lo, hi = ref
        assert lo <= value <= hi, f"{label} {value:.6g} not in [{lo}, {hi}]"
    else:
        assert value == pytest.approx(ref, rel=rel), f"{label} {value:.6g} != {ref} (rel={rel})"


def _assert_chi2(stdout: str, chi2_ref: float | tuple[float, float]) -> None:
    match = re.search(r"Reduced Chi\^2 @ opt params : ([\d.eE+-]+)", stdout)
    assert match, f"Could not find Reduced Chi^2 in output: {stdout}"
    _check_value(float(match.group(1)), chi2_ref, "chi2")


# Truth-metric quantity labels as printed by tabascal.tab_tools.print_truth_metrics,
# mapped to the short keys used in PipelineTestConfig.metrics_ref.
_TRUTH_QUANTITY_KEYS = {"Ast. Vis": "ast", "RFI Vis": "rfi", "Gains": "gains"}


def _parse_truth_metrics(stdout: str, point: str) -> dict[str, dict[str, float]]:
    """Capture the ``Truth metrics @ <point> params:`` block printed by a run.

    The reporter prints two rows per quantity (``RMSE`` and ``bias``), each an absolute value
    plus ``/noise`` and ``/signal`` ratios; the ``bias`` row also carries a significance in
    sigma. They are flattened to ``{quantity: {metric: value}}`` where ``quantity`` is one of
    ``ast``/``rfi``/``gains`` and ``metric`` is one of the RMSE family (``RMSE``,
    ``NRMSE(noise)``, ``NRMSE(signal)``), the mean-error/bias family (``|ME|``, ``NME(noise)``,
    ``NME(signal)``) or ``bias_significance`` (the bias in units of sigma). An absent block
    (no truth available) yields ``{}``.
    """
    lines = stdout.splitlines()
    header = f"Truth metrics @ {point} params:"
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == header)
    except StopIteration:
        return {}

    # (row keyword) -> (absolute key, /noise key, /signal key)
    row_keys = {
        "RMSE": ("RMSE", "NRMSE(noise)", "NRMSE(signal)"),
        "bias": ("|ME|", "NME(noise)", "NME(signal)"),
    }
    metrics: dict[str, dict[str, float]] = {}
    current: str | None = None
    for ln in lines[start + 1:]:
        # The quantity label only appears on its first ("RMSE") row; the "bias" row has a
        # blank label, so an empty label means "still the previous quantity".
        label, sep, rest = ln.partition("|")
        if not sep:
            break  # block ends at the first non-metric line
        lbl = label.strip()
        if lbl:
            current = _TRUTH_QUANTITY_KEYS.get(lbl)
            if current is None:
                break
        rest = rest.strip()
        row = rest.split(None, 1)[0] if rest else ""
        if row not in row_keys or current is None:
            break
        abs_k, noise_k, sig_k = row_keys[row]
        d = metrics.setdefault(current, {})
        d[abs_k] = float(re.search(r"[-\d.eE+]+", rest[len(row):]).group())
        if (m := re.search(r"/noise\s+([-\d.eE+]+)", rest)):
            d[noise_k] = float(m.group(1))
        if (m := re.search(r"/signal\s+([-\d.eE+]+)", rest)):
            d[sig_k] = float(m.group(1))
        if (m := re.search(r"\[\s*([-\d.eE+]+)\s*sigma", rest)):
            d["bias_significance"] = float(m.group(1))  # printed in units of sigma
    return metrics


def _assert_truth_metrics(
    stdout: str, point: str, metrics_ref: dict[str, dict[str, float | tuple[float, float]]]
) -> None:
    """Assert captured truth metrics against references (mirrors :func:`_assert_chi2`).

    ``metrics_ref`` is ``{quantity: {metric: scalar | (lo, hi)}}``; each value uses the
    same tolerance convention as the chi^2 reference. Only the quantities/metrics listed
    are checked, so a case can assert just the metrics it cares about.
    """
    parsed = _parse_truth_metrics(stdout, point)
    for quantity, wanted in metrics_ref.items():
        assert quantity in parsed, (
            f"No '{quantity}' truth metrics @ {point} params found in output:\n{stdout}"
        )
        for metric, ref in wanted.items():
            assert metric in parsed[quantity], (
                f"Metric '{metric}' missing for '{quantity}' @ {point} params: {parsed[quantity]}"
            )
            _check_value(parsed[quantity][metric], ref, f"{quantity} {metric}")


def test_truth_metric_capture_roundtrips_printed_output(capsys):
    """The capture parses exactly what ``print_truth_metrics`` emits.

    Round-trips the real reporter through the parser so the regex stays in sync with the
    printed format (and a future format change fails here rather than silently parsing to
    nothing). No network / sim data required.
    """
    from types import SimpleNamespace

    import jax.numpy as jnp

    from tabascal.tab_tools import print_truth_metrics

    n_bl, n_freq, n_time, n_ant = 3, 2, 4, 5
    tab_config = SimpleNamespace(
        noise=2.0,
        noise_scalar=2.0,   # the representative scalar the metrics normalise by
        flags=jnp.zeros((n_bl, n_freq, n_time), dtype=bool),
    )

    true_ast = jnp.ones((n_bl, n_freq, n_time), dtype=complex)
    truth = {
        "vis_ast": true_ast,                  # RMSE 1, signal 1
        "vis_rfi": jnp.nan * true_ast,        # unavailable -> dynamically skipped
        "gains": jnp.full((n_ant, n_freq, n_time), 2.0 + 0j),  # RMSE 2, signal 2
    }
    pred = {
        "vis_ast": jnp.zeros((1, n_bl, n_freq, n_time), dtype=complex),
        "vis_rfi": jnp.zeros((1, n_bl, n_freq, n_time), dtype=complex),
        "gains": jnp.zeros((1, n_ant, n_freq, n_time), dtype=complex),
    }

    print_truth_metrics(pred, truth, tab_config, "opt")
    stdout = capsys.readouterr().out

    parsed = _parse_truth_metrics(stdout, "opt")
    assert set(parsed) == {"ast", "gains"}  # rfi truth is NaN -> not printed/captured
    # ast: pred 0 vs true 1 -> RMSE 1, |ME| 1 (constant error -> coherent), signal 1, noise 2.
    # A constant residual is fully coherent: N_eff = 1, so sigma = |ME| * sqrt(2) / RMSE ~ 1.4.
    assert parsed["ast"]["RMSE"] == pytest.approx(1.0)
    assert parsed["ast"]["NRMSE(noise)"] == pytest.approx(0.5)   # noise = 2
    assert parsed["ast"]["NRMSE(signal)"] == pytest.approx(1.0)
    assert parsed["ast"]["|ME|"] == pytest.approx(1.0)
    assert parsed["ast"]["NME(noise)"] == pytest.approx(0.5)
    assert parsed["ast"]["NME(signal)"] == pytest.approx(1.0)
    assert parsed["ast"]["bias_significance"] == pytest.approx(1.4)   # printed to 1 dp
    assert parsed["gains"]["RMSE"] == pytest.approx(2.0)
    assert parsed["gains"]["|ME|"] == pytest.approx(2.0)
    assert parsed["gains"]["bias_significance"] == pytest.approx(1.4)
    assert "NRMSE(noise)" not in parsed["gains"]  # noise-norm not printed for gains
    assert "NME(noise)" not in parsed["gains"]

    # Assertion helper: scalar (rel tol) and (lo, hi) bounds, plus the failure paths.
    _assert_truth_metrics(stdout, "opt", {"ast": {"RMSE": 1.0, "NRMSE(noise)": (0.4, 0.6)}})
    with pytest.raises(AssertionError):
        _assert_truth_metrics(stdout, "opt", {"ast": {"RMSE": 2.0}})
    with pytest.raises(AssertionError, match="No 'rfi'"):
        _assert_truth_metrics(stdout, "opt", {"rfi": {"RMSE": 1.0}})

# ---------------------------------------------------------------------------
# Trajectory components — downstream fixed to RiemannVisFine + UnitaryGains
# ---------------------------------------------------------------------------

trajectory_configs = [
    # FixedOrbitFine without PhaseCalculationRFIFine covered by RiemannVisFine
    pytest.param(
        PipelineTestConfig(
            "sim_target_8A.yaml",
            [
                "trajectory.FixedOrbitFine",
                "trajectory.PhaseCalculationRFIFine",
                "rfi_signal.ComplexRFIVarAntFine",
                "rfi_vis.RiemannVisFine",
                "ast_vis.GPVisAst",
                "gains.UnitaryGains",
            ],
            # requires_double (phase trajectory needs fp64), so this runs in fp64 only.
            # Measured opt-point values, double precision (gains identity -> RMSE 0):
            #   arch | chi2               | ast NRMSE(noise) ast sig | rfi NRMSE(noise) rfi sig
            #   ARM  | 0.8587300969558382 |     0.1795       2.0      |     0.4402       1.0
            #   x86  | 0.8587299324599438 |     0.1795       2.0      |     0.4402       1.0
            # Re-recorded for tabsim 0.1.0 (#253). Its simulations differ from 0.0.13's
            # in the phase-centre convention, the thermal-noise scale and the random
            # sky, so every reference moved. ARM = Apple-silicon CPU, x86 = x86_64 CPU;
            # GPU rows were not re-measured. Each machine simulates the data itself, and
            # the two simulations differ in the last bits of the RFI and geometry, so
            # double agrees across them to ~2e-7 rather than ~1e-8; the asserted value
            # is the x86 one, the architecture CI simulates on. The coherent ast bias
            # rose to 2.0 sigma (2.7 on the MEO cases) against ~1.2 on the 0.0.13 sky,
            # so its bound is 3.5 here; #280 investigates the extra bias.
            chi2_ref=0.8587299324599438,
            requires_double=True,
            metrics_ref={
                "ast": {"NRMSE(noise)": (0.165, 0.192), "bias_significance": (0.0, 3.5)},
                "rfi": {"NRMSE(noise)": (0.40, 0.46), "bias_significance": (0.0, 2.0)},
                "gains": {"RMSE": (0.0, 1e-6)},
            },
        ),
        id="FixedOrbitFine+PhaseCalculationRFIFine",
    ),
    pytest.param(
        PipelineTestConfig(
            "sim_target_8A.yaml",
            [
                "trajectory.NoDragOrbitFine",
                "trajectory.PhaseCalculationRFIFine",
                "rfi_signal.ComplexRFIVarAntFine",
                "rfi_vis.RiemannVisFine",
                "ast_vis.GPVisAst",
                "gains.UnitaryGains",
            ],
            # requires_double, so this runs in fp64 only. max_iter 300 at epsilon 3e-2 with b2 0.99:
            # these MEO cases start far from the optimum (chi2 ~ 474) and are not converged at the
            # standard 100 iterations.
            # Measured opt-point values, double precision (gains identity -> RMSE 0):
            #   chi2 0.8468276563658013 | ast NRMSE(noise) 0.2424, sig 3.3 | rfi NRMSE(noise) 0.5341, sig 0.8
            chi2_ref=0.8468276563658013,
            requires_double=True,
            config_overrides={
                "opt": {"epsilon": 3e-2, "max_iter": 300, "optimizer": {"b2": 0.99}}
            },
            metrics_ref={
                "ast": {"NRMSE(noise)": (0.225, 0.260), "bias_significance": (0.0, 4.0)},
                "rfi": {"NRMSE(noise)": (0.50, 0.57), "bias_significance": (0.0, 2.0)},
                "gains": {"RMSE": (0.0, 1e-6)},
            },
        ),
        id="NoDragOrbitFine+PhaseCalculationRFIFine",
    ),
    pytest.param(
        PipelineTestConfig(
            "sim_target_8A.yaml",
            [
                "trajectory.OrbitFine",
                "trajectory.PhaseCalculationRFIFine",
                "rfi_signal.ComplexRFIVarAntFine",
                "rfi_vis.RiemannVisFine",
                "ast_vis.GPVisAst",
                "gains.UnitaryGains",
            ],
            # requires_double, so this runs in fp64 only. max_iter 300 at epsilon 3e-2 with b2 0.99:
            # these MEO cases start far from the optimum (chi2 ~ 474) and are not converged at the
            # standard 100 iterations.
            # Measured opt-point values, double precision (gains identity -> RMSE 0; matches
            # NoDragOrbitFine -- same orbit to fp precision):
            #   chi2 0.8467945759912512 | ast NRMSE(noise) 0.2424, sig 3.3 | rfi NRMSE(noise) 0.5341, sig 0.8
            chi2_ref=0.8467945759912512,
            requires_double=True,
            config_overrides={
                "opt": {"epsilon": 3e-2, "max_iter": 300, "optimizer": {"b2": 0.99}}
            },
            metrics_ref={
                "ast": {"NRMSE(noise)": (0.225, 0.260), "bias_significance": (0.0, 4.0)},
                "rfi": {"NRMSE(noise)": (0.50, 0.57), "bias_significance": (0.0, 2.0)},
                "gains": {"RMSE": (0.0, 1e-6)},
            },
        ),
        id="OrbitFine+PhaseCalculationRFIFine",
    ),
]


# ---------------------------------------------------------------------------
# RFI signal components — upstream fixed to FixedOrbitFine
# ---------------------------------------------------------------------------

rfi_signal_configs = []


# ---------------------------------------------------------------------------
# RFI visibility components — upstream fixed to FixedOrbitFine
# ---------------------------------------------------------------------------

rfi_vis_configs = [
    pytest.param(
        PipelineTestConfig(
            "sim_target_8A.yaml",
            [
                "trajectory.FixedOrbitFine",
                "rfi_signal.ComplexRFIVarAntFine",
                "rfi_vis.RiemannVisFine",
                "ast_vis.GPVisAst",
                "gains.UnitaryGains",
            ],
            rfi_backend="jax",
            # Re-recorded for tabsim 0.1.0; see the FixedOrbitFine case.
            chi2_ref=0.8587299268068921,
            # Truth-based metrics at the opt point. ast/rfi assert NRMSE(noise) -- the residual
            # against the thermal-noise floor, the science-meaningful yardstick (< 1 means
            # sub-noise) and the most architecture-stable normalisation -- plus
            # bias_significance, the coherent mean error in units of sigma (correlation-deflated
            # by N_eff; see print_truth_metrics). The significance bound is a "no significant
            # coherent bias" guard, not a tight value: the bias is ~2 sigma here (N_eff ~ 50),
            # so the upper bound of 3.5 only trips on gross RFI->ast leakage.
            #
            # Measured opt-point values (UnitaryGains -> identity gains, so gains RMSE ~0).
            #   precision/arch | ast NRMSE(noise)  ast sig | rfi NRMSE(noise)  rfi sig | chi2
            #   double  ARM    |      0.1795        2.0     |      0.4402       1.0     | 0.8587300953
            #   double  x86    |      0.1795        2.0     |      0.4402       1.0     | 0.8587299268
            #   single  ARM    |      0.1795        2.0     |      0.4402       1.0     | 0.8587293625
            #   single  x86    |      0.1795        2.0     |      0.4402       1.0     | 0.8587294817
            # fp32 and fp64 agree to ~1e-6 on chi2 and to the printed precision on the
            # metrics, so a single set of references covers both and there is no
            # per-precision split; that is what makes one scalar at 1% tolerance safe for
            # both.
            metrics_ref={
                "ast": {"NRMSE(noise)": (0.165, 0.192), "bias_significance": (0.0, 3.5)},
                "rfi": {"NRMSE(noise)": (0.40, 0.46), "bias_significance": (0.0, 2.0)},
                "gains": {"RMSE": (0.0, 1e-6)},
            },
        ),
        id="RiemannVisFine-jax",
    ),
    pytest.param(
        PipelineTestConfig(
            "sim_target_8A.yaml",
            [
                "trajectory.FixedOrbitFine",
                "rfi_signal.ComplexRFIVarAntFine",
                "rfi_vis.RiemannVisFine",
                "ast_vis.GPVisAst",
                "gains.UnitaryGains",
            ],
            # The default rfi.backend, ffi. Only chi2 is asserted -- the FFI kernel is the
            # unit under test; truth metrics match the jax-backend case above. Measured opt-point
            # values (gains identity -> RMSE 0):
            #   precision/arch | chi2         | ast NRMSE(noise) ast sig | rfi NRMSE(noise) rfi sig
            #   double  ARM    | 0.8587300953 |     0.1795       2.0      |     0.4402       1.0
            #   double  x86    | 0.8587299268 |     0.1795       2.0      |     0.4402       1.0
            #   single  ARM    | 0.8587294817 |     0.1795       2.0      |     0.4402       1.0
            #   single  x86    | 0.8587294221 |     0.1795       2.0      |     0.4402       1.0
            # Re-recorded for tabsim 0.1.0; see the FixedOrbitFine case.
            chi2_ref=0.858729926806892,
        ),
        id="RiemannVisFine",
    ),
    pytest.param(
        PipelineTestConfig(
            "sim_target_8A.yaml",
            [
                "trajectory.FixedOrbit",
                "rfi_signal.ComplexRFIVarAnt",
                "rfi_vis.AnalyticVis",
                "ast_vis.GPVisAst",
                "gains.UnitaryGains",
            ],
            # The data-grid route: the RiemannVisFine model with the signal and
            # phase on the data grid and each cell integrated in closed form.
            #   precision/arch | chi2         | ast NRMSE(noise) ast sig | rfi NRMSE(noise) rfi sig
            #   double  ARM    | 0.8563553781 |     0.1824       1.9      |     0.4473       1.1
            #   double  x86    | 0.8563552057 |     0.1824       1.9      |     0.4473       1.1
            #   single  ARM    | 0.8563553691 |     0.1824       1.9      |     0.4473       1.1
            #   single  x86    | 0.8563553095 |     0.1824       1.9      |     0.4473       1.1
            # Re-recorded for tabsim 0.1.0; see the FixedOrbitFine case.
            chi2_ref=0.8563552057067791,
            metrics_ref={
                "ast": {"NRMSE(noise)": (0.165, 0.192), "bias_significance": (0.0, 2.0)},
                "rfi": {"NRMSE(noise)": (0.40, 0.46), "bias_significance": (0.0, 2.0)},
                "gains": {"RMSE": (0.0, 1e-6)},
            },
        ),
        id="AnalyticVis",
    ),
]


# ---------------------------------------------------------------------------
# Astronomical sky signal components — upstream fixed to FixedOrbitFine
# ---------------------------------------------------------------------------

ast_signal_configs = []

# ---------------------------------------------------------------------------
# Astronomical visibility components — upstream fixed to FixedOrbitFine
# ---------------------------------------------------------------------------

ast_vis_configs = [
    pytest.param(
        PipelineTestConfig(
            "sim_target_8A.yaml",
            ["ast_vis.GPVisAst"],
            # A model with no RFI and no gains component, fitted to AST_DATA: the
            # simulation's sky and noise alone, which is what such a model
            # describes. The gains reference holds the model to unit gains.
            #   precision/arch | chi2
            #   double  ARM    | 0.9767240597
            #   single  ARM    | 0.9767242670
            chi2_ref=0.976724059707919,
            config_overrides={"data": {"data_col": "AST_DATA", "noise_jy": None}},
            metrics_ref={
                "ast": {"NRMSE(noise)": (0.14, 0.165), "bias_significance": (0.0, 3.5)},
                "gains": {"RMSE": (0.0, 1e-6)},
            },
        ),
        id="GPVisAst-alone",
    ),
]


# ---------------------------------------------------------------------------
# Gains components — upstream fixed to FixedOrbitFine
# ---------------------------------------------------------------------------

# UnitaryGains is exercised by every case above -- it is the gains component they
# all use, and each of them asserts the recovered gains against the truth. The one
# case that lived here fitted the Gaussian process gain removed in #129, and its
# references went with it; ConstGains is covered by its own tests, up to an
# end-to-end MAP fit against a known gain.
gains_configs = []


# ---------------------------------------------------------------------------
# All pipeline tests — single parametrized function
# ---------------------------------------------------------------------------

all_configs = trajectory_configs + rfi_signal_configs + rfi_vis_configs + ast_signal_configs + ast_vis_configs + gains_configs


def _report_measured(case_id: str, precision: str, stdout: str) -> None:
    """Print the measured chi^2 and opt-point truth metrics for one case.

    Used by ``--record-refs`` to re-record the references after an intentional
    model change. Prints in the shape the config literals use, so the values can
    be read straight across. See ``docs/pipeline_tests.md``.
    """
    chi2 = re.search(r"Reduced Chi\^2 @ opt params : ([\d.eE+-]+)", stdout)
    chi2_val = chi2.group(1) if chi2 else "NOT FOUND"
    metrics = _parse_truth_metrics(stdout, "opt")

    print(f"\n--- measured: {case_id} [{precision}] ---")
    print(f"    chi2_ref={chi2_val},")
    for quantity in ("ast", "rfi", "gains"):
        if quantity in metrics:
            got = metrics[quantity]
            shown = {
                k: got[k]
                for k in sorted(got)
                if k in ("RMSE", "NRMSE(noise)", "NRMSE(signal)", "bias_significance")
            }
            print(f"    {quantity}: {shown}")


@pytest.mark.parametrize("t_config", all_configs)
def test_pipeline(
    request: pytest.FixtureRequest,
    provide_test_data: Path,
    tmp_path: Path,
    t_config: PipelineTestConfig,
    precision: str,
) -> None:
    """Test the complete Tabascal pipeline execution.

    This test verifies that the full Tabascal pipeline runs successfully and produces
    expected results. It:
    1. Downloads test simulation data from HuggingFace
    2. Configures the pipeline with specific component modules at the session
       precision (driven by the ``--x64`` flag)
    3. Executes the run_tabascal.py script
    4. Validates that the output Reduced Chi^2 value matches the expected result
       for that precision

    Args:
        request: Pytest request, used to read the --record-refs flag
        provide_test_data: Fixture providing path to downloaded test data
        tmp_path: Pytest fixture providing temporary directory for test files
        t_config: Tabascal pipeline test config
        precision: Session precision ("double"/"single") from the --x64 flag
    """
    if t_config.requires_double and precision != "double":
        pytest.skip(
            "uses a component that requires double precision; not run under --x64 false"
        )

    returncode, stdout, stderr = _run_pipeline(provide_test_data, tmp_path, t_config, precision)
    assert returncode == 0, f"Tabascal failed: {stderr}"

    if request.config.getoption("--record-refs"):
        _report_measured(request.node.callspec.id, precision, stdout)
        return

    _assert_chi2(stdout, t_config.chi2_ref)

    if t_config.metrics_ref:
        _assert_truth_metrics(stdout, "opt", t_config.metrics_ref)


# ---------------------------------------------------------------------------
# Where a run writes its log
# ---------------------------------------------------------------------------


def _copy_sim(
    provide_test_data: Path, work_dir: Path, sim_file_name: str = "sim_target_8A.yaml"
) -> Path:
    """Copy a sim into ``work_dir`` and return the copy.

    The copy keeps the sim directory basename (the zarr/MS paths inside the run are
    derived from it) and keeps the run's outputs -- plots, logs, results -- out of
    the shared HuggingFace cache, so a test can assert on what its own run wrote.
    Files are copied without their mode bits: huggingface_hub stores cache blobs
    read-only, and a copy that kept 0444 is an MS casacore cannot open to write.
    """
    import shutil

    work_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(__file__).parent / "data"
    input_hash = compute_sha256(data_dir / sim_file_name)
    input_dir = Path(provide_test_data) / input_hash
    src = next((d for d in input_dir.glob("pnt_src*") if d.is_dir()), None)
    assert src, f"No pnt_src* directory found in {input_dir}"
    out_dir = work_dir / src.name
    shutil.copytree(src, out_dir, copy_function=shutil.copyfile)
    return out_dir


def test_pipeline_writes_into_its_own_run_directory(
    provide_test_data: Path, tmp_path: Path, precision: str
) -> None:
    """A run writes only into the directory it created, and tab2MS reads it back.

    One iteration: what is under test is where the run writes, not what it fits.
    """
    out_dir = _copy_sim(provide_test_data, tmp_path)

    data_dir = Path(__file__).parent / "data"
    config_path = tmp_path / "tab_target.yaml"
    from tabascal.config import yaml_load

    template = yaml_load(data_dir / "tab_target.yaml")
    read_and_modify_yaml(
        {
            "model": {
                "components": template["model"]["components"],
                "precision": precision,
            },
            "opt": {"epsilon": 1e-3, "max_iter": 1},
            "plots": {"losses": True},
        },
        data_dir / "tab_target.yaml",
        config_path,
    )

    script = Path(__file__).parent.parent / "tabascal" / "scripts" / "run_tabascal.py"
    result = subprocess.run(
        [
            sys.executable, str(script), "run",
            "-c", str(config_path),
            "-n", "runA",
            "-od", str(out_dir),
            "--extra-orbit-dir", str(_res_files("tabascal").joinpath("data/tles")),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 0, f"Tabascal failed: {result.stderr}"

    (run_dir,) = (out_dir / "runs").glob("runA_*")
    assert (out_dir / "runs" / "latest").resolve() == run_dir.resolve()
    assert "Start Time :" in (run_dir / "log.txt").read_text()
    assert json.loads((run_dir / "run.json").read_text())["status"] == "finished"
    assert (run_dir / "results" / "map_pred.zarr").is_dir()
    assert (run_dir / "results" / "trace.npz").is_file()
    assert (run_dir / "plots" / "runA_opt_loss.pdf").is_file()
    assert not list(tmp_path.glob("log*")), "the working directory was written to"

    # The run already wrote the MS; exporting again must not see it as changed.
    export = Path(__file__).parent.parent / "tabascal" / "scripts" / "results_to_MS.py"
    result = subprocess.run(
        [sys.executable, str(export), str(out_dir / "runs" / "latest")],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 0, f"tab2MS failed: {result.stderr}"
    assert "is not what the run read" not in result.stderr


# ---------------------------------------------------------------------------
# RFI-axis device sharding (multi-GPU / multi-process)
# ---------------------------------------------------------------------------
#
# tabascal shards the MAP solve over the RFI-source axis whenever more than one
# device is visible (see tabascal/distributed.py). These tests fake extra devices
# on CPU (XLA_FLAGS) / spawn two coordinated processes (jax.distributed) and
# require the sharded solve to reproduce the single-device solve. The test sim has
# 3 satellites, so a 2-device mesh also exercises the dark-dummy padding (3 -> 4).

def _sharded_components(rfi_vis: str) -> list[str]:
    return [
        "trajectory.FixedOrbitFine",
        "trajectory.PhaseCalculationRFIFine",
        "rfi_signal.ComplexRFIVarAntFine",
        f"rfi_vis.{rfi_vis}",
        "ast_vis.GPVisAst",
        "gains.UnitaryGains",
    ]


# Same case as FixedOrbitFine+PhaseCalculationRFIFine above (double precision), so it shares that
# case's re-recorded reference and has to move with it -- the 1% tolerance is wide enough to
# hide a missed update here, so it is worth checking the two match when either changes.
# Verified on ARM CPU, x86 CPU and an NVIDIA GPU (the sharded child is pinned to CPU by
# this test either way; the reference run uses whatever is there).
_SHARDED_CHI2_REF = 0.8587299324599438


def _prepare_sharded_run(
    provide_test_data: Path,
    work_dir: Path,
    save_rfi_per_sat: bool = False,
    rfi_backend: str | None = None,
) -> tuple[list[str], Path]:
    """Copy the 8A/3-satellite sim into ``work_dir`` and build the run command."""
    from tabascal.config import yaml_load

    out_dir = _copy_sim(provide_test_data, work_dir)
    data_dir = Path(__file__).parent / "data"

    config_path = work_dir / "tab_target.yaml"
    template = yaml_load(data_dir / "tab_target.yaml")
    components = _build_pipeline_components(
        template["model"]["components"],
        _sharded_components("RiemannVisFine"),
        rfi_backend=rfi_backend,
    )
    updates: dict = {
        "model": {"components": components, "precision": "double"}
    }

    if save_rfi_per_sat:

        # The whole section, not just the new key: read_and_modify_yaml replaces
        # a top-level section rather than merging into it, and dropping
        # data_col/noise here would change what the run reads.
        data = dict(template.get("data", {}))
        data["save_rfi_per_sat"] = True
        updates["data"] = data

    read_and_modify_yaml(updates, data_dir / "tab_target.yaml", config_path)

    script = Path(__file__).parent.parent / "tabascal" / "scripts" / "run_tabascal.py"
    tle_dir = str(_res_files("tabascal").joinpath("data/tles"))
    cmd = [
        sys.executable, str(script), "run",
        "-c", str(config_path),
        "-n", "pipe",
        "-od", str(out_dir),
        "--extra-orbit-dir", tle_dir,
        "-nl",
    ]
    return cmd, out_dir


def _extract_chi2(stdout: str, point: str) -> float:
    match = re.search(rf"Reduced Chi\^2 @ {point} params : ([\d.eE+-]+)", stdout)
    assert match, f"Could not find 'Reduced Chi^2 @ {point}' in output:\n{stdout}"
    return float(match.group(1))


def _cpu_env(n_devices: int) -> dict:
    """Environment pinning a child run to exactly ``n_devices`` CPU devices.

    Pinning to CPU is only half of it: a stale ``CUDA_VISIBLE_DEVICES`` in the
    parent environment would still be inherited by the child, which would then
    shard itself over whatever accelerators it found.
    """

    import os

    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = (
        env.get("XLA_FLAGS", "")
        + f" --xla_force_host_platform_device_count={n_devices}"
    ).strip()
    env.pop("CUDA_VISIBLE_DEVICES", None)

    return env


@pytest.mark.parametrize(
    "rfi_backend",
    [
        # The jax backend runs entirely through GSPMD+shard_map on pure JAX ops;
        # the ffi backend additionally exercises the custom C kernel inside
        # shard_map (the reason for check_vma=False in psum_over_rfi).
        "jax",
        "ffi",
    ],
)
def test_pipeline_sharded_equivalence(
    provide_test_data: Path, tmp_path: Path, precision: str, rfi_backend: str
) -> None:
    """Sharded run (2 fake CPU devices, padding 3 sats -> 4) == single-device run.

    Exact in double precision up to summation reduction order, hence the requires-
    double skip and the tight (but not bitwise) tolerance on the optimized chi^2.

    Both legs are pinned to CPU, and the device count of each is set explicitly, so
    the comparison does not depend on what hardware the test happens to run on. That
    matters in both directions: without pinning, the reference leg picks up every
    visible accelerator and shards itself (breaking the "single device" assertions on
    a multi-GPU node), and on a single-GPU machine it runs on the GPU while the
    sharded leg runs on the CPU -- an accelerator-vs-CPU comparison that misses the
    1e-8 init tolerance by ~1e-8 purely through differing float reduction order. The
    property under test is that sharding does not change the answer, which is a
    property of the sharding logic rather than of any device; single-device
    accelerator execution is covered by ``test_pipeline`` above.
    """
    if precision != "double":
        pytest.skip("equivalence is asserted exactly; components require double")

    ref_cmd, _ = _prepare_sharded_run(
        provide_test_data, tmp_path / "ref", rfi_backend=rfi_backend
    )
    ref = subprocess.run(
        ref_cmd, capture_output=True, text=True, cwd=tmp_path / "ref", env=_cpu_env(1)
    )
    assert ref.returncode == 0, f"single-device run failed: {ref.stderr}"

    shard_cmd, _ = _prepare_sharded_run(
        provide_test_data, tmp_path / "shard", rfi_backend=rfi_backend
    )
    shard = subprocess.run(
        shard_cmd, capture_output=True, text=True, cwd=tmp_path / "shard", env=_cpu_env(2)
    )
    assert shard.returncode == 0, f"sharded run failed: {shard.stderr}"

    assert "Padded 3 RFI sources to 4" in shard.stdout
    assert "Sharding RFI sources over 2 devices:" in shard.stdout
    assert "Sharding" not in ref.stdout
    assert "Running on single device:" in ref.stdout

    assert _extract_chi2(shard.stdout, "opt") == pytest.approx(
        _extract_chi2(ref.stdout, "opt"), rel=1e-6
    )
    assert _extract_chi2(shard.stdout, "init") == pytest.approx(
        _extract_chi2(ref.stdout, "init"), rel=1e-8
    )
    _assert_chi2(shard.stdout, _SHARDED_CHI2_REF)


def _assert_per_sat_results(out_dir: Path) -> None:
    """What a ``save_rfi_per_sat`` run must have left in its results zarr.

    Written once, holding only the *real* satellites -- the sharded runs pad 3
    sources to 4 for the mesh, and the dummy names no satellite -- and still
    summing back to the ``rfi_vis`` it decomposes.
    """

    import numpy as np
    import xarray as xr

    with xr.open_zarr(str(out_dir / "runs" / "latest" / "results" / "map_pred.zarr")) as xds:
        assert xds.rfi_vis_src.dims == ("sample", "src", "bl", "freq", "time")
        assert xds.sizes["src"] == 3
        assert len({int(nid) for nid in xds.norad_id.values}) == 3

        sources = xds.rfi_vis_src.values
        total = xds.rfi_vis.values

    # The per-device partial sums the psum adds up have to cover every satellite.
    # The 64 ulps are a measured regime and not a bound: splitting the op's one
    # reduction over (source, integration sample) is re-association, and what it
    # costs is set by the fine-grid terms rather than by the coarse magnitudes
    # this is referenced to -- which can differ by everything under fine-grid
    # cancellation (tests/test_rfi_per_sat.py::TestFineGridCancellation). On a
    # fitted grid it is 1-2 ulps, and this is still twelve orders of magnitude
    # below a missing satellite, which is what the assertion is here to catch.
    scale = np.abs(sources).sum(axis=1).max(axis=0)

    assert np.all(np.abs(sources.sum(axis=1) - total) <= 64 * np.spacing(scale))


def test_pipeline_sharded_per_sat(
    provide_test_data: Path, tmp_path: Path, precision: str
) -> None:
    """``data.save_rfi_per_sat`` on a 2-device mesh, in one process.

    The RFI axis really is split here, so the per-satellite evaluation goes
    through ``psum_over_rfi``'s ``shard_map`` and its source mask has to be a
    global array on that mesh rather than a process-local one -- everything the
    decomposition does differently under sharding, short of a second process,
    which ``test_pipeline_multiprocess_per_sat`` covers. The 3 satellites are
    padded to 4 for the mesh, so the padded dummy has to stay out of the zarr.
    """
    if precision != "double":
        pytest.skip("uses components that require double precision")

    cmd, out_dir = _prepare_sharded_run(
        provide_test_data, tmp_path, save_rfi_per_sat=True
    )
    run = subprocess.run(
        cmd, capture_output=True, text=True, cwd=tmp_path, env=_cpu_env(2)
    )

    assert run.returncode == 0, f"sharded run failed: {run.stderr}"
    assert "Padded 3 RFI sources to 4" in run.stdout
    assert "Sharding RFI sources over 2 devices:" in run.stdout

    _assert_per_sat_results(out_dir)


#: Wall-clock limit for both ranks of a two-process run together. A run takes
#: under ten seconds; the margin is for slow or loaded machines.
_TWO_PROCESS_TIMEOUT_S = 120


def _run_two_processes(cmd: list[str], work_dir: Path) -> list[tuple[str, str]]:
    """Run ``cmd`` as two coordinated jax.distributed ranks; return their output.

    One CPU device per process (no ``--xla_force_host_platform_device_count``):
    the two must contribute one device each to a 2-device global mesh. Asserts
    both exited cleanly, so a caller can go straight to what the run produced.
    """

    import os
    import socket

    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]

    # Drop any launcher variables we inherited: ``init_distributed`` consults SLURM /
    # OpenMPI / PMI before the torchrun-style ``WORLD_SIZE``/``RANK`` pair, so running
    # this test inside an allocation (SLURM_NTASKS=1, SLURM_PROCID=0) would shadow the
    # coordinates set below -- the two children would then each no-op past
    # ``jax.distributed.initialize`` and run as independent single-process jobs.
    base_env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(("SLURM_", "OMPI_", "PMI_"))
    }
    base_env.update({
        "MASTER_ADDR": "localhost",
        "MASTER_PORT": str(port),
        "WORLD_SIZE": "2",
        "JAX_PLATFORMS": "cpu",
    })

    # Output goes to files, not pipes: waiting on one rank while the other's pipe
    # goes unread would let that rank block on a full pipe, stalling both in the
    # next collective -- indistinguishable from a real hang. Files also survive
    # the kill below, so a timed-out run still shows how far each rank got.
    log_paths = [
        (work_dir / f"rank{rank}.stdout", work_dir / f"rank{rank}.stderr")
        for rank in (0, 1)
    ]
    procs = []
    try:
        for rank, (out_path, err_path) in enumerate(log_paths):
            with open(out_path, "w") as out_f, open(err_path, "w") as err_f:
                procs.append(
                    subprocess.Popen(
                        cmd,
                        env={**base_env, "RANK": str(rank)},
                        stdout=out_f,
                        stderr=err_f,
                        text=True,
                        cwd=work_dir,
                    )
                )

        deadline = time.monotonic() + _TWO_PROCESS_TIMEOUT_S
        try:
            for p in procs:
                p.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
        else:
            timed_out = False
    finally:
        # Never leave ranks behind: one stuck in a collective waits forever and
        # would outlive the test session.
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()

    outs = [(out_path.read_text(), err_path.read_text()) for out_path, err_path in log_paths]

    if timed_out:
        report = "\n".join(
            f"--- rank {rank} stdout (tail):\n{out[-2000:]}\n"
            f"--- rank {rank} stderr (tail):\n{err[-2000:]}"
            for rank, (out, err) in enumerate(outs)
        )
        pytest.fail(
            f"the two ranks did not finish within {_TWO_PROCESS_TIMEOUT_S}s (a run "
            "normally takes seconds) and were killed. Most likely the ranks never "
            "connected to each other: gloo binds to the address this machine's "
            "hostname resolves to and waits without a timeout for its peers, so a "
            "network change (VPN up or down, switching networks) mid-run hangs "
            f"it. Check the network and rerun.\n{report}"
        )

    for rank, (p, (out, err)) in enumerate(zip(procs, outs)):
        assert p.returncode == 0, f"rank {rank} failed:\nstdout:\n{out}\nstderr:\n{err}"

    return outs


def test_pipeline_multiprocess(
    provide_test_data: Path, tmp_path: Path, precision: str
) -> None:
    """Two coordinated processes (jax.distributed, 1 CPU device each) solve once.

    Verifies the full multi-process path: coordinator bring-up through the
    MASTER_ADDR/RANK env route in init_distributed, RFI padding/sharding across
    processes, worker stdout silence, and rank-0-only result writing.
    """
    if precision != "double":
        pytest.skip("uses components that require double precision")

    cmd, out_dir = _prepare_sharded_run(provide_test_data, tmp_path)
    outs = _run_two_processes(cmd, tmp_path)

    rank0_out = outs[0][0]
    assert "Sharding RFI sources over 2 devices:" in rank0_out
    _assert_chi2(rank0_out, _SHARDED_CHI2_REF)

    # Workers must be silent and must not write results; rank 0 wrote them once.
    # The CPU collectives backend (gloo) prints a connection banner from C++ straight to
    # fd 1 on every rank during jax.distributed.initialize -- before any tabascal code
    # runs, and out of reach of suppress_worker_stdout, which only rebinds sys.stdout.
    # It is runtime chatter, not tabascal output, so drop it before asserting silence.
    worker_out = "".join(
        line for line in outs[1][0].splitlines(keepends=True)
        if not line.startswith("[Gloo]")
    )
    assert worker_out == "", f"rank 1 was not silent:\n{worker_out}"
    # One run directory, created by rank 0 and shared, and finished on it.
    (run_dir,) = (out_dir / "runs").glob("pipe_*")
    assert (run_dir / "results" / "map_pred.zarr").is_dir()
    assert json.loads((run_dir / "run.json").read_text())["status"] == "finished"


def test_pipeline_multiprocess_per_sat(
    provide_test_data: Path, tmp_path: Path, precision: str
) -> None:
    """``data.save_rfi_per_sat`` across two processes: the sharded decomposition.

    Nothing single-process reaches what this covers. The per-satellite
    evaluation runs inside ``psum_over_rfi``'s ``shard_map``, so it is a
    collective every rank has to make -- a rank that skipped it, or made a
    different number of them, would hang here rather than in a comment -- and
    its source mask has to be a *global* array on the RFI sharding, since a
    process-local one of the full length describes an axis each process holds
    only a shard of. The 3 satellites are padded to 4 for the 2-device mesh, so
    this is also where the padded dummy has to stay out of what is written.
    """
    if precision != "double":
        pytest.skip("uses components that require double precision")

    cmd, out_dir = _prepare_sharded_run(
        provide_test_data, tmp_path, save_rfi_per_sat=True
    )
    outs = _run_two_processes(cmd, tmp_path)

    assert "Padded 3 RFI sources to 4" in outs[0][0]

    # Written once, by rank 0, and holding only the real satellites.
    _assert_per_sat_results(out_dir)
