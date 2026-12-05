"""The prediction returns one visibility per executable and equals the single call."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.tree_util import tree_map
from numpyro.infer import Predictive

from tabascal import tab_tools
from tabascal.config import VIS_STATE_KEYS

SHAPE = (3, 2, 4)


def _model(obs_data=None, state=None, constants=None):
    amp = numpyro.sample("amp", dist.Normal(0.0, 1.0).expand(SHAPE[:1]).to_event(1))
    vis_ast = (amp[:, None, None] * constants["ast"]).astype(complex)
    vis_rfi = (amp[:, None, None] ** 2 * constants["rfi"]).astype(complex)
    numpyro.deterministic("rfi_A", amp * 2.0)
    numpyro.deterministic("vis_rfi", vis_rfi)
    numpyro.deterministic("vis_ast", vis_ast)
    vis_obs = numpyro.deterministic("vis_obs", vis_ast + vis_rfi)
    numpyro.sample("obs", dist.Normal(vis_obs.real, 1.0).to_event(3), obs=obs_data)


def _inputs():
    rng = np.random.default_rng(0)
    constants = {k: jnp.asarray(rng.normal(size=SHAPE), jnp.float32) for k in ("ast", "rfi")}
    params = {"amp": jnp.asarray(rng.normal(size=SHAPE[:1]), jnp.float32)}
    vis_obs = jnp.asarray(rng.normal(size=SHAPE) + 1j * rng.normal(size=SHAPE)).astype(complex)
    flags = jnp.asarray(rng.random(SHAPE) < 0.2)
    return constants, params, vis_obs, flags


def test_parts_equal_the_single_call():
    constants, params, vis_obs, flags = _inputs()
    key = jax.random.PRNGKey(3)
    pred, rchi2 = tab_tools._predict(
        _model, 0, key, params, None, None, constants, vis_obs, 1.0, flags
    )
    whole = Predictive(_model, posterior_samples=tree_map(lambda x: x[None], params), batch_ndims=1)(
        key, obs_data=None, state=None, constants=constants
    )
    whole.pop("obs")
    assert set(pred) == set(whole)
    for name, leaf in whole.items():
        np.testing.assert_array_equal(np.asarray(pred[name]), np.asarray(leaf))
    expected = tab_tools.reduced_chi2(whole["vis_obs"][0], vis_obs, 1.0, flags)
    assert float(rchi2) == float(expected)


def test_visibilities_come_back_on_the_host():
    constants, params, vis_obs, flags = _inputs()
    pred, _ = tab_tools._predict(
        _model, 0, jax.random.PRNGKey(0), params, None, None, constants, vis_obs, 1.0, flags
    )
    for name in VIS_STATE_KEYS:
        assert isinstance(pred[name], np.ndarray)
        assert pred[name].shape == (1,) + SHAPE


def test_each_executable_returns_one_visibility():
    constants, params, vis_obs, flags = _inputs()
    args = (jax.random.PRNGKey(0), params, None, None, constants, vis_obs, 1.0, flags)
    small, rchi2 = tab_tools._predict_sites(_model, 0, None, *args)
    assert not set(small) & set(VIS_STATE_KEYS) and rchi2 is None
    for name in VIS_STATE_KEYS:
        part, rchi2 = tab_tools._predict_sites(_model, 0, name, *args)
        assert set(part) == {name}
        assert (rchi2 is not None) == (name == "vis_obs")


def test_a_model_without_a_visibility_site_is_predicted():
    def model(obs_data=None, state=None, constants=None):
        amp = numpyro.sample("amp", dist.Normal(0.0, 1.0).expand(SHAPE[:1]).to_event(1))
        vis_obs = numpyro.deterministic("vis_obs", (amp[:, None, None] * constants["ast"]).astype(complex))
        numpyro.sample("obs", dist.Normal(vis_obs.real, 1.0).to_event(3), obs=obs_data)

    constants, params, vis_obs, flags = _inputs()
    pred, rchi2 = tab_tools._predict(
        model, 0, jax.random.PRNGKey(0), params, None, None, constants, vis_obs, 1.0, flags
    )
    assert set(pred) == {"vis_obs"} and rchi2 is not None
