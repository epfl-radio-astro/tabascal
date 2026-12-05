"""The loss is normalised by the number of visibilities, which can pass 2**31."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tabascal.tab_tools import _n_vis


class _Sized:
    def __init__(self, size):
        self.size = size


@jax.jit
def _normalise(lp, n):
    return -lp / n


def test_count_past_int32_enters_a_jitted_step():
    size = 2**31 + 5
    # As a Python int the count cannot be parsed under single precision.
    if not jax.config.jax_enable_x64:
        with pytest.raises(OverflowError):
            _normalise(jnp.float32(1.0), size)
    out = _normalise(jnp.float32(1.0), _n_vis(_Sized(size)))
    np.testing.assert_allclose(out, -1.0 / size, rtol=1e-6)


@pytest.mark.parametrize("size", [1, 7, 3 * 5 * 7 * 11, 2**24 + 1, 2**31 - 1])
def test_float_count_gives_the_same_loss_as_the_int_count(size):
    lp = jnp.float32(-12345.678)
    assert _normalise(lp, _n_vis(_Sized(size))) == _normalise(lp, size)
