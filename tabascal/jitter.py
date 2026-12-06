"""``opt.init_jitter``: a seeded perturbation of the optimiser's start.

A config whose inits are all deterministic makes no random draw, so its start
does not depend on the seed, and a seed alone cannot show how far apart two
fits land. The
jitter adds a draw to the start, so an ensemble over ``seed`` can.

Every fitted parameter is a standard-normal latent (``tabascal.dist``), so an
absolute scale is in units of the prior width. A relative scale is a fraction
of the rms of the block's own start value instead, for starts such as the
matched filter's that sit far from the prior mean. A proportional scale moves
each value by a fraction of that value itself, so small entries of a block
move by little and the block keeps its shape.

Off by default. With ``init_jitter`` null or absent no key is drawn and the
start is the very arrays the components built.
"""

import math
import zlib
from numbers import Real
from typing import Dict, Optional

import jax
import jax.numpy as jnp
from jax import random

from tabascal.distributed import _wants_rfi_axis
from tabascal.seeds import component_key

#: The tag the jitter folds into ``seed`` (tabascal.seeds).
SEED_TAG = "init_jitter"

#: The ways a block's scale can be given.
KINDS = ("absolute", "relative", "proportional")


def _check_scale(scale, where: str) -> float:
    # A bool is a Real to Python, and `init_jitter: true` was not meant as 1.
    if isinstance(scale, bool) or not isinstance(scale, Real) or not math.isfinite(scale) or scale < 0:
        raise ValueError(
            f"opt.init_jitter: {where} must be a finite number >= 0, not {scale!r}."
        )
    return float(scale)


def validate_init_jitter(spec) -> Optional[Dict[str, tuple]]:
    """``opt.init_jitter`` as ``{block: (kind, scale)}``, or None when it is off.

    The config takes either one number, an absolute scale for every block, or
    a mapping from a block to a number (absolute) or to ``{relative: r}``,
    ``{proportional: p}`` or ``{absolute: a}``. A block is a parameter name, or a prefix of one up to an
    underscore, so ``ast`` covers ``ast_k_r_base`` and ``ast_k_i_base``.
    Blocks the mapping leaves out are not jittered.
    """
    if spec is None:
        return None
    if not isinstance(spec, dict):
        return {"": ("absolute", _check_scale(spec, "the scale"))}

    blocks = {}
    for block, value in spec.items():
        if isinstance(value, dict):
            if len(value) != 1 or next(iter(value)) not in KINDS:
                raise ValueError(
                    f"opt.init_jitter.{block} must be a number or one of "
                    f"{{relative: r}} / {{proportional: p}} / {{absolute: a}}, not {value!r}."
                )
            ((kind, scale),) = value.items()
        else:
            kind, scale = "absolute", value
        blocks[str(block)] = (kind, _check_scale(scale, f"{block}"))
    return blocks


def _block_of(name: str, blocks: Dict[str, tuple]) -> Optional[str]:
    """The longest block that names ``name`` or is a prefix of it up to an ``_``."""
    matches = [b for b in blocks if b == "" or name == b or name.startswith(b + "_")]
    return max(matches, key=len) if matches else None


def resolve_init_jitter(spec, names) -> Dict[str, tuple]:
    """``{param: (kind, scale)}`` for every parameter the jitter reaches.

    A block that names no parameter is refused: a typo would otherwise leave
    the start untouched and the ensemble quietly identical.
    """
    blocks = validate_init_jitter(spec) or {}
    unused = [b for b in blocks if b and not any(_block_of(n, {b: None}) for n in names)]
    if unused:
        raise ValueError(
            f"opt.init_jitter names {unused}, which match no parameter. "
            f"The parameters are {sorted(names)}."
        )
    resolved = {}
    for name in names:
        block = _block_of(name, blocks)
        if block is not None and blocks[block][1] > 0:
            resolved[name] = blocks[block]
    return resolved


@jax.jit
def _perturb(x, key, sigma):
    # Under jit the output takes the input's sharding, so a sharded start stays
    # sharded and every rank draws the same values.
    return x + sigma * random.normal(key, x.shape, x.dtype)


@jax.jit
def _perturb_each(x, key, scale):
    # Each value moves by a fraction of itself: x * (1 + scale * draw).
    return x * (1 + scale * random.normal(key, x.shape, x.dtype))


def jitter_init(
    params: Dict, spec, seed: int, n_rfi: Optional[int] = None,
    n_rfi_real: Optional[int] = None,
) -> Dict:
    """``params`` with the seeded jitter added, or ``params`` itself when it is off.

    Each parameter draws from ``fold_in(component_key(seed, "init_jitter"),
    crc32(name))``, so its draw depends on the seed and its own name alone, as
    a component's ``init: sample`` does.

    Under sharding ``n_rfi`` is padded up to a multiple of the device count with
    dark dummy sources whose latents must stay zero. On an RFI-axis parameter
    only the first ``n_rfi_real`` rows are drawn and measured, so the dummies
    stay dark and the jitter on the real sources does not depend on the number
    of devices.
    """
    resolved = resolve_init_jitter(spec, params)
    if not resolved:
        return params

    base = component_key(seed, SEED_TAG)
    out = dict(params)
    for name, (kind, scale) in resolved.items():
        x = params[name]
        padded = (
            n_rfi is not None and n_rfi_real is not None and n_rfi_real < n_rfi
            and _wants_rfi_axis(name, x, n_rfi)
        )
        real = x[:n_rfi_real] if padded else x
        sigma = scale
        key = random.fold_in(base, zlib.crc32(name.encode()))
        if kind == "proportional":
            if not bool(jnp.any(real != 0)):
                raise ValueError(
                    f"opt.init_jitter: {name} starts at zero, so a proportional "
                    "jitter on it is zero. Give it an absolute scale, in prior widths."
                )
            moved = _perturb_each(real, key, scale)
            out[name] = jnp.concatenate([moved, x[n_rfi_real:]]) if padded else moved
            continue
        if kind == "relative":
            # Scaled by the largest entry, so that squaring a start near the
            # dtype's range neither underflows to zero nor overflows to inf.
            # The scaling shifts exponents rather than dividing by the peak,
            # whose reciprocal near the maximum is subnormal and can flush to
            # zero; the rms is formed before the scale so that cannot overflow.
            peak =jnp.max(jnp.abs(real), initial=0.0)
            if float(peak) == 0:
                raise ValueError(
                    f"opt.init_jitter: {name} starts at zero, so a relative "
                    "jitter on it is zero. Give it an absolute scale, in prior widths."
                )
            mantissa, exponent = jnp.frexp(jnp.abs(real))
            peak_mantissa, peak_exponent = jnp.frexp(peak)
            normalized = jnp.ldexp(mantissa, exponent - peak_exponent) / peak_mantissa
            rms = float(peak) * float(jnp.sqrt(jnp.mean(normalized ** 2)))
            sigma = scale * rms
        moved = _perturb(real, key, sigma)
        out[name] = jnp.concatenate([moved, x[n_rfi_real:]]) if padded else moved
    return out


def describe_init_jitter(spec) -> Optional[str]:
    """The jitter as the run header names it, or None when it is off."""
    blocks = validate_init_jitter(spec) or {}
    # A zero scale draws nothing (resolve_init_jitter drops it), so it is not named.
    parts = [
        f"{block or 'every block'} {kind} {scale:g}"
        for block, (kind, scale) in blocks.items()
        if scale > 0
    ]
    if not parts:
        return None
    return "start jittered (" + ", ".join(parts) + ")"
