"""Likelihoods for one model and one dataset."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from pykelihood.distributions.core import Distribution
from pykelihood.state import State


def log_likelihood(
    model: Distribution, data: npt.ArrayLike, *, state: State | None = None
) -> np.floating:
    """Sum the pointwise log probabilities returned by the model."""
    return np.sum(model.log_prob(data, state=state))


def negative_log_likelihood(
    model: Distribution, data: npt.ArrayLike, *, state: State | None = None
) -> np.floating:
    """Return the negative log likelihood for minimization."""
    return -log_likelihood(model, data, state=state)
