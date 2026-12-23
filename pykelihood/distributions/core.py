"""Distribution nodes with pointwise log probabilities."""

from __future__ import annotations

import abc
from typing import Union

import numpy as np
import numpy.typing as npt

from pykelihood.expr import Expr, Node
from pykelihood.state import State

ParameterInput = Union[Expr, npt.ArrayLike, None]
RandomState = Union[int, np.random.Generator, np.random.RandomState, None]


class InvalidDistributionState(ValueError):
    """The parameter values do not define a valid distribution."""


class Distribution(Node, abc.ABC):
    """A probability law. Expose any child nodes through ``iter_children``."""

    @abc.abstractmethod
    def log_prob(
        self, x: npt.ArrayLike, *, state: State | None = None
    ) -> npt.NDArray | np.floating | float:
        """Return one log probability per observation, reducing any event axes.

        State maps parameters to arrays. Use zero-dimensional arrays for scalars.
        """
        raise NotImplementedError


class SampleableDistribution(Distribution):
    """A probability law that can also generate random observations."""

    @abc.abstractmethod
    def rvs(
        self,
        size: int | tuple[int, ...] | None = None,
        *,
        state: State | None = None,
        random_state: RandomState = None,
    ) -> npt.ArrayLike:
        raise NotImplementedError


class UnivariateContinuousDistribution(Distribution):
    """A univariate continuous law with density, CDF, and quantile operations."""

    def pdf(self, x: npt.ArrayLike, *, state: State | None = None) -> npt.ArrayLike:
        return np.exp(self.log_prob(x, state=state))

    def logpdf(self, x: npt.ArrayLike, *, state: State | None = None) -> npt.ArrayLike:
        return self.log_prob(x, state=state)

    @abc.abstractmethod
    def cdf(self, x: npt.ArrayLike, *, state: State | None = None) -> npt.ArrayLike:
        raise NotImplementedError

    @abc.abstractmethod
    def ppf(self, q: npt.ArrayLike, *, state: State | None = None) -> npt.ArrayLike:
        raise NotImplementedError
