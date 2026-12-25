"""Distribution nodes with pointwise log probabilities."""

from __future__ import annotations

import abc

import numpy as np
import numpy.typing as npt

from pykelihood.expr import Node
from pykelihood.state import State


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
