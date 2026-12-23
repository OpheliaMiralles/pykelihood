"""Extreme-value distributions with statistical shape conventions."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy import stats

from pykelihood.distributions.core import ParameterInput
from pykelihood.distributions.scipy_adapter import (
    _LOCATION_SCALE_DEFAULTS,
    ParameterDefault,
    ScipyDistribution,
    _resolve_parameters,
)
from pykelihood.state import State


class _ExtremeValueDistribution(ScipyDistribution):
    _negate_shape: bool

    def __init__(
        self,
        loc: ParameterInput = None,
        scale: ParameterInput = None,
        shape: ParameterInput = None,
    ) -> None:
        self._parameters = _resolve_parameters(
            {"loc": loc, "scale": scale, "shape": shape},
            {**_LOCATION_SCALE_DEFAULTS, "shape": ParameterDefault(0.0)},
        )

    def _evaluated_parameters(
        self, state: State | None
    ) -> dict[str, npt.NDArray[np.float64]]:
        parameters = super()._evaluated_parameters(state)
        shape = parameters.pop("shape")
        parameters["c"] = -shape if self._negate_shape else shape
        return parameters


class GEV(_ExtremeValueDistribution):
    """Generalized extreme value law with ``shape = -scipy.stats.genextreme.c``."""

    _scipy_distribution = stats.genextreme
    _negate_shape = True


class GPD(_ExtremeValueDistribution):
    """Generalized Pareto law with ``shape = scipy.stats.genpareto.c``."""

    _scipy_distribution = stats.genpareto
    _negate_shape = False


__all__ = ["GEV", "GPD"]
