"""SciPy implementation of explicit-state continuous distributions."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
from scipy.stats import rv_continuous

from pykelihood.distributions.core import (
    ParameterInput,
    RandomState,
    SampleableDistribution,
    UnivariateContinuousDistribution,
)
from pykelihood.expr import Expr, Node, PathElem, ensure_node, require_expr
from pykelihood.parameters import Parameter
from pykelihood.state import PositiveTransform, State, Transform


@dataclass(frozen=True)
class ParameterDefault:
    """Initial value and optional transform for an omitted parameter."""

    value: npt.ArrayLike
    transform: Transform | None = None


_LOCATION_SCALE_DEFAULTS = {
    "loc": ParameterDefault(0.0),
    "scale": ParameterDefault(1.0, PositiveTransform()),
}


def _shape_names(distribution: rv_continuous) -> tuple[str, ...]:
    if not distribution.shapes:
        return ()
    return tuple(name.strip() for name in distribution.shapes.split(","))


def _resolve_parameters(
    parameters: Mapping[str, ParameterInput],
    defaults: Mapping[str, ParameterDefault] | None = None,
) -> Mapping[str, Expr]:
    resolved: dict[str, Expr] = {}
    for name, value in parameters.items():
        if value is not None:
            resolved[name] = require_expr(ensure_node(value))
            continue
        if defaults is None or name not in defaults:
            raise TypeError(f"Missing required distribution parameter: {name}")
        default = defaults[name]
        resolved[name] = Parameter(
            init=default.value, transform=default.transform, name=name
        )
    return MappingProxyType(resolved)


class ScipyDistribution(UnivariateContinuousDistribution, SampleableDistribution):
    """Continuous SciPy distribution evaluated from expression parameters."""

    def __init__(
        self,
        scipy_distribution: rv_continuous,
        parameters: Mapping[str, ParameterInput],
        *,
        defaults: Mapping[str, ParameterDefault] | None = None,
    ) -> None:
        shape_names = _shape_names(scipy_distribution)
        unknown = set(parameters) - set(shape_names) - {"loc", "scale"}
        if unknown:
            raise TypeError(
                f"Unknown distribution parameters: {', '.join(sorted(unknown))}"
            )
        for name in shape_names:
            if parameters.get(name) is None:
                raise TypeError(f"Missing required distribution parameter: {name}")

        self._scipy_distribution = scipy_distribution
        self._parameters = _resolve_parameters(parameters, defaults)

    @property
    def parameters(self) -> Mapping[str, Expr]:
        return self._parameters

    def iter_children(self) -> Iterator[tuple[PathElem, Node]]:
        yield from self.parameters.items()

    def _evaluated_parameters(
        self, state: State | None
    ) -> dict[str, npt.NDArray[np.float64]]:
        parameter_state = {} if state is None else state
        return {
            name: np.asarray(parameter.eval(parameter_state), dtype=np.float64)
            for name, parameter in self.parameters.items()
        }

    def rvs(
        self,
        size: int | tuple[int, ...] | None = None,
        *,
        state: State | None = None,
        random_state: RandomState = None,
    ) -> npt.NDArray[np.float64]:
        parameters = self._evaluated_parameters(state)
        batch_shape = np.broadcast_shapes(
            *(value.shape for value in parameters.values())
        )
        sample_shape = (
            () if size is None else (size,) if isinstance(size, int) else size
        )
        return np.asarray(
            self._scipy_distribution.rvs(
                **parameters, size=sample_shape + batch_shape, random_state=random_state
            ),
            dtype=np.float64,
        )

    def pdf(
        self, x: npt.ArrayLike, *, state: State | None = None
    ) -> npt.NDArray[np.float64]:
        return np.asarray(
            self._scipy_distribution.pdf(x, **self._evaluated_parameters(state)),
            dtype=np.float64,
        )

    def log_prob(
        self, x: npt.ArrayLike, *, state: State | None = None
    ) -> npt.NDArray[np.float64]:
        return np.asarray(
            self._scipy_distribution.logpdf(x, **self._evaluated_parameters(state)),
            dtype=np.float64,
        )

    def cdf(
        self, x: npt.ArrayLike, *, state: State | None = None
    ) -> npt.NDArray[np.float64]:
        return np.asarray(
            self._scipy_distribution.cdf(x, **self._evaluated_parameters(state)),
            dtype=np.float64,
        )

    def ppf(
        self, q: npt.ArrayLike, *, state: State | None = None
    ) -> npt.NDArray[np.float64]:
        return np.asarray(
            self._scipy_distribution.ppf(q, **self._evaluated_parameters(state)),
            dtype=np.float64,
        )
