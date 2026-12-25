"""Maximum-likelihood fitting for explicit-state distribution models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

import numpy as np
import numpy.typing as npt
from scipy.optimize import OptimizeResult, minimize

from pykelihood.distributions.core import Distribution, InvalidDistributionState
from pykelihood.parameters import Parameter
from pykelihood.state import ParameterLayout, State

TDistribution = TypeVar("TDistribution", bound=Distribution)


class NonFiniteInitialLikelihood(ValueError):
    """The supplied starting state cannot be scored against the data."""


@dataclass
class FitResult(Generic[TDistribution]):
    """A structural model paired with its fitted physical-value state."""

    model: TDistribution
    data: npt.NDArray[np.float64] = field(repr=False)
    state: State
    fixed: State
    optimize_result: OptimizeResult


def fit_mle(
    model: TDistribution,
    data: npt.ArrayLike,
    *,
    initial_state: Mapping[Parameter, npt.ArrayLike] | None = None,
    fixed: Mapping[Parameter, npt.ArrayLike] | None = None,
    scipy_args: Mapping[str, Any] | None = None,
) -> FitResult[TDistribution]:
    """Fit free parameters while keeping model structure unchanged.

    ``initial_state`` supplies starting values and ``fixed`` holds parameters
    constant. Both map parameter nodes to physical values. Fixed values take
    precedence over starting values. The first data axis indexes observations.

    The result retains an independent, read-only snapshot of ``data``.
    """
    data_array = np.asarray(data, dtype=np.float64).copy()
    data_array.setflags(write=False)
    return _fit_mle(
        model,
        data_array,
        initial_state=initial_state,
        fixed=fixed,
        scipy_args=scipy_args,
    )


def _fit_mle(
    model: TDistribution,
    data: npt.NDArray[np.float64],
    *,
    initial_state: Mapping[Parameter, npt.ArrayLike] | None = None,
    fixed: Mapping[Parameter, npt.ArrayLike] | None = None,
    scipy_args: Mapping[str, Any] | None = None,
) -> FitResult[TDistribution]:
    """Fit on an owned read-only snapshot, shared by profile refits."""
    full_layout = ParameterLayout.from_node(model)
    fixed_values = fixed or {}
    if any(not isinstance(parameter, Parameter) for parameter in fixed_values):
        raise TypeError("fixed must be keyed by Parameter objects.")
    starting_values = dict(initial_state or {})
    starting_values.update(fixed_values)
    initial = full_layout.initial_state(starting_values)
    fixed_state = {parameter: initial[parameter] for parameter in fixed_values}
    layout = full_layout.without(fixed_state)
    with np.errstate(all="ignore"):
        optimizer_x0 = layout.flatten(initial, transform=True)
    for parameter in layout.parameters:
        coordinates = optimizer_x0[layout.parameter_slices[parameter]]
        if parameter.transform is not None and not np.all(np.isfinite(coordinates)):
            raise ValueError(
                f"Value for {parameter!r} is outside its transform domain."
            )

    def evaluate(values: npt.ArrayLike) -> float:
        current = dict(initial)
        current.update(layout.unflatten(values, transform=True))
        try:
            scores = model.log_prob(data, state=current)
        except InvalidDistributionState:
            return np.inf
        if np.shape(scores) != data.shape[:1]:
            raise ValueError("Fitting requires one log probability per observation.")
        objective = -float(np.sum(scores))
        return np.inf if np.isnan(objective) else objective

    initial_objective = evaluate(optimizer_x0)
    if not np.isfinite(initial_objective):
        raise NonFiniteInitialLikelihood(
            "The model has no finite likelihood at its initial state."
        )

    options = dict(scipy_args or {})
    options.setdefault("method", "Nelder-Mead")
    if layout.vector_size == 0:
        optimize_result = OptimizeResult(
            x=np.array([], dtype=np.float64),
            fun=initial_objective,
            success=True,
            status=0,
            message="No free parameters.",
            nfev=1,
        )
    else:
        optimize_result = minimize(evaluate, optimizer_x0, **options)

    optimizer_x = np.asarray(optimize_result.x, dtype=np.float64).ravel()
    if optimizer_x.size != layout.vector_size:
        raise ValueError(
            "The optimizer returned an unexpected number of parameter values: "
            f"expected {layout.vector_size}, got {optimizer_x.size}."
        )
    final_state = dict(initial)
    final_state.update(layout.unflatten(optimizer_x, transform=True))

    return FitResult(
        model=model,
        data=data,
        state={p: np.array(value, copy=True) for p, value in final_state.items()},
        fixed=fixed_state,
        optimize_result=optimize_result,
    )
