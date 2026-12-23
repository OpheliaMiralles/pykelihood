from collections.abc import Iterator

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import stats

from pykelihood.distributions.core import Distribution, InvalidDistributionState
from pykelihood.expr import Constant, Expr, Node, PathElem
from pykelihood.inference import fit_mle
from pykelihood.likelihood import negative_log_likelihood
from pykelihood.parameters import Parameter
from pykelihood.state import PositiveTransform


class NormalScore(Distribution):
    def __init__(self, location: Expr, scale: Expr) -> None:
        self.location = location
        self.scale = scale

    def iter_children(self) -> Iterator[tuple[PathElem, Node]]:
        yield "loc", self.location
        yield "scale", self.scale

    def log_prob(self, x, *, state=None):
        values = {} if state is None else state
        scale = self.scale.eval(values)
        if np.any(scale <= 0):
            raise InvalidDistributionState("Scale must be positive.")
        return stats.norm.logpdf(x, loc=self.location.eval(values), scale=scale)


def test_scoring_only_model_fits_without_sampling_or_density_methods() -> None:
    location = Parameter(init=0.0)
    scale = Parameter(init=2.0, transform=PositiveTransform())
    model = NormalScore(location, scale)
    observations = np.array([1.0, 2.0, 3.0])
    starting = {location: np.array(0.5), scale: np.array(2.0)}
    result = fit_mle(model, observations, initial_state=starting, fixed={location: 0.0})

    assert result.model is model
    assert result.optimize_result.success
    assert result.state[location] == 0.0
    assert result.state[scale] == pytest.approx(np.sqrt(14.0 / 3), rel=1e-3)
    assert_allclose(observations, [1.0, 2.0, 3.0])
    assert starting[location] == 0.5
    assert starting[scale] == 2.0
    assert location.init == 0.0
    assert scale.init == 2.0


def test_fitted_state_is_independent_of_optimizer_and_fixed_values() -> None:
    location = Parameter(init=0.0)
    scale = Parameter(init=1.0)
    model = NormalScore(location, scale)
    result = fit_mle(model, [0.0, 1.0, 2.0], fixed={scale: 1.0})

    result.optimize_result.x[:] = 0.0
    result.fixed[scale][...] = 2.0
    assert result.state[location] == pytest.approx(1.0, abs=1e-3)
    assert result.state[scale] == 1.0


def test_fitting_rejects_unknown_and_incorrectly_shaped_state() -> None:
    location = Parameter(init=0.0)
    model = NormalScore(location, Parameter(init=1.0))
    with pytest.raises(ValueError, match="not present in the model"):
        fit_mle(model, [1.0], initial_state={Parameter(init=1.0): 2.0})
    with pytest.raises(ValueError, match="shape"):
        fit_mle(model, [1.0], initial_state={location: [1.0, 2.0]})
    with pytest.raises(TypeError, match="keyed by Parameter"):
        fit_mle(model, [1.0], fixed={"loc": 0.0})


def test_uninitialized_parameter_accepts_an_explicit_start() -> None:
    location = Parameter()
    model = NormalScore(location, Parameter(init=1.0))
    with pytest.raises(ValueError, match="uninitialized"):
        fit_mle(model, [1.0, 2.0, 3.0])
    result = fit_mle(model, [1.0, 2.0, 3.0], initial_state={location: 0.0})
    assert result.state[location] == pytest.approx(2.0, abs=1e-3)
    assert location.init is None


def test_fitting_rejects_broadcasting_across_observations() -> None:
    model = NormalScore(Parameter(init=[0.0, 1.0]), Constant(1.0))
    with pytest.raises(ValueError, match="one log probability per observation"):
        fit_mle(model, np.array([[0.0], [1.0]]))


def test_invalid_optimizer_proposals_are_rejected() -> None:
    scale = Parameter(init=1.0)
    model = NormalScore(Constant(0.0), scale)
    result = fit_mle(
        model, [-1.0, 1.0], scipy_args={"options": {"initial_simplex": [[1.0], [-1.0]]}}
    )
    assert result.optimize_result.success
    assert result.state[scale] == pytest.approx(1.0, abs=1e-3)


def test_optimizer_failure_is_exposed() -> None:
    model = NormalScore(Parameter(init=0.0), Parameter(init=1.0))
    result = fit_mle(model, [1.0, 2.0], scipy_args={"options": {"maxiter": 1}})
    assert not result.optimize_result.success


def test_fixed_parameters_do_not_need_finite_optimizer_coordinates() -> None:
    location = Parameter(init=0.0, transform=PositiveTransform())
    model = NormalScore(location, Parameter(init=1.0))
    result = fit_mle(model, [-1.0, 1.0], fixed={location: 0.0})
    assert result.optimize_result.success
    assert result.state[location] == 0.0
    with pytest.raises(ValueError, match="transform domain"):
        fit_mle(model, [-1.0, 1.0])


def test_constant_model_has_no_free_state_and_rejects_impossible_data() -> None:
    model = NormalScore(Constant(0.0), Constant(1.0))
    result = fit_mle(model, [0.0, 1.0])
    assert result.state == {}
    assert result.optimize_result.success
    assert result.optimize_result.fun == negative_log_likelihood(model, [0.0, 1.0])
    with pytest.raises(ValueError, match="no finite likelihood"):
        fit_mle(model, [np.inf])
