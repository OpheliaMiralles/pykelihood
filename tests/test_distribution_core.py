from collections.abc import Iterator
from math import log, pi
from types import MappingProxyType

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pykelihood.distributions.core import Distribution
from pykelihood.expr import Expr, Node, PathElem
from pykelihood.likelihood import log_likelihood, negative_log_likelihood
from pykelihood.parameters import Parameter
from pykelihood.state import collect_parameters


class UnitNormal(Distribution):
    def __init__(self, location: Expr) -> None:
        self.location = location

    def iter_children(self) -> Iterator[tuple[PathElem, Node]]:
        yield "loc", self.location

    def log_prob(self, x, *, state=None):
        location = self.location.eval({} if state is None else state)
        return -0.5 * (x - location) ** 2 - 0.5 * log(2 * pi)


def test_distribution_traverses_shared_expressions() -> None:
    shared = Parameter(init=1.0)
    model = UnitNormal(shared + shared)
    assert collect_parameters(model) == (shared,)


def test_distributions_do_not_support_expression_arithmetic() -> None:
    model = UnitNormal(Parameter())
    with pytest.raises(TypeError):
        model + 1


def test_likelihood_uses_explicit_state_for_each_observation() -> None:
    location = Parameter(init=0.0)
    model = UnitNormal(location)
    data = np.array([0.0, 1.0, 2.0])
    state = MappingProxyType({location: np.array(1.0)})
    expected = -1.0 - 1.5 * log(2 * pi)

    assert_allclose(log_likelihood(model, data, state=state), expected)
    assert_allclose(negative_log_likelihood(model, data, state=state), -expected)
    assert_allclose(log_likelihood(model, 0.0), -0.5 * log(2 * pi))
    assert location.init == 0.0


def test_likelihood_preserves_the_score_dtype() -> None:
    location = Parameter(shape=(3,))
    model = UnitNormal(location)
    data = np.ones(3, dtype=np.float32)
    value = np.zeros(3, dtype=np.float32)
    state = {location: value}

    assert location.eval(state) is value
    score = log_likelihood(model, data, state=state)
    assert score.dtype == np.float32


def test_likelihood_sums_scores_for_multidimensional_data() -> None:
    model = UnitNormal(Parameter(init=0.0))
    data = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert_allclose(log_likelihood(model, data), -1.0 - 2 * log(2 * pi))
