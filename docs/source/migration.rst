Migrating to explicit parameter state
=====================================

The 0.5 release introduces explicit-state inference alongside the existing API.
The existing distribution and kernel imports remain available during migration.
Substantial legacy adapters are targeted for removal in 0.6 after their supported
replacements have shipped. The new API uses separate imports during this period.

Fitting and inspecting a model
------------------------------

Omitted location and scale arguments create free parameters. Supplied numbers
are fixed constants. Pass a ``Parameter`` when you want to fit a supplied initial
value. Fitting returns a result containing the original model and its fitted
state, and leaves the parameter initial values unchanged.

>>> import numpy as np
>>> from pykelihood.distributions.scipy_wrappers import Normal
>>> from pykelihood.inference import fit_mle
>>> from pykelihood.likelihood import log_likelihood
>>> from pykelihood.parameters import Parameter
>>> location = Parameter(init=1.0)
>>> model = Normal(loc=location, scale=1.0)
>>> data = np.array([-2.0, -1.0, 1.0, 2.0])
>>> result = fit_mle(model, data)
>>> bool(result.optimize_result.success)
True
>>> bool(np.isclose(result.state[location], data.mean(), atol=1e-3))
True
>>> float(location.init)
1.0

Use ``result.state[parameter]`` to inspect a fitted value. SciPy wrappers also
expose named expressions, such as ``model.parameters["loc"]``. Evaluate a
composed expression with ``expression.eval(result.state)``.

Pass ``initial_state={location: 2.0}`` to start a fit at a different value or
``fixed={location: 2.0}`` to hold it constant. Both mappings use parameter
objects as keys, so a shared parameter has the same value wherever it occurs.

Scoring and prediction
----------------------

``log_prob`` returns one log probability per observation. ``log_likelihood``
sums those values. Compare the initial and fitted states of the same model.

>>> initial = log_likelihood(model, data)
>>> fitted = log_likelihood(model, data, state=result.state)
>>> bool(fitted > initial)
True
>>> scores = model.log_prob(data, state=result.state)
>>> bool(np.isclose(scores.sum(), fitted))
True
>>> density = model.pdf(data, state=result.state)
>>> bool(np.all(np.isfinite(density)))
True
>>> samples = model.rvs(size=5, state=result.state, random_state=0)
>>> samples.shape
(5,)

Pass fitted state when evaluating or sampling from a fitted model. The same
model can be evaluated under different states without rebuilding it.

Effects and extreme-value distributions
---------------------------------------

Bind an effect's covariate with ``effect.with_covariate(x)`` and use the resulting
expression as a distribution parameter. Shared ``Parameter`` objects retain
their identity throughout the graph.

Explicit-state GEV and GPD are available from
``pykelihood.distributions.extreme_value``. Their public ``shape`` parameter
uses the statistical convention. GEV reverses SciPy's shape sign, while GPD
preserves it. The plain wrappers in ``scipy_wrappers`` retain SciPy's native
shape names and argument order.

Legacy workflows
----------------

The current legacy API already differs from 0.4.1. In particular, class-level
``Normal.fit(data)`` became instance-level ``Normal().fit(data)``, with a fit
wrapper as the return value. The explicit-state API instead uses
``fit_mle(model, data)`` and ``result.state``.

To define a distribution, subclass ``pykelihood.distributions.core.Distribution``
and implement ``log_prob(x, *, state=None)``. If your model has child nodes,
yield each ``(name, node)`` pair from ``iter_children()`` so the fitter can
discover shared parameters. Fitting expects one score per observation along
the first data axis.

Use the legacy API for profile likelihood intervals, penalized scores and
plotting during migration. These workflows still expect legacy distributions.

For exact reproduction of an existing research environment, retain its pinned
pykelihood version until that workflow has been migrated and checked.
