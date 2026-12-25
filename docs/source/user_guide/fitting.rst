Legacy fitting
==============

The existing instance method returns a ``Fit`` wrapper. Its ``fitted`` attribute
contains the fitted distribution, and ``optimize_result`` contains the optimizer
diagnostics. The wrapper also forwards distribution attributes and methods.
See :doc:`../migration` for the explicit-state API.

>>> import numpy as np
>>> from pykelihood.distributions import Normal
>>> data = np.array([-2.0, -1.0, 1.0, 2.0])
>>> fit = Normal().fit(data)
>>> bool(fit.optimize_result.success)
True
>>> bool(np.isclose(fit.fitted.loc.value, data.mean(), atol=1e-3))
True
>>> bool(np.isclose(fit.fitted.scale.value, data.std(), atol=1e-3))
True

For a Normal sample, the maximum-likelihood estimates are the sample mean and
population-standard-deviation formula, computed by ``data.std()``. Numerical
optimization can leave small differences from those analytic estimates.

Pass fixed values to the fitting method.

>>> fixed = Normal().fit(data, loc=1.0)
>>> float(fixed.loc.value)
1.0
