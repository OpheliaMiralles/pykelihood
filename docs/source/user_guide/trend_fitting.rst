Legacy trend fitting
====================

The existing kernel interface can place a covariate-dependent trend in a
distribution parameter. New models can use the effects API described in
:doc:`../migration`.

>>> import numpy as np
>>> from pykelihood import kernels
>>> from pykelihood.distributions import Normal
>>> x = np.linspace(-1.0, 1.0, 20)
>>> data = 1.0 + 2.0 * x + 0.05 * np.sin(np.arange(x.size))
>>> fit = Normal().fit(data, loc=kernels.linear(x), scale=0.1)
>>> slope, intercept = np.polyfit(x, data, 1)
>>> bool(np.isclose(fit.loc.a.value, intercept, atol=1e-3))
True
>>> bool(np.isclose(fit.loc.b.value, slope, atol=1e-3))
True

``kernels.linear(x)`` represents ``a + b*x``. Its omitted coefficients are free
parameters, while the fitting argument ``scale=0.1`` fixes the noise scale.
