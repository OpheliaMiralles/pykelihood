Legacy distribution basics
==========================

These examples use the existing distribution API retained during the 0.5
migration. See :doc:`../migration` for explicit-state inference.

Parameters are objects. Read their numerical values through ``value``.
Distribution evaluation follows SciPy's density, CDF and quantile conventions.

>>> import numpy as np
>>> from pykelihood.distributions import Normal
>>> model = Normal(1.0, 2.0)
>>> float(model.loc.value)
1.0
>>> bool(np.allclose(model.cdf([1.0]), [0.5]))
True
>>> samples = model.rvs(size=10, random_state=0)
>>> samples.shape
(10,)

Changes since 0.4.1
-------------------

Parameter values are NumPy arrays. Use ``float(parameter.value)`` when a scalar
Python value is needed. A bare ``Parameter()`` has no initial value. Supply an
initial value explicitly, or provide it through state in the new fitting API.

The historical ``LogNormale`` name is no longer exported. Its ``scale`` argument
represented SciPy's shape parameter. The current ``Lognorm`` wrapper uses SciPy's
native ``s`` shape argument and separate ``loc`` and ``scale`` arguments.

>>> from pykelihood.distributions import Lognorm
>>> lognormal = Lognorm(s=1.0, loc=0.0, scale=1.0)
>>> bool(np.isclose(lognormal.cdf(1.0), 0.5))
True
