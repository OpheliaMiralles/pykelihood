Legacy fitting with penalties
=============================

The existing fitting interface accepts a custom score to minimize. This remains
available during migration. The explicit-state ``fit_mle`` function implements
maximum likelihood and does not automatically adapt custom legacy scores.

>>> import numpy as np
>>> from pykelihood.distributions import Normal
>>> data = np.array([0.0, 1.0, 2.0, 3.0])
>>> def penalized_score(distribution, observations):
...     return -np.sum(distribution.logpdf(observations)) + 2.0 * abs(distribution.loc())
>>> ordinary = Normal().fit(data, scale=1.0)
>>> penalized = Normal().fit(data, scale=1.0, score=penalized_score)
>>> bool(abs(penalized.loc.value) < abs(ordinary.loc.value))
True

The location penalty moves the fitted location toward zero. Both fits keep the
scale fixed so the comparison isolates the location parameter.
