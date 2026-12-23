Legacy profile likelihood
=========================

The existing profiler takes a distribution and its observations. Pass parameter
names to request confidence intervals. Keep this workflow on the legacy API
when migrating other fits to :doc:`../migration`.

>>> import numpy as np
>>> from pykelihood.distributions import Normal
>>> from pykelihood.profiler import Profiler
>>> data = np.array([0.0, 1.0, 3.0, 4.0])
>>> fit = Normal().fit(data)
>>> profiler = Profiler(fit.fitted, data, inference_confidence=0.95)
>>> lower, upper = profiler.confidence_interval("loc")
>>> bool(lower < fit.loc.value < upper)
True

``inference_confidence`` is the confidence level. Interval bounds are found by
refitting nuisance parameters and solving for the likelihood-ratio cutoff.
The ``profiles`` property provides profile grids as pandas DataFrames, with
parameter values and the fitted score. Information criteria are available in
``pykelihood.metrics``.
