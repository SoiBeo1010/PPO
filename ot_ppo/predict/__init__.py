"""v8 predictive block: tau_s, P_het (Prompt 05) and the Gaussian Process (Prompt 06).

Only ``Predictor`` is meant to be used by the environment. ``tau_actual`` (the "true"
tau used as GP target) is deliberately NOT re-exported here: it may be imported only by
the offline GP data-collection tools, never by anything that builds an observation.
"""

from ot_ppo.predict.predictor import Predictor, PredictResult

__all__ = ["Predictor", "PredictResult"]
