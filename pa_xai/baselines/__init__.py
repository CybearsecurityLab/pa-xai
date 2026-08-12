"""Third-party explanation baselines, reimplemented for the cross-method benchmark.

Each module documents which parts are reproduced exactly from the authors'
released code (the neighborhood generation, which is what query validity scores)
and which are reimplemented (the estimators, where the originals depend on R or
Python 2.7).
"""

from pa_xai.baselines.lemna import LemnaExplainer
from pa_xai.baselines.xnids import XnidsExplainer

__all__ = ["LemnaExplainer", "XnidsExplainer"]
