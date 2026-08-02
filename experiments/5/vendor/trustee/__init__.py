"""Vendored TRUSTEE core (v1.1.6, CCS22 Jacobs et al.). Only main + tree utils.
GPL-3.0 upstream (github.com/TrusteeML/trustee). Report/plot subpkg omitted to avoid
matplotlib/graphviz/prettytable deps; pandas<2 pin relaxed (compat-tested here).
"""
from .main import Trustee, ClassificationTrustee, RegressionTrustee  # noqa: F401
from ._version import __version__  # noqa: F401
