"""jmeans: Fast scikit-learn drop-in KMeans powered by j-means v3 (VNL + Balanced Adaptive-IVF + PSCS)."""

from .jmeans import JMeans
from .sklearn_api import KMeans

__version__ = "0.3.1"
__all__ = ["KMeans", "JMeans", "__version__"]


def __getattr__(name: str):
    if name == "JMeansGPU":
        from .jmeans_gpu import JMeansGPU

        return JMeansGPU
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
