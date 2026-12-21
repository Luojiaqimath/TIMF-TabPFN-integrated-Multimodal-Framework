"""TIMF and TI-Adapter: tabular-image estimators."""
from .estimators import TIMFClassifier, TIMFRegressor, TIAdapterClassifier, TIAdapterRegressor
from .embedding import TabularEncoder, aggregate_embeddings
from .models import TIMFNetwork, TIAdapterNetwork

__version__ = "0.1.3"
__all__ = ["TIMFClassifier", "TIMFRegressor", "TIAdapterClassifier", "TIAdapterRegressor",
           "TabularEncoder", "aggregate_embeddings", "TIMFNetwork", "TIAdapterNetwork"]
