"""Official TabPFN embedding API and sample-aligned ensemble aggregation."""
from __future__ import annotations
import numpy as np


def aggregate_embeddings(embeddings, aggregation="concat"):
    """Convert (estimators, samples, features) to (samples, features)."""
    a = np.asarray(embeddings)
    if a.ndim != 3:
        raise ValueError(f"Expected (estimators, samples, features), got {a.shape}")
    if aggregation == "first":
        result = a[0]
    elif aggregation == "mean":
        result = a.mean(axis=0)
    elif aggregation == "concat":
        result = a.transpose(1, 0, 2).reshape(a.shape[1], -1)
    else:
        raise ValueError("aggregation must be first, mean or concat")
    return np.ascontiguousarray(result, dtype=np.float32)


class TabularEncoder:
    """Vanilla/robust official extraction, or paper-style OOF ensemble concat.

    Defaults: vanilla=(0 folds, 1 estimator, first); robust=(10, 1, first);
    concat=(10, 8, concat). Explicit overrides are independent.
    """
    def __init__(self, task="classification", method="concat", n_fold=None,
                 n_estimators=None, aggregation=None, model_path="auto", device="auto",
                 categorical_features_indices=None, random_state=42, tabpfn_kwargs=None, model_version=None):
        self.task = task
        self.method = method
        self.n_fold = n_fold
        self.n_estimators = n_estimators
        self.aggregation = aggregation
        self.model_path = model_path
        self.model_version = model_version
        self.device = device
        self.categorical_features_indices = categorical_features_indices
        self.random_state = random_state
        self.tabpfn_kwargs = tabpfn_kwargs

    def _make_transformer(self):
        try:
            from tabpfn import TabPFNClassifier, TabPFNRegressor
            from tabpfn_extensions.embedding import TabPFNEmbedding
        except ImportError as exc:
            raise ImportError("Install the local tabpfn and tabpfn-extensions packages; the cloud client cannot extract embeddings.") from exc
        profiles = {"vanilla": (0, 1, "first"), "robust": (10, 1, "first"),
                    "concat": (10, 8, "concat"), "first": (10, 8, "first"),
                    "mean": (10, 8, "mean")}
        if self.method not in profiles:
            raise ValueError(f"embedding_method must be one of {tuple(profiles)}")
        folds, estimators, agg = profiles[self.method]
        self.n_fold_ = folds if self.n_fold is None else self.n_fold
        self.n_estimators_ = estimators if self.n_estimators is None else self.n_estimators
        self.aggregation_ = agg if self.aggregation is None else self.aggregation
        if self.n_fold_ != 0 and self.n_fold_ < 2:
            raise ValueError("n_fold must be 0 or >= 2")
        if self.n_estimators_ < 1:
            raise ValueError("n_estimators must be positive")
        kwargs = dict(self.tabpfn_kwargs or {})
        reserved = {"model_path", "device", "n_estimators", "categorical_features_indices", "random_state"}
        if reserved.intersection(kwargs):
            raise ValueError("Set model_path, device, n_estimators, categorical_features_indices and random_state directly, not in tabpfn_kwargs")
        kwargs.update(model_path=self.model_path if self.model_path is not None else "auto",
                      device=self.device, n_estimators=self.n_estimators_, random_state=self.random_state)
        if self.categorical_features_indices is not None:
            kwargs["categorical_features_indices"] = list(self.categorical_features_indices)
        if self.task not in ("classification", "regression"):
            raise ValueError("Invalid task")
        cls = TabPFNClassifier if self.task == "classification" else TabPFNRegressor
        # Leave all other model/inference settings to upstream defaults.
        if self.model_version is not None:
            if self.model_path not in (None, "auto"):
                raise ValueError("Use either model_version for automatic download or an explicit model_path")
            from tabpfn.constants import ModelVersion
            kwargs.pop("model_path")
            model = cls.create_default_for_version(ModelVersion(self.model_version), **kwargs)
        else:
            model = cls(**kwargs)
        return TabPFNEmbedding(model=model, n_fold=self.n_fold_)

    def fit_transform(self, X, y):
        self.transformer_ = self._make_transformer()
        if self.n_fold_ > len(y):
            raise ValueError("n_fold exceeds training sample count; choose a smaller n_fold")
        if self.task == "classification" and self.n_fold_ >= 2:
            _, counts = np.unique(y, return_counts=True)
            if counts.min() < 2:
                raise ValueError("OOF embeddings require at least two training samples in every class")
        result = aggregate_embeddings(self.transformer_.fit_transform(X, y), self.aggregation_)
        self.feature_dim_ = result.shape[1]
        return result

    def transform(self, X):
        if not hasattr(self, "transformer_"):
            raise RuntimeError("Fit the tabular encoder first")
        result = aggregate_embeddings(self.transformer_.transform(X), self.aggregation_)
        if result.shape[1] != self.feature_dim_:
            raise RuntimeError("TabPFN embedding width changed between fit and transform")
        return result
