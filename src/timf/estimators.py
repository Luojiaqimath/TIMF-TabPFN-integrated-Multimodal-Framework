"""Fit/predict interfaces for TIMF and TI-Adapter."""
from __future__ import annotations
import math
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted
from .data import PairedDataset, TrainingBatches, take_rows
from .embedding import TabularEncoder
from .models import TIMFNetwork, TIAdapterNetwork, normalize_fusion


def resolve_device(device):
    if device == "auto" or device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = torch.device(device)
    if result.type == "cuda" and (not torch.cuda.is_available() or (result.index is not None and result.index >= torch.cuda.device_count())):
        raise RuntimeError(f"Requested {result}, but that CUDA device is unavailable")
    if result.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested MPS, but it is unavailable")
    return result


def _pair(X_tabular, X_image):
    if X_image is None:
        if not isinstance(X_tabular, tuple) or len(X_tabular) != 2:
            raise ValueError("Pass X_tabular, X_image or a tuple (X_tabular, X_image)")
        X_tabular, X_image = X_tabular
    if not hasattr(X_tabular, "shape"):
        X_tabular = np.asarray(X_tabular)
    if len(X_tabular.shape) != 2:
        raise ValueError("Tabular input must be a 2D array or DataFrame")
    if len(X_tabular) != len(X_image) or len(X_tabular) == 0:
        raise ValueError("Pass nonempty tabular rows and matching images")
    return X_tabular, X_image


class _BaseMultimodal(BaseEstimator):
    """Scikit-learn-style estimators with explicit paired modality arguments.

    Parameters are intentionally stored unchanged for get_params/set_params/clone.
    See README for defaults and model-specific valid options.
    """
    _family = "timf"
    _task = "classification"

    def __init__(self, *, fusion="cat", embedding_method="concat", embedding_aggregation=None,
                 n_fold=None, n_estimators=None, model_path="auto", model_version=None, image_weights="auto",
                 categorical_features_indices=None, backbone="resnet50", finetune_strategy=None,
                 adapter_layers=("layer3", "layer4"), adapter_hidden_channels=16,
                 tabular_adapter=True, freeze_backbone_bn=True, device="auto", tabpfn_device=None,
                 image_size=256, batch_size=32, epochs=100, learning_rate=0.001,
                 weight_decay=0.01, scheduler_step_size=20, scheduler_gamma=0.9,
                 validation_fraction=0.2, random_state=42, num_workers=0,
                 tabpfn_kwargs=None, image_transform=None, verbose=0,
                 image_normalization="imagenet", cache_images=True, missing_image="error",
                 refit=False, early_stopping_patience=10,
                 target_normalization=True, conv_adapter_init="identity"):
        self.fusion = fusion
        self.embedding_method = embedding_method
        self.embedding_aggregation = embedding_aggregation
        self.n_fold = n_fold
        self.n_estimators = n_estimators
        self.model_path = model_path
        self.model_version = model_version
        self.image_weights = image_weights
        self.categorical_features_indices = categorical_features_indices
        self.backbone = backbone
        self.finetune_strategy = finetune_strategy
        self.adapter_layers = adapter_layers
        self.adapter_hidden_channels = adapter_hidden_channels
        self.tabular_adapter = tabular_adapter
        self.freeze_backbone_bn = freeze_backbone_bn
        self.device = device
        self.tabpfn_device = tabpfn_device
        self.image_size = image_size
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.scheduler_step_size = scheduler_step_size
        self.scheduler_gamma = scheduler_gamma
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.num_workers = num_workers
        self.tabpfn_kwargs = tabpfn_kwargs
        self.image_transform = image_transform
        self.verbose = verbose
        self.image_normalization = image_normalization
        self.cache_images = cache_images
        self.missing_image = missing_image
        self.refit = refit
        self.early_stopping_patience = early_stopping_patience
        self.target_normalization = target_normalization
        self.conv_adapter_init = conv_adapter_init

    def _build_tabular_encoder(self):
        return TabularEncoder(task=self._task, method=self.embedding_method, n_fold=self.n_fold,
                              n_estimators=self.n_estimators, aggregation=self.embedding_aggregation,
                              model_path=self.model_path, model_version=self.model_version,
                              device=self.tabpfn_device if self.tabpfn_device is not None else str(self.device_),
                              categorical_features_indices=self.categorical_features_indices,
                              random_state=self.random_state, tabpfn_kwargs=self.tabpfn_kwargs)

    def _build_network(self, outputs, features):
        common = dict(num_classes=outputs, n_tabular_feature=features, backbone=self.backbone,
                      fusion_mode=self.fusion, image_weights=self.image_weights,
                      freeze_backbone_bn=self.freeze_backbone_bn)
        if self._family == "timf":
            return TIMFNetwork(**common, finetune_strategy=self.finetune_strategy or "fully")
        return TIAdapterNetwork(**common, adapter_layers=self.adapter_layers,
                                adapter_hidden_channels=self.adapter_hidden_channels,
                                finetune_strategy=self.finetune_strategy or "residual",
                                tabular_adapter=self.tabular_adapter,
                                conv_adapter_init=self.conv_adapter_init)

    def _encode_targets(self, y):
        y = np.asarray(y)
        if y.ndim != 1:
            raise ValueError("y must be a one-dimensional array")
        if self._task == "classification":
            return self.label_encoder_.transform(y).astype(np.int64)
        # Keep regression targets in original units for the TabPFN context.
        # Fit downstream scaling in float64 before converting neural labels.
        y = y.astype(np.float64)
        if not np.isfinite(y).all():
            raise ValueError("Regression targets must be finite")
        return y

    def _neural_targets(self, y, scaler):
        if self._task == "classification":
            return y
        if scaler is not None:
            y = scaler.transform(y.reshape(-1, 1)).ravel()
        with np.errstate(over="ignore", invalid="ignore"):
            y = y.astype(np.float32)
        if not np.isfinite(y).all():
            raise ValueError("Neural regression targets must be finite in float32; check target scale")
        return y

    def _loader(self, images, embeddings, y=None, training=False):
        ds = PairedDataset(images, embeddings, self.image_size_, y, self.image_transform,
                           cache_images=self.cache_images and y is not None,
                           normalization=self.image_normalization, missing_image=self.missing_image)
        kwargs = dict(num_workers=self.num_workers, pin_memory=self.device_.type == "cuda")
        if training:
            return DataLoader(ds, batch_sampler=TrainingBatches(len(ds), self.batch_size, self.generator_), **kwargs)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=False, **kwargs)

    def _check_options(self):
        if self.epochs < 1 or self.batch_size < 2 or self.scheduler_step_size < 1:
            raise ValueError("epochs and scheduler_step_size must be positive; batch_size >= 2")
        if not 0 <= self.validation_fraction < 1:
            raise ValueError("validation_fraction must be in [0,1)")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.num_workers < 0:
            raise ValueError("Invalid optimizer or DataLoader settings")
        if normalize_fusion(self.fusion) not in ("cat", "sum", "max", "daft"):
            raise ValueError("fusion must be cat/concat, sum, max or daft")
        if self.image_normalization not in ("none", "imagenet"):
            raise ValueError("image_normalization must be 'none' or 'imagenet'")
        if not isinstance(self.target_normalization, (bool, np.bool_)):
            raise ValueError("target_normalization must be True or False")
        if self.conv_adapter_init not in ("identity", "random"):
            raise ValueError("conv_adapter_init must be 'identity' or 'random'")
        if self.missing_image not in ("error", "zeros"):
            raise ValueError("missing_image must be 'error' or 'zeros'")
        if self.early_stopping_patience is not None and (
            not isinstance(self.early_stopping_patience, (int, np.integer)) or self.early_stopping_patience < 1
        ):
            raise ValueError("early_stopping_patience must be a positive integer or None")
        size = (self.image_size, self.image_size) if isinstance(self.image_size, int) else tuple(self.image_size)
        if len(size) != 2 or min(size) < 32:
            raise ValueError("image_size must be >=32 or a (height, width) pair >=32")
        self.image_size_ = size

    def _reset_random_state(self):
        if self.random_state is not None:
            random.seed(self.random_state)
            np.random.seed(self.random_state)
            torch.manual_seed(self.random_state)
        self.generator_ = torch.Generator()
        self.generator_.seed() if self.random_state is None else self.generator_.manual_seed(self.random_state)

    def fit(self, X_tabular, X_image=None, y=None, *, validation_data=None):
        """Fit using aligned tabular rows and images. Optional validation_data=(X_tab, X_img, y).

        Also accepts fit((X_tab, X_img), y). Internal validation is split BEFORE
        fitting TabPFN; training embeddings use fit_transform, validation uses transform.
        By default the fitted context excludes validation rows. With refit=True,
        internal validation chooses the epoch count, then a fresh encoder and
        network train on all passed rows. Explicit external validation is never
        included in refit. Regression target scaling is fit on the current
        training phase only; TabPFN still receives original-scale targets.
        No test data/labels are requested.
        """
        if y is None and X_image is not None and isinstance(X_tabular, tuple) and len(X_tabular) == 2:
            y, X_image = X_image, None
        X_tabular, X_image = _pair(X_tabular, X_image)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X_tabular):
            raise ValueError("y must be 1D and aligned with the modalities")
        self._check_options()
        if self.refit and (validation_data is not None or self.validation_fraction == 0):
            raise ValueError("refit=True requires an internal validation split; "
                             "for external validation, refit explicitly on the desired rows "
                             "with validation_fraction=0 and epochs=best_epoch_")
        # A failed re-fit must not leave the previous fitted model marked as valid.
        for attr in ("model_", "classes_", "label_encoder_", "tabular_encoder_", "target_scaler_"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.device_ = resolve_device(self.device)
        self._reset_random_state()
        self.n_features_in_ = X_tabular.shape[1]
        if validation_data is not None:
            xt, xi, yv = validation_data
            xt, xi = _pair(xt, xi)
            if xt.shape[1] != self.n_features_in_ or len(yv) != len(xt):
                raise ValueError("Invalid validation data dimensions")
            train = X_tabular, X_image, y
            val = xt, xi, np.asarray(yv)
        elif self.validation_fraction > 0:
            stratify = y if self._task == "classification" else None
            try:
                tr, va = train_test_split(np.arange(len(y)), test_size=self.validation_fraction,
                                          random_state=self.random_state, stratify=stratify)
            except ValueError as exc:
                raise ValueError("Could not form validation split; use explicit validation_data or validation_fraction=0 for tiny datasets") from exc
            train = take_rows(X_tabular, tr), take_rows(X_image, tr), y[tr]
            val = take_rows(X_tabular, va), take_rows(X_image, va), y[va]
        else:
            train, val = (X_tabular, X_image, y), None
        xt, xi, yt = train
        if len(yt) < 2:
            raise ValueError("Training split must contain at least two samples")
        if self._task == "classification":
            self.label_encoder_ = LabelEncoder().fit(yt)
            self.classes_ = self.label_encoder_.classes_
            if len(self.classes_) < 2 or len(np.unique(y)) != len(self.classes_):
                raise ValueError("All target classes must occur in the training split, with at least two classes")
            outputs = len(self.classes_)
            criterion = nn.CrossEntropyLoss()
        else:
            outputs = 1
            criterion = nn.MSELoss()
        self.refit_history_ = []
        self.refitted_ = False
        model, encoder, dim, history, best_epoch, target_scaler = self._train_phase(
            train, val, outputs, criterion, self.epochs
        )
        self.history_ = history
        self.best_epoch_ = best_epoch
        if self.refit:
            # Release the selection model/context before constructing new ones.
            # The final context and OOF embeddings must be recomputed together.
            del model, encoder
            self._reset_random_state()
            model, encoder, dim, self.refit_history_, _, target_scaler = self._train_phase(
                (X_tabular, X_image, y), None, outputs, criterion, best_epoch
            )
            self.refitted_ = True
            self.n_context_samples_ = len(y)
        else:
            self.n_context_samples_ = len(yt)
        model.eval()
        self.n_trainable_parameters_ = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.n_parameters_ = sum(p.numel() for p in model.parameters())
        self.embedding_dim_ = dim
        self.tabular_encoder_ = encoder
        self.target_scaler_ = target_scaler
        self.model_ = model
        return self

    def _train_phase(self, train, val, outputs, criterion, epochs):
        xt, xi, yt = train
        yt = self._encode_targets(yt)
        target_scaler = None
        if self._task == "regression" and self.target_normalization:
            target_scaler = StandardScaler().fit(yt.reshape(-1, 1))
        # For compatibility with v0.1.3 when scaling is disabled, keep its
        # float32 raw-target input. Otherwise keep the original-scale targets
        # at float64; only the downstream labels are standardized.
        train_labels = self._neural_targets(yt, target_scaler)
        context_y = yt if target_scaler is not None else train_labels
        encoder = self._build_tabular_encoder()
        train_emb = encoder.fit_transform(xt, context_y)
        train_loader = self._loader(xi, train_emb, train_labels, training=True)
        val_loader = None
        if val is not None:
            xv, iv, yv = val
            yv = self._neural_targets(self._encode_targets(yv), target_scaler)
            val_loader = self._loader(iv, encoder.transform(xv), yv)
        model = self._build_network(outputs, train_emb.shape[1]).to(self.device_)
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=self.learning_rate, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=self.scheduler_step_size, gamma=self.scheduler_gamma)
        history = []
        best_epoch = epochs
        best_loss, best_state = math.inf, None
        for epoch in range(1, epochs + 1):
            model.train()
            train_loss = self._epoch(model, train_loader, criterion, optimizer)
            entry = {"epoch": epoch, "train_loss": train_loss}
            if val_loader is not None:
                model.eval()
                with torch.no_grad():
                    val_loss = self._epoch(model, val_loader, criterion)
                entry["val_loss"] = val_loss
                if val_loss < best_loss:
                    best_loss, best_epoch = val_loss, epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history.append(entry)
            scheduler.step()
            if self.verbose:
                print(f"[{self._family} {self._task}] {entry}", flush=True)
            if (val_loader is not None and self.early_stopping_patience is not None
                    and epoch - best_epoch >= self.early_stopping_patience):
                break
        if best_state is not None:
            model.load_state_dict(best_state)
        return model, encoder, train_emb.shape[1], history, best_epoch, target_scaler

    def _epoch(self, model, loader, criterion, optimizer=None):
        total, count = 0.0, 0
        for images, tables, labels in loader:
            images, tables, labels = (v.to(self.device_, non_blocking=True) for v in (images, tables, labels))
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images, tables)
            if self._task == "regression":
                logits = logits.squeeze(-1)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss; check target scale, input data and learning rate")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total += loss.detach().item() * len(labels)
            count += len(labels)
        return total / count

    def _outputs(self, X_tabular, X_image=None):
        check_is_fitted(self, ["model_", "tabular_encoder_"])
        X_tabular, X_image = _pair(X_tabular, X_image)
        if X_tabular.shape[1] != self.n_features_in_:
            raise ValueError("Number of tabular features differs from training")
        emb = self.tabular_encoder_.transform(X_tabular)
        loader = self._loader(X_image, emb)
        self.model_.eval()
        output = []
        with torch.inference_mode():
            for images, tables in loader:
                logits = self.model_(images.to(self.device_), tables.to(self.device_))
                if self._task == "classification":
                    logits = torch.softmax(logits, dim=1)
                else:
                    logits = logits.squeeze(-1)
                output.append(logits.cpu().numpy())
        return np.concatenate(output, axis=0)

    def predict(self, X_tabular, X_image=None):
        output = self._outputs(X_tabular, X_image)
        if self._task == "classification":
            return self.classes_[output.argmax(axis=1)]
        scaler = getattr(self, "target_scaler_", None)
        if scaler is not None:
            # Undo the training-space transform in float64 and preserve (N,).
            output = scaler.inverse_transform(output.astype(np.float64).reshape(-1, 1)).ravel()
        return output

    def score(self, X_tabular, X_image=None, y=None, sample_weight=None):
        if y is None and isinstance(X_tabular, tuple) and len(X_tabular) == 2:
            y, X_image = X_image, None
        pred = self.predict(X_tabular, X_image)
        metric = accuracy_score if self._task == "classification" else r2_score
        return metric(y, pred, sample_weight=sample_weight)


class _Classifier(ClassifierMixin, _BaseMultimodal):
    _task = "classification"

    def predict_proba(self, X_tabular, X_image=None):
        """Softmax probabilities in classes_ order."""
        return self._outputs(X_tabular, X_image)

    # ClassifierMixin defines score(X, y); preserve paired signature.
    score = _BaseMultimodal.score


class _Regressor(RegressorMixin, _BaseMultimodal):
    _task = "regression"
    score = _BaseMultimodal.score


class TIMFClassifier(_Classifier):
    """TIMF classifier; full visual tuning by default, or frozen visual encoder."""
    _family = "timf"


class TIMFRegressor(_Regressor):
    """TIMF single-target regressor."""
    _family = "timf"


class TIAdapterClassifier(_Classifier):
    """TI-Adapter classifier; RCAdapter2 by default."""
    _family = "tiadapter"


class TIAdapterRegressor(_Regressor):
    """TI-Adapter single-target regressor; RCAdapter2 by default."""
    _family = "tiadapter"
