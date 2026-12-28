"""Offline tests use real torchvision networks and a clearly labeled fake TabPFN API."""
import sys
import types
from enum import Enum
import numpy as np
import pytest
import torch
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.exceptions import NotFittedError
from torchvision import models
from timf import (TIMFClassifier, TIMFRegressor, TIAdapterClassifier, TIAdapterRegressor,
                  TIMFNetwork, TIAdapterNetwork, aggregate_embeddings, TabularEncoder)
from timf.data import prepare_image, TrainingBatches
from timf.synthetic import make_synthetic
from timf.vision import AdaptedBlock, ConvAdapter, load_resnet


def setup_module():
    torch.set_num_threads(2)


@pytest.fixture
def fake_tabpfn(monkeypatch):
    """Mock official constructor/fit_transform/transform contract, not model behavior."""
    calls = []
    class Clf:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
        @classmethod
        def create_default_for_version(cls, version, **kwargs):
            return cls(version=version.value, **kwargs)
    class Reg(Clf):
        pass
    class Emb:
        def __init__(self, *, model, n_fold):
            self.model, self.n_fold = model, n_fold
            calls.append(("init", model, n_fold))
        def fit_transform(self, X, y):
            calls.append(("fit_transform", np.asarray(X).copy(), np.asarray(y).copy()))
            self.fitted = True
            return self._output(X)
        def transform(self, X):
            assert self.fitted
            calls.append(("transform", np.asarray(X).copy()))
            return self._output(X)
        def _output(self, X):
            return np.stack([np.asarray(X, dtype=np.float32) + i for i in range(self.model.kwargs["n_estimators"])])
    tab = types.ModuleType("tabpfn")
    tab.TabPFNClassifier, tab.TabPFNRegressor = Clf, Reg
    ext = types.ModuleType("tabpfn_extensions")
    sub = types.ModuleType("tabpfn_extensions.embedding")
    sub.TabPFNEmbedding = Emb
    class ModelVersion(str, Enum):
        V3 = "v3"
    const = types.ModuleType("tabpfn.constants")
    const.ModelVersion = ModelVersion
    monkeypatch.setitem(sys.modules, "tabpfn.constants", const)
    monkeypatch.setitem(sys.modules, "tabpfn", tab)
    monkeypatch.setitem(sys.modules, "tabpfn_extensions", ext)
    monkeypatch.setitem(sys.modules, "tabpfn_extensions.embedding", sub)
    return calls, Clf, Reg


def test_aggregation():
    e = np.arange(24).reshape(2, 3, 4)
    np.testing.assert_array_equal(aggregate_embeddings(e, "first"), e[0])
    np.testing.assert_array_equal(aggregate_embeddings(e, "mean"), e.mean(0))
    np.testing.assert_array_equal(aggregate_embeddings(e, "concat"), np.concatenate([e[0], e[1]], axis=1))
    assert aggregate_embeddings(e).dtype == np.float32


@pytest.mark.parametrize("method,folds,estimators,dim", [("vanilla", 0, 1, 4), ("robust", 10, 1, 4), ("concat", 10, 8, 32)])
def test_embedding_profiles(fake_tabpfn, method, folds, estimators, dim):
    calls, _, Reg = fake_tabpfn
    x = np.arange(48).reshape(12, 4)
    enc = TabularEncoder(task="regression", method=method, device="cpu", model_path="/tmp/model.ckpt",
                         categorical_features_indices=[0], tabpfn_kwargs={"ignore_pretraining_limits": True})
    assert enc.fit_transform(x, np.arange(12)).shape == (12, dim)
    assert enc.transform(x[:2]).shape == (2, dim)
    assert isinstance(calls[0][1], Reg)
    assert calls[0][1].kwargs["model_path"] == "/tmp/model.ckpt"
    assert calls[0][1].kwargs["n_estimators"] == estimators
    assert calls[0][1].kwargs["categorical_features_indices"] == [0]
    assert calls[0][2] == folds


@pytest.mark.parametrize("network", [TIMFNetwork, TIAdapterNetwork])
@pytest.mark.parametrize("fusion", ["cat", "sum", "max", "daft"])
def test_fusion_and_singleton(network, fusion):
    m = network(3, 12, fusion_mode=fusion, image_weights=None).eval()
    with torch.inference_mode():
        assert m(torch.randn(2, 3, 32, 32), torch.randn(2, 12)).shape == (2, 3)
        assert m(torch.randn(1, 3, 32, 32), torch.randn(1, 12)).shape == (1, 3)
    if network is TIAdapterNetwork:
        blocks = [b for b in m.modules() if isinstance(b, AdaptedBlock)]
        assert len(blocks) == 9
        assert all(not p.requires_grad for b in blocks for p in b.block.parameters())
        assert all(p.requires_grad for b in blocks for p in b.adapter.parameters())


def test_embedding_adapter_and_frozen_bn():
    m = TIAdapterNetwork(1, 8, finetune_strategy="embedding", image_weights=None, freeze_backbone_bn=True)
    m.train()
    assert not m.image_encoder.encoder.bn1.training
    assert not any(p.requires_grad for p in m.image_encoder.encoder.parameters())
    assert all(p.requires_grad for p in m.image_encoder.image_adapter.parameters())
    assert m(torch.rand(2, 3, 32, 32), torch.rand(2, 8)).shape == (2, 1)
    with pytest.raises(ValueError, match="spatial"):
        TIAdapterNetwork(1, 8, finetune_strategy="embedding", fusion_mode="daft", image_weights=None)


def test_local_resnet_checkpoint(tmp_path):
    original = models.resnet18(weights=None)
    path = tmp_path / "resnet18.pth"
    torch.save(original.state_dict(), path)
    loaded = load_resnet("resnet18", path)
    torch.testing.assert_close(loaded.conv1.weight, original.conv1.weight)


def test_data():
    x = np.zeros((32, 32, 3), dtype=np.uint8)
    assert prepare_image(x, (32, 32)).shape == (3, 32, 32)
    assert prepare_image(torch.zeros(3, 16, 16), (32, 32)).shape == (3, 32, 32)
    with pytest.raises(ValueError):
        prepare_image(np.full((32, 32, 3), 2.0), (32, 32))
    batches = list(TrainingBatches(9, 4, torch.Generator().manual_seed(1)))
    assert sorted(sum(batches, [])) == list(range(9))
    assert all(len(b) >= 2 for b in batches)


@pytest.mark.parametrize("estimator,fusion", [(TIMFClassifier, "sum"), (TIMFRegressor, "daft"),
                                            (TIAdapterClassifier, "cat"), (TIAdapterRegressor, "max")])
def test_fit_predict(fake_tabpfn, estimator, fusion):
    calls, Clf, Reg = fake_tabpfn
    x, im, labels, reg = make_synthetic(16, 32, 2)
    # Make string labels and explicitly held-out validation/test contexts.
    y = np.array(["class-a", "class-b"] * 8) if is_classifier(estimator()) else reg
    m = estimator(fusion=fusion, embedding_method="concat", n_estimators=2, n_fold=2,
                  image_weights=None, image_size=32, epochs=1, batch_size=4, device="cpu")
    assert clone(m).get_params() == m.get_params()
    with pytest.raises(NotFittedError):
        m.predict(x[12:], im[12:])
    assert m.fit(x[:10], im[:10], y[:10], validation_data=(x[10:12], im[10:12], y[10:12])) is m
    assert len(m.history_) == 1 and m.embedding_dim_ == 16
    assert len(m.predict(x[12:], im[12:])) == 4
    assert m.predict((x[12:13], im[12:13])).shape == (1,)
    assert np.isfinite(m.score((x[12:], im[12:]), y[12:]))
    assert isinstance(calls[0][1], Clf if is_classifier(m) else Reg)
    fit_calls = [c for c in calls if c[0] == "fit_transform"]
    assert len(fit_calls) == 1
    np.testing.assert_array_equal(fit_calls[0][1], x[:10])
    transforms = [c for c in calls if c[0] == "transform"]
    np.testing.assert_array_equal(transforms[0][1], x[10:12])
    if is_classifier(m):
        proba = m.predict_proba(x[12:], im[12:])
        assert proba.shape == (4, 2)
        np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-6)
        assert set(m.predict(x[12:], im[12:])).issubset(set(m.classes_))
    else:
        assert is_regressor(m)
        assert not hasattr(m, "predict_proba")


def test_version_and_mean(fake_tabpfn):
    calls, _, _ = fake_tabpfn
    x = np.arange(48).reshape(12, 4)
    enc = TabularEncoder(method="mean", model_version="v3", n_fold=2, n_estimators=3)
    out = enc.fit_transform(x, np.array([0, 1] * 6))
    np.testing.assert_allclose(out, x + 1)
    assert calls[0][1].kwargs["version"] == "v3"
    assert "model_path" not in calls[0][1].kwargs
    with pytest.raises(ValueError, match="either"):
        TabularEncoder(model_version="v3", model_path="local.ckpt").fit_transform(x, np.array([0, 1] * 6))


def test_cached_images_match_legacy_and_decode_once(tmp_path, monkeypatch):
    from PIL import Image
    from torchvision.transforms import functional as TF
    from timf.data import PairedDataset
    rng = np.random.default_rng(42)
    path = tmp_path / "large.png"
    Image.fromarray(rng.integers(0, 256, size=(128, 192, 3), dtype=np.uint8)).save(path)
    with Image.open(path) as im:
        expected = TF.to_tensor(TF.resize(im.convert("RGB"), [32, 32], antialias=True))
    original_open = Image.open
    opened = []
    def counted_open(*args, **kwargs):
        opened.append(args[0])
        return original_open(*args, **kwargs)
    monkeypatch.setattr(Image, "open", counted_open)
    ds = PairedDataset([path, path], np.zeros((2, 3)), (32, 32), [0, 1], cache_images=True)
    assert len(opened) == 2
    assert all(x.dtype == torch.uint8 for x in ds._cache)
    for _ in range(3):
        for i in range(2):
            torch.testing.assert_close(ds[i][0], expected, rtol=0, atol=0)
    assert len(opened) == 2
    uncached = PairedDataset([path], np.zeros((1, 3)), (32, 32))
    torch.testing.assert_close(uncached[0][0], expected, rtol=0, atol=0)
    assert len(opened) == 3


def test_float_cache_does_not_quantize_or_mutate():
    from timf.data import PairedDataset
    x = torch.rand(3, 35, 40)
    original = prepare_image(x, (32, 32))
    ds = PairedDataset([x], np.zeros((1, 2)), (32, 32), cache_images=True,
                       transform=lambda image: image.add_(0.1))
    assert ds._cache[0].dtype == torch.float32
    torch.testing.assert_close(ds[0][0], original + 0.1, rtol=0, atol=0)
    torch.testing.assert_close(ds[0][0], original + 0.1, rtol=0, atol=0)
    torch.testing.assert_close(ds._cache[0], original, rtol=0, atol=0)


def test_normalization_and_missing_paths(tmp_path):
    import pandas as pd
    from PIL import Image, UnidentifiedImageError
    from timf.data import PairedDataset, IMAGENET_MEAN, IMAGENET_STD
    x = torch.full((3, 32, 32), 0.5)
    expected = (x - torch.tensor(IMAGENET_MEAN)[:, None, None]) / torch.tensor(IMAGENET_STD)[:, None, None]
    torch.testing.assert_close(prepare_image(x, (32, 32), normalization="imagenet"), expected)
    torch.testing.assert_close(prepare_image(x, (32, 32)), x)
    absent = tmp_path / "missing.png"
    for missing in (absent, None, np.nan, pd.NA, ""):
        with pytest.raises(FileNotFoundError):
            prepare_image(missing, (32, 32))
        ds = PairedDataset([missing], np.zeros((1, 2)), (32, 32),
                           cache_images=True, missing_image="zeros")
        torch.testing.assert_close(ds[0][0], torch.zeros(3, 32, 32))
    # A black placeholder is normalized consistently, not a zero feature vector.
    torch.testing.assert_close(prepare_image(absent, (32, 32), missing_image="zeros",
                                             normalization="imagenet"),
                               prepare_image(torch.zeros_like(x), (32, 32), normalization="imagenet"))
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_text("not an image")
    with pytest.raises(UnidentifiedImageError):
        prepare_image(corrupt, (32, 32), missing_image="zeros")


@pytest.mark.parametrize("estimator", [TIAdapterClassifier, TIMFRegressor])
@pytest.mark.parametrize("refit", [False, True])
def test_validation_refit_and_early_stopping(fake_tabpfn, estimator, refit, monkeypatch):
    # Small network isolates the training-control tests; the full torchvision
    # architectures are exercised separately above.
    class Tiny(torch.nn.Module):
        def __init__(self, outputs, dim):
            super().__init__()
            self.head = torch.nn.Linear(dim + 3, outputs)
        def forward(self, images, tables):
            return self.head(torch.cat([images.mean(dim=(2, 3)), tables], dim=1))
    calls, _, _ = fake_tabpfn
    x, im, _, y_reg = make_synthetic(20, 32, 42)
    y = np.array([0, 1] * 10) if is_classifier(estimator()) else y_reg
    m = estimator(image_weights=None, image_size=32, n_fold=2, n_estimators=2,
                  epochs=5, early_stopping_patience=1, batch_size=4,
                  refit=refit, device="cpu")
    monkeypatch.setattr(m, "_build_network", lambda outputs, features: Tiny(outputs, features))
    original_epoch = m._epoch
    def epoch(model, loader, criterion, optimizer=None):
        if optimizer is None:
            return 1.0  # tie: epoch 1 remains best; stop after epoch 2
        return original_epoch(model, loader, criterion, optimizer)
    monkeypatch.setattr(m, "_epoch", epoch)
    m.fit(x[:16], im[:16], y[:16])
    assert m.best_epoch_ == 1 and len(m.history_) == 2
    fit_calls = [c for c in calls if c[0] == "fit_transform"]
    val_calls = [c for c in calls if c[0] == "transform"]
    assert len(fit_calls[0][1]) == 12
    assert len(val_calls[0][1]) == 4
    tr_rows = set(map(tuple, fit_calls[0][1]))
    va_rows = set(map(tuple, val_calls[0][1]))
    assert tr_rows.isdisjoint(va_rows)
    assert tr_rows | va_rows == set(map(tuple, x[:16]))
    assert m.refitted_ == refit
    assert m.n_context_samples_ == (16 if refit else 12)
    assert len(fit_calls) == (2 if refit else 1)
    assert len(m.refit_history_) == (1 if refit else 0)
    if refit:
        np.testing.assert_array_equal(fit_calls[1][1], x[:16])
    assert m.predict(x[16:], im[16:]).shape == (4,)
    if is_classifier(m):
        assert m.predict_proba(x[16:], im[16:]).shape == (4, 2)


def test_defaults_and_refit_validation_guard():
    m = TIAdapterClassifier()
    assert m.image_size == 256 and m.image_normalization == "imagenet"
    assert m.freeze_backbone_bn and m.target_normalization
    assert m.conv_adapter_init == "identity"
    assert m.cache_images and not m.refit and m.missing_image == "error"
    assert m.early_stopping_patience == 10
    assert clone(m).get_params() == m.get_params()
    x, im, y, _ = make_synthetic(12, 32)
    with pytest.raises(ValueError, match="internal validation"):
        TIAdapterClassifier(refit=True, validation_fraction=0).fit(x, im, y)
    with pytest.raises(ValueError, match="internal validation"):
        TIAdapterClassifier(refit=True).fit(x[:8], im[:8], y[:8],
                                           validation_data=(x[8:], im[8:], y[8:]))


def test_identity_conv_adapter_and_gradients():
    torch.manual_seed(7)
    x = torch.rand(3, 8, 8, 8)
    adapter = ConvAdapter(8, 4)
    for train in (True, False):
        adapter.train(train)
        torch.testing.assert_close(adapter(x), x, rtol=0, atol=0)
    adapter.train()
    opt = torch.optim.SGD(adapter.parameters(), lr=0.1)
    adapter(x).square().mean().backward()
    assert adapter.adapter[-1].weight.grad.abs().sum() > 0
    opt.step()
    opt.zero_grad()
    adapter(x).square().mean().backward()
    assert adapter.adapter[0].weight.grad.abs().sum() > 0
    assert all(p.requires_grad for p in adapter.parameters())
    legacy = ConvAdapter(8, 4, conv_adapter_init="random")
    torch.testing.assert_close(legacy.adapter[-1].weight, torch.ones(8))
    assert not torch.equal(legacy(x), x)
    with pytest.raises(ValueError, match="conv_adapter_init"):
        ConvAdapter(8, 4, conv_adapter_init="invalid")


def test_identity_network_and_backbone_bn_policy():
    torch.manual_seed(123)
    model = TIAdapterNetwork(1, 5, image_weights=None)
    assert not model.image_encoder.encoder.bn1.training
    model.train()
    enc = model.image_encoder.encoder
    blocks = [b for b in enc.modules() if isinstance(b, AdaptedBlock)]
    assert len(blocks) == 9
    adapter_bns = [m for b in blocks for m in b.adapter.modules()
                   if isinstance(m, torch.nn.BatchNorm2d)]
    backbone_bns = [m for m in enc.modules() if isinstance(m, torch.nn.BatchNorm2d)
                    and m not in adapter_bns]
    assert all(not bn.training for bn in backbone_bns)
    assert all(bn.training for bn in adapter_bns)
    assert all(not bn.weight.requires_grad for bn in backbone_bns)
    assert all(bn.weight.requires_grad for bn in adapter_bns)
    x = torch.rand(2, 3, 64, 64)
    before = [(bn.running_mean.clone(), bn.running_var.clone(), bn.num_batches_tracked.clone())
              for bn in backbone_bns]
    with torch.no_grad():
        model(x, torch.rand(2, 5))
    for bn, (mean, var, count) in zip(backbone_bns, before):
        torch.testing.assert_close(bn.running_mean, mean)
        torch.testing.assert_close(bn.running_var, var)
        torch.testing.assert_close(bn.num_batches_tracked, count)
    assert all(bn.num_batches_tracked.item() == 1 for bn in adapter_bns)
    model.eval().train()
    assert all(not bn.training for bn in backbone_bns)
    assert all(bn.training for bn in adapter_bns)
    # The option reaches each residual block, including legacy random init.
    legacy = TIAdapterNetwork(1, 5, image_weights=None, freeze_backbone_bn=False,
                              conv_adapter_init="random").train()
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in legacy.parameters())
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == sum(
        p.numel() for p in legacy.parameters() if p.requires_grad
    )
    assert legacy.image_encoder.encoder.bn1.training
    for block in legacy.image_encoder.encoder.modules():
        if isinstance(block, AdaptedBlock):
            assert torch.all(block.adapter.adapter[-1].weight == 1)
    # A fully fine-tuned backbone must not freeze BN even with the default flag.
    full = TIMFNetwork(1, 5, backbone="resnet18", image_weights=None).train()
    assert full.image_encoder.encoder.bn1.training
    assert full.image_encoder.encoder.bn1.weight.requires_grad
    frozen = TIMFNetwork(1, 5, backbone="resnet18", image_weights=None,
                         finetune_strategy="frozen").train()
    assert not frozen.image_encoder.encoder.bn1.training


@pytest.mark.parametrize("estimator", [TIMFRegressor, TIAdapterRegressor])
@pytest.mark.parametrize("refit", [False, True])
def test_target_scaling_phase_context_and_inverse(fake_tabpfn, estimator, refit, monkeypatch):
    from sklearn.preprocessing import StandardScaler
    calls, _, _ = fake_tabpfn
    x, im, _, _ = make_synthetic(20, 32, 42)
    # Large offset and variation: float32 conversion before scaling loses precision.
    y = 1e8 + np.arange(20, dtype=np.float64) * 1.25
    m = estimator(image_size=32, image_weights=None, n_fold=2, n_estimators=2,
                  epochs=2, batch_size=4, refit=refit, device="cpu")

    class ConstantHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor(0.0))
        def forward(self, images, tables):
            return self.value.expand(len(images), 1)

    monkeypatch.setattr(m, "_build_network", lambda outputs, features: ConstantHead())
    labels = []
    def capture_epoch(model, loader, criterion, optimizer=None):
        labels.append((optimizer is not None, loader.dataset.labels.cpu().numpy().copy()))
        if optimizer is not None:
            optimizer.step()  # no gradients: only satisfy the scheduler's step order
        return 1.0
    monkeypatch.setattr(m, "_epoch", capture_epoch)
    m.fit(x[:16], im[:16], y[:16])
    fits = [c for c in calls if c[0] == "fit_transform"]
    validation_x = next(c[1] for c in calls if c[0] == "transform")
    by_row = {tuple(row): label for row, label in zip(x, y)}
    train_raw = np.array([by_row[tuple(row)] for row in fits[0][1]])
    val_raw = np.array([by_row[tuple(row)] for row in validation_x])
    # Context must see raw targets; validation must share the train-only scaler.
    np.testing.assert_array_equal(fits[0][2], train_raw)
    selection_scaler = StandardScaler().fit(train_raw[:, None])
    np.testing.assert_allclose(labels[0][1], selection_scaler.transform(train_raw[:, None]).ravel(), rtol=1e-6)
    np.testing.assert_allclose(labels[1][1], selection_scaler.transform(val_raw[:, None]).ravel(), rtol=1e-6)
    assert labels[0][1].dtype == np.float32
    assert m.best_epoch_ == 1
    if refit:
        np.testing.assert_array_equal(fits[1][2], y[:16])
        expected = StandardScaler().fit(y[:16, None])
        np.testing.assert_allclose(labels[-1][1], expected.transform(y[:16, None]).ravel(), rtol=1e-6)
    else:
        expected = selection_scaler
    np.testing.assert_allclose(m.target_scaler_.mean_, expected.mean_)
    np.testing.assert_allclose(m.target_scaler_.scale_, expected.scale_)
    # Known normalized prediction mapped back into original units, including N=1.
    with torch.no_grad():
        m.model_.value.fill_(0.75)
    pred = m.predict(x[16:], im[16:])
    np.testing.assert_allclose(pred, expected.mean_[0] + 0.75 * expected.scale_[0], rtol=0, atol=1e-6)
    assert pred.shape == (4,) and pred.dtype == np.float64
    assert m.predict(x[16:17], im[16:17]).shape == (1,)


@pytest.mark.parametrize("normalize", [False, True])
def test_constant_target_and_legacy_mode(fake_tabpfn, normalize, monkeypatch):
    x, im, _, _ = make_synthetic(12, 32)
    y = np.full(12, 15000., dtype=np.float64)
    m = TIMFRegressor(image_weights=None, image_size=32, validation_fraction=0,
                      n_fold=2, n_estimators=1, epochs=1, batch_size=4,
                      image_normalization="none", freeze_backbone_bn=False,
                      conv_adapter_init="random", target_normalization=normalize, device="cpu")
    class ConstantHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor(0.0))
        def forward(self, images, tables):
            return self.value.expand(len(images), 1)
    monkeypatch.setattr(m, "_build_network", lambda outputs, features: ConstantHead())
    def check_epoch(model, loader, criterion, optimizer=None):
        np.testing.assert_array_equal(loader.dataset.labels.numpy(), 0. if normalize else 15000.)
        if optimizer is not None:
            optimizer.step()
        return 0.
    monkeypatch.setattr(m, "_epoch", check_epoch)
    m.fit(x[:10], im[:10], y[:10])
    np.testing.assert_array_equal(m.predict(x[10:], im[10:]), 15000. if normalize else 0.)
    if normalize:
        assert m.target_scaler_.scale_[0] == 1.
    else:
        assert m.target_scaler_ is None


def test_new_option_validation_and_classification_target_unchanged(fake_tabpfn, monkeypatch):
    calls, _, _ = fake_tabpfn
    x, im, _, _ = make_synthetic(12, 32)
    y = np.array([10, 20] * 6)
    for kwargs, name in [({"target_normalization": "yes"}, "target_normalization"),
                         ({"conv_adapter_init": "invalid"}, "conv_adapter_init")]:
        with pytest.raises(ValueError, match=name):
            TIAdapterClassifier(**kwargs).fit(x, im, y)
    m = TIAdapterClassifier(image_weights=None, image_size=32, validation_fraction=0,
                            n_fold=2, n_estimators=1, epochs=1, batch_size=4, device="cpu")
    m.fit(x[:10], im[:10], y[:10])
    np.testing.assert_array_equal(next(c[2] for c in calls if c[0] == "fit_transform"), [0, 1] * 5)
    assert m.target_scaler_ is None
    assert set(m.predict(x[10:], im[10:])).issubset({10, 20})
