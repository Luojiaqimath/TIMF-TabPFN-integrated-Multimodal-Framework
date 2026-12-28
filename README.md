# TIMF & TI-Adapter

A research-oriented Python package for **tabular–image multimodal learning** with frozen TabPFN embeddings and a ResNet image encoder. TIMF supports full visual fine-tuning or frozen visual representations. TI-Adapter supports modality-specific parameter-efficient adaptation.

> Version 0.1.4. See [CHANGELOG.md](CHANGELOG.md) and [VALIDATION.md](VALIDATION.md) for changes, verified tests, and remaining integration checks.

## Note on TabPFN weights and the published experiments

This implementation uses the current official TabPFN default checkpoint through `model_path="auto"` (TabPFN-3.5 as of December 6, 2026, with TabPFN 10.3.0). The original TI-Adapter experiments used TabPFN-v3. The current package retains the paper's ensemble-concatenation strategy, but uses the updated pretrained weights and official embedding API. Consequently, embedding dimensions, predictive performance and computational costs may differ from the reported results. This repository is an updated implementation rather than an exact reproduction of the original experimental pipeline. See the [official TabPFN releases](https://github.com/PriorLabs/TabPFN/releases) for model updates.

## Installation

Python 3.10+; Python 3.11 or 3.12 is recommended for a fresh research environment. For NVIDIA GPUs, install the appropriate CUDA-enabled PyTorch and matching torchvision using the [official PyTorch installer](https://pytorch.org/get-started/locally/) first. Then, from the extracted project root:

```bash
python -m pip install .
# or editable installation for development
python -m pip install -e '.[dev]'
```

The distribution name is `timf-tiadapter`, and the import name is `timf`. Once the corresponding release is available on PyPI, install it with `python -m pip install timf-tiadapter==0.1.4`. For benchmark reproducibility, use the pinned package release or Git commit and record the upstream checkpoint and dependency versions. The project targets `tabpfn>=10.3,<11` and `tabpfn-extensions>=0.6.3,<0.8`; the upstream source and release APIs were checked on 2026-12-06. See [TabPFN](https://github.com/PriorLabs/TabPFN) and [TabPFN embedding examples](https://github.com/PriorLabs/tabpfn-extensions/tree/main/examples/embedding). The local TabPFN implementation is required; the cloud client cannot return embeddings. Dependency resolution and real weight execution still need an online integration test.

## Quick start

```python
from timf import TIAdapterClassifier
from timf.synthetic import make_synthetic
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

X_tab, X_img, y, _ = make_synthetic(n_samples=120, image_size=64)
train, test = train_test_split(np.arange(len(y)), test_size=0.2,
                               stratify=y, random_state=42)
model = TIAdapterClassifier(
    fusion="cat",                 # cat/concat, sum, max, daft
    embedding_method="concat",  # 10-fold OOF, eight estimators
    device="auto",               # CUDA when available, otherwise CPU
    model_path="auto",           # current official TabPFN checkpoint
    image_weights="auto",        # torchvision pretrained weights
    image_size=64, epochs=3, batch_size=8,
)
model.fit(X_tab[train], X_img[train], y[train])
pred = model.predict(X_tab[test], X_img[test])
proba = model.predict_proba(X_tab[test], X_img[test])
print(accuracy_score(y[test], pred), proba.shape)
print(model.embedding_dim_, model.n_trainable_parameters_)
```

For a regression task:

```python
from timf import TIMFRegressor
from sklearn.metrics import mean_squared_error

X_tab, X_img, _, y_reg = make_synthetic(n_samples=120, image_size=64)
reg = TIMFRegressor(fusion="sum", embedding_method="robust",
                    device="auto", image_size=64, epochs=3, batch_size=8)
reg.fit(X_tab[:96], X_img[:96], y_reg[:96])
y_pred = reg.predict(X_tab[96:], X_img[96:])
print(mean_squared_error(y_reg[96:], y_pred))
```

Both demos use **independently generated tabular features and synthetic RGB images**; the target combines a tabular signal and an image signal (central square brightness), including their interaction. No real dataset is downloaded. The pretrained model weights are separate downloads. These small demos illustrate the interface; they are not performance benchmarks.

### Interactive Jupyter demo

Open [examples/synthetic_demo.ipynb](examples/synthetic_demo.ipynb) for synthetic data visualization, a paired train/test split, classification and regression, and editable model family, fusion, embedding and weight settings. No command-line arguments are needed.

From the repository root:

```bash
python -m pip install -e ".[notebook]"
jupyter lab examples/synthetic_demo.ipynb
```

Run the cells in order. The demo defaults to CUDA when available and uses the current official TabPFN weights. Choose `MODEL_VERSION="v3"` or `"v3.5"` for explicit version selection, or specify task-specific local checkpoint paths. Two folds, two estimators and three epochs keep the example smaller than the full research configuration. The notebook uses real pretrained models; first-run model access is required. CPU execution can be slow. Synthetic metrics are illustrative, not a reproduction of the paper.

## Estimators

| Class | Task | Default visual adaptation |
| --- | --- | --- |
| `TIMFClassifier` | Classification | Fully trainable ResNet |
| `TIMFRegressor` | Regression | Fully trainable ResNet |
| `TIAdapterClassifier` | Classification | RCAdapter2 (layers 3 and 4) |
| `TIAdapterRegressor` | Regression | RCAdapter2 (layers 3 and 4) |

All estimators implement:

- `fit(X_tabular, X_image, y, *, validation_data=None)` returning `self`.
- `predict(X_tabular, X_image)` returning shape `(N,)`.
- `predict_proba(X_tabular, X_image)` for classifiers, returning softmax probabilities in `classes_` order, shape `(N, C)`.
- `score(X_tabular, X_image, y)` (classification accuracy or regression R²).
- `get_params`, `set_params`, sklearn `clone`, and fitted attributes `model_`, `tabular_encoder_`, `embedding_dim_`, `history_`, `best_epoch_`, `refit_history_`, `refitted_`, `n_context_samples_`, `n_trainable_parameters_`, `n_parameters_`, `target_scaler_` (a fitted StandardScaler for normalized regression, otherwise None).

String or non-consecutive integer class labels are supported. Regression is single-target. You may also call `fit((X_tabular, X_image), y)`, `predict((X_tabular, X_image))`, or `score((X_tabular, X_image), y)`. This is a **sklearn-style two-input API**, not a claim of full compatibility with sklearn's single-matrix `Pipeline`, `GridSearchCV`, or estimator checks. For CV/HPO, split paired indices and instantiate/clone models explicitly.

### Inputs and validation

- Tabular: 2D NumPy array or pandas DataFrame, with rows in the same order as images and labels. TabPFN handles its supported missing values, categorical data, and preprocessing; `categorical_features_indices` is forwarded directly. Upstream OOF extraction may convert DataFrames to arrays; use stable categorical encodings and keep column order identical. No extra standardization is applied.
- Images: sequence of image paths, PIL images, NumPy `NHWC`/`NCHW` or torch `NCHW` tensors. RGB conversion and resize are applied; use `uint8` [0,255] or floating point [0,1]. Grayscale is expanded to RGB; alpha channels are discarded (PIL images use RGB conversion). By default, `image_normalization="imagenet"` applies the ImageNet channel mean/std expected by the pretrained ResNet, consistently on all splits (RGB means 0.485, 0.456, 0.406; standard deviations 0.229, 0.224, 0.225). The default square resize stays at 256; this is not the torchvision center-crop recipe. Set `image_normalization="none"` to reproduce the earlier Resize + ToTensor preprocessing or when supplying a custom normalization transform. Do not normalize twice. The optional `image_transform` receives resized CHW float tensors before normalization and is applied on access; stochastic transforms should not be used for validation/test. For ambiguous tiny array shapes, use PIL or CHW torch tensors.
- Targets: one-dimensional labels or continuous values. No test labels are accepted by `predict`. Regression defaults to `target_normalization=True`: a StandardScaler is fitted on the current neural training subset only, the same transform is applied to validation labels, and the network optimizes MSE in standardized units. TabPFN still receives targets in their original units. The fitted final scaler is available as `target_scaler_`; predictions are inverse-transformed to original units (shape (N,), float64 when scaled), so external metrics such as MSE and RMSE retain their ordinary units. Training/validation losses in `history_` are standardized MSE when scaling is on. The optional refit fits a fresh scaler on all supplied training rows and stores it with the final model; the selection history retains its own scale. Constant targets receive unit scale in StandardScaler (subject to upstream TabPFN accepting the task). Classification and class encoding are unchanged. Set `target_normalization=False` for v0.1.3 raw-target training.
- Internal validation: `validation_fraction=0.2` by default, stratified for classification. Use `validation_fraction=0` to train on all passed data for a fixed number of epochs, or supply `validation_data=(X_tab_val, X_img_val, y_val)`. With validation, the lowest validation-loss model is restored. The TabPFN context includes only the actual training split, not validation or test samples. Default `refit=False` restores the best validation checkpoint without refitting; both the neural network and final context use only the inner training subset. With internal validation and `refit=True`, the selected epoch count is used to train a new model on all supplied training rows, and TabPFN OOF embeddings and final context are recomputed from scratch. Held-out test rows are excluded. Explicit external validation cannot be used with `refit=True`; train on the intended rows with `validation_fraction=0, epochs=best_epoch_` if desired. The selected-phase and refit histories are tracked separately.

### Image caching and missing images

- `cache_images=True` (default) eagerly decodes and resizes each train/validation image once per training phase and caches the resized pixels in CPU RAM. The cache is not a feature cache: it does not cache ResNet activations, interfere with gradients, or freeze data augmentation. For prediction (one pass), images are loaded lazily. The cache is local to the fit/phase and is not serialized or persisted across folds.
- Path/PIL images use lossless RGB uint8 storage; e.g., 10,000 images at 256 × 256 require about 1.83 GiB for the pixel cache, plus Python/tensor overhead. Array/tensor inputs are cached in float32 to preserve the original interpolation values (up to 7.32 GiB for the same number of images). Set `cache_images=False` for low-memory runs. Multiple processes/workers can add memory overhead; start with `num_workers=0`. A refit builds a new cache for its training phase.
- `missing_image="error"` (default) raises on missing paths or missing values. If placeholder support is needed, `missing_image="zeros"` replaces a missing file, None, NaN, pandas.NA or empty string with a black RGB image before all transforms/normalization. It does not silently swallow corrupt files or permission errors. A placeholder is not an explicitly trained missing-modality mechanism.

## Three embedding extraction profiles

The implementation follows the new official `TabPFNEmbedding(model=..., n_fold=...)` API rather than the old `get_embeddings(train_x, train_y, test_x, data_source=...)` call. In all profiles, `fit_transform(X_train, y_train)` produces training embeddings; `transform(X_unseen)` uses the fitted final training-context model.

| `embedding_method` | Default `n_fold` | Default `n_estimators` | Ensemble aggregation | Description |
| --- | ---: | ---: | --- | --- |
| `vanilla` | 0 | 1 | `first` | Official single-context example |
| `robust` | 10 | 1 | `first` | Official cross-validated OOF example |
| `concat` | 10 | 8 | `concat` | Paper-style ensemble concatenation (default) |

Each setting can be overridden independently. For example, use `embedding_method="robust", n_estimators=8, embedding_aggregation="mean"`. `embedding_method="first"` and `"mean"` are convenience aliases for 10-fold, eight-member OOF extraction with the corresponding aggregation. The three aggregation operators are:

```python
from timf import aggregate_embeddings
# embeds.shape == (n_estimators, n_samples, embed_dim)
first = aggregate_embeddings(embeds, "first")   # embeds[0]
mean = aggregate_embeddings(embeds, "mean")     # embeds.mean(axis=0)
concat = aggregate_embeddings(embeds, "concat") # (N, E * D)
```

Concatenation transposes to sample-first before flattening (`embeds.transpose(1, 0, 2).reshape(N, -1)`); a direct reshape of the original array would mix samples. The embedding width is inferred from the actual checkpoint, not hard-coded to 512 or 4096. For the original TI-Adapter experiments, eight 512-dimensional TabPFN-v3 embeddings yielded 4096 tabular features. The current default checkpoint may return a different width; inspect `model.embedding_dim_` after fitting.

**Important:** `vanilla` does not exclude each training sample's own label from its context, so use `robust` or `concat` for a leakage-controlled training embedding protocol. OOF excludes each query row and its label from its fold's context. The current upstream classification implementation uses stratified folds, unlike some legacy versions; regression uses K-fold. The OOF and final-context representations can differ because their labeled contexts differ; this release retains the existing official protocol rather than introducing unvalidated context-ensemble inference. To compare aggregation alone, keep `n_fold=10`, `n_estimators=8` and vary `embedding_aggregation` among `first`, `mean` and `concat`. Choose `n_fold` appropriately for small/imbalanced data. The wrapper checks basic feasibility but does not silently reduce the requested fold count.

## Pretrained weights, GPU and original defaults

```python
# Automatically download current upstream default (TabPFN-3.5 as of 2026-12-06)
a = TIAdapterClassifier(model_path="auto", image_weights="auto", device="cuda")

# Use locally downloaded TabPFN-3.5 and ResNet weights
b = TIAdapterClassifier(
    model_path="/path/to/tabpfn-v3.5-20260909.safetensors",
    image_weights="/path/to/resnet50.pth", device="cuda", image_size=256,
)

# Further upstream TabPFN settings, only when needed
c = TIMFRegressor(tabpfn_kwargs={"ignore_pretraining_limits": False},
                  device="cuda:0", tabpfn_device="cpu")
```

- `model_path` is passed to the native classifier or regressor. `"auto"` delegates download/cache and checkpoint selection to TabPFN. Preserve the original checkpoint filename because upstream model-version inference may depend on it. `model_version` remains an optional override using upstream `create_default_for_version`; specify either an explicit path or a version, not both. For normal usage, leave `model_version=None` and `model_path="auto"`. The current TabPFN-3.5 checkpoint file is shared by classification and regression; see [official download instructions](https://github.com/PriorLabs/TabPFN#readme).
- TabPFN weight access may require accepting the relevant license and signing in (or setting `TABPFN_TOKEN` for authorized headless use); see [official instructions](https://github.com/PriorLabs/TabPFN#readme). This package does not bypass gating, change the cache or redistribute weights. Respect the upstream code and checkpoint licenses; the current TabPFN-3.5 weights are subject to a non-commercial license.
- `image_weights="auto"` uses torchvision's `IMAGENET1K_V2` for ResNet-50 as in the source; other ResNet variants without V2 use their default. A local path must contain a compatible complete torchvision ResNet state dict (including its original FC layer), or a dict with `state_dict`. `image_weights=None` is random initialization for tests. The original FC is replaced after loading. These arguments load **pretrained encoders**, not trained TI-Adapter/TIMF checkpoints. No trained multimodal model weights are bundled.
- `device="auto"` selects CUDA if available, otherwise CPU; explicit `cuda:0`, `cpu` are accepted. `tabpfn_device` overrides the TabPFN device only. All visual training and inference use `device`. If VRAM is limited, consider `tabpfn_device="cpu"`, a smaller batch size or image size. TabPFN context and fitted embedding extractor are retained for prediction; its GPU allocations may remain resident, unlike the paper's precomputed-embedding-only training measurements. No directly comparable GPU-memory benchmark is claimed here.
- The underlying ResNet architecture, original residual ConvAdapter (`3x3` dense conv, BN, ReLU, `1x1` conv, BN, residual add), embedding adapter (`Linear-ReLU-Linear`, zero-initialized up projection, residual scale 1), and fusion formulas are retained. **Do not confuse this supplied dense ConvAdapter with a depthwise adapter from other experiments.**

### Fusion and adaptation options

| Fusion | Operation |
| --- | --- |
| `cat` or `concat` | Concatenate image and tabular vectors; linear head |
| `sum` | Project image vector to tabular width; elementwise sum; linear head |
| `max` | Same projection; elementwise max; linear head |
| `daft` | Tabular-conditioned affine modulation of final image maps, original residual convolution and pooling head |

All four are available with TIMF's fully/frozen visual encoder and TI-Adapter's residual-block adapter. DAFT consumes spatial maps, so it is deliberately incompatible with TI-Adapter's embedding-only visual adapter (which operates after global pooling). A separate backbone formerly instantiated unnecessarily in the TIMF DAFT path was removed; a single encoder supplies the DAFT spatial map. Batch-size-one shape handling was corrected.

```python
# TIMF frozen reference (TabPFN still frozen)
frozen = TIMFClassifier(finetune_strategy="frozen")
# TI-Adapter embedding-level visual adaptation
embedding = TIAdapterClassifier(finetune_strategy="embedding", fusion="cat")
# RCAdapter1 / RCAdapter2 / RCAdapter3 / RCAdapter4
rc1 = TIAdapterClassifier(adapter_layers=("layer4",))
rc2 = TIAdapterClassifier(adapter_layers=("layer3", "layer4"))
rc3 = TIAdapterClassifier(adapter_layers=("layer2", "layer3", "layer4"))
rc4 = TIAdapterClassifier(adapter_layers=("layer1", "layer2", "layer3", "layer4"))
# Tabular-adapter ablation, with the same RCAdapter2 visual branch
no_tab_adapter = TIAdapterClassifier(tabular_adapter=False)
```

In `residual` mode, one adapter follows **each residual block** in the selected stages (nine blocks for RCAdapter2), not one adapter per stage. Original visual parameters are frozen for TI-Adapter; new adapter and fusion/prediction parameters are trainable. For frozen backbones, `freeze_backbone_bn=True` (new default) keeps pretrained BatchNorm running statistics fixed while training adapter/fusion BatchNorm normally. Fully fine-tuned TIMF still updates its pretrained BatchNorm statistics regardless of this flag. Set `False` for the previous training-mode buffer updates. In residual TI-Adapter, `conv_adapter_init="identity"` (new default) sets the final adapter BatchNorm weight and bias to zero, so each adapter initially returns its input unchanged. Convolutional weights keep their normal initialization and the adapter BatchNorm is trainable; both the structure and number of parameters are unchanged. Set `conv_adapter_init="random"` for the v0.1.3 initialization. The original training helper was not supplied, so the exact original BN policy cannot be confirmed.

### Training defaults

| Parameter | Default | Rationale |
| --- | --- | --- |
| `backbone` | `resnet50` | Original source |
| `adapter_hidden_channels` | 16 | Original source for tabular/visual adapters |
| `image_size` | 256 | TI-Adapter paper setup; set 224 for v0.1.2 behavior |
| `image_normalization` | `imagenet` | ImageNet-pretrained encoder normalization; `none` for legacy behavior |
| `freeze_backbone_bn` | `True` | Freeze pretrained BN buffers only when backbone is frozen |
| `conv_adapter_init` | `identity` | Zero final adapter BN affine parameters; `random` for legacy init |
| `target_normalization` | `True` | Regression-only, train-fitted scaling; inverse-transform predictions |
| `cache_images` | `True` | Cache resized training/validation pixels in CPU RAM |
| `missing_image` | `error` | Optional `zeros` black placeholder |
| `learning_rate` | 0.001 | Original AdamW LR |
| `weight_decay` | 0.01 | PyTorch AdamW default |
| `epochs` | 100 | Maximum epochs (or fixed budget without validation) |
| `early_stopping_patience` | 10 | Stop after 10 epochs without a validation-loss improvement; `None` disables |
| `scheduler_step_size` / `scheduler_gamma` | 20 / 0.9 | Original StepLR |
| `batch_size` | 32 | Configurable replacement for missing adaptive batch helper |
| `random_state` | 42 | Explicit seed for split, PyTorch and TabPFN; configurable |
| `num_workers` | 0 | Portable default; increase on Linux as needed |
| `validation_fraction` | 0.2 | Internal validation for checkpoint selection |
| `refit` | `False` | Lower-cost default; use `True` for full training-fold refit |

The original classification script specified cross-entropy, AdamW and StepLR; the original regressor and `train_model` were not supplied. The wrapper completes regression using a single linear output and MSE, and selects checkpoints by validation loss. This is a new documented training implementation, not an assertion that it reproduces the missing original helper. Small final training batches are merged rather than dropping a singleton; this avoids BatchNorm errors and retains rows. No RCLoRA implementation is included in this version because it was absent from the supplied source and not requested.

## Reproducing v0.1.3 behavior

The v0.1.4 defaults change training and input preprocessing, not the model architecture or TabPFN OOF protocol. Results should not be mixed with v0.1.3 leaderboard results. To use the previous behavior, pass these options to any estimator (individually or together):

```python
legacy_options = dict(
    image_normalization="none",
    freeze_backbone_bn=False,
    conv_adapter_init="random",
    target_normalization=False,
    validation_fraction=0.2,
    refit=False,
)
model = TIAdapterClassifier(**legacy_options, model_version="v3.5")
```

Pin the original upstream dependencies/checkpoints, splits, random seeds and other hyperparameters for reproducible comparisons. The new options are independent so controlled ablations remain possible. No real benchmark improvement is asserted without a rerun.

## Recommended MulTaBench configuration

Start with **TI-Adapter (RCAdapter2)** rather than benchmarking both variants at once. Both support binary/multiclass classification and single-target regression on aligned tabular and raw image inputs. They are predictive models, not precomputed-image encoders. Use the official benchmark split, passing only the training fold to `fit`; the package handles its internal validation. For a full-data benchmark comparison, explicitly use `refit=True` as below; the second training phase and repeated OOF extraction add time. If compute is constrained, start with `refit=False` and compare one setting at a time. Keep the test fold exclusively for `predict` / `predict_proba`.

```python
from timf import TIAdapterClassifier, TIAdapterRegressor

# Select the class according to the dataset task.
model = TIAdapterClassifier(
    fusion="cat",
    finetune_strategy="residual",
    adapter_layers=("layer3", "layer4"),  # RCAdapter2: nine residual blocks
    adapter_hidden_channels=16,
    tabular_adapter=True,
    embedding_method="concat", n_fold=10, n_estimators=8,
    model_version="v3.5",  # explicit checkpoint family; pin resolved deps/checkpoint
    image_weights="auto",  # torchvision ResNet-50 IMAGENET1K_V2
    image_size=256, image_normalization="imagenet",
    freeze_backbone_bn=True, conv_adapter_init="identity",
    target_normalization=True,
    cache_images=True, missing_image="error",
    epochs=100, early_stopping_patience=10,
    validation_fraction=0.2, refit=True,  # full outer training fold after epoch selection
    batch_size=32, device="cuda", random_state=42,
)
# model.fit(X_tabular_train, image_paths_train, y_train)
# probabilities = model.predict_proba(X_tabular_test, image_paths_test)
# regression: use TIAdapterRegressor(...), then predict(...)
```

TIMF can be added later using `TIMFClassifier` / `TIMFRegressor` with `fusion="cat"` and `finetune_strategy="fully"` (no tabular adapter). Use the same evaluation settings for both. Follow the benchmark's seed policy and explicitly pin dependency versions and weights. `model_version="v3.5"` is shown to avoid silently changing the checkpoint family with future upstream defaults, rather than claiming the configuration reproduces the paper's TabPFN-v3 results. TabPFN and image-data processing costs must be included when evaluating total fit/predict efficiency. The cache reduces repeated I/O and resizing, not the OOF embedding cost or the visual training FLOPs. Cache speedup has not been measured on MulTaBench. 

## Development and publication

```bash
# Offline unit/CPU smoke tests (no pretrained weights required)
python -m pytest -q -m 'not integration'

# Real TabPFN tests (requires dependencies, licensed checkpoint access and RAM/VRAM)
TIMF_REAL_TEST=1 TIMF_TEST_DEVICE=cuda python -m pytest -q -m integration
# Optional: set TIMF_CLF_PATH and TIMF_REG_PATH to local TabPFN checkpoints.

# Build distributions for installation or eventual PyPI publication
python -m build
python -m twine check dist/*
```

The GitHub Actions workflow runs offline CPU tests and builds the distribution. The package source is MIT-licensed (see [LICENSE](LICENSE)); pretrained weights, dependencies and datasets are separately distributed under their respective terms. GitHub-ready does not mean the repository has been pushed or the package published. To publish the source to an existing repository, copy the contents of this source directory into a fresh clone, preserve any existing tutorials and repository-specific metadata, review the changes, then commit and push. For a new repository, after creating it on GitHub:

```bash
git init
git add .
git commit -m "Initial TIMF and TI-Adapter package"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

### Source tree

```text
src/timf/
    __init__.py       # Public API
    estimators.py     # sklearn-style fit/predict + optimization
    embedding.py      # Native TabPFN embedding API and aggregation
    vision.py         # ResNet, embedding and residual-block adapters
    fusion.py         # Cat, Sum, Max, DAFT
    models.py         # TIMF/TIAdapter PyTorch networks
    data.py           # Image preprocessing, CPU cache and aligned datasets
    synthetic.py      # Paired synthetic dataset
examples/
    synthetic_demo.ipynb
tests/               # Offline and opt-in real integration tests
```

See [CHANGELOG.md](CHANGELOG.md) and [VALIDATION.md](VALIDATION.md) for specific changes and test status.
