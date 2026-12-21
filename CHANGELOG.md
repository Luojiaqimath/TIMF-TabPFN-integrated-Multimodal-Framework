# Changelog

## 0.1.3

- Publishable source layout and MIT license for the package code; upstream weights retain their own terms.
- Default image size is now 256 (TI-Adapter paper setting); pass `image_size=224` for the previous default.
- Added optional ImageNet normalization (default: none), per-training-phase CPU image cache (default: on), and opt-in black placeholders for missing images (default: explicit error). Cached path/PIL pixels are stored as uint8 and converted to float on access.
- Preserved validation/no-refit protocol by default. Optional `refit=True` recomputes OOF embeddings and trains a fresh network on all input training rows for the selected epoch count.
- Added validation early stopping with patience 10 to match the TI-Adapter paper. Set `early_stopping_patience=None` to restore the prior fixed training budget.
- Added regression tests for caching, preprocessing, missing paths, early stopping and context handling. Model architectures, fusion operators and default TabPFN OOF/ensemble configuration are unchanged.

## 0.1.2

- Replaced the CLI synthetic demo with one Jupyter notebook covering both tasks and model families. Added notebook installation extras and updated the README. Estimator defaults and algorithms remain unchanged.

## 0.1.1

- Clarified that the current official TabPFN default checkpoint (TabPFN-3.5 at release) is used rather than the original TI-Adapter experiment checkpoint (TabPFN-v3). Updated README examples and local checkpoint instructions.
- No changes to estimator defaults, model architectures, embedding extraction, fusion or training algorithms. The existing `model_version` override remains available.

## 0.1.0

Initial refactor of the user-supplied `TIMF(3).zip` (five Python source files).

- Reorganized into an installable src-layout Python package, with four estimators, paired dataset handling and classification/regression loops.
- Preserved ResNet-50 pretrained V2, original dense residual ConvAdapter, ReLU embedding adapter, Cat/Sum/Max and DAFT operations. Enabled TI-Adapter fusion selection, which was ignored by the source TIAdapterNetwork. Removed the unused duplicate DAFT backbone and fixed singleton squeeze errors.
- Replaced unfinished legacy embedding code with official `TabPFNEmbedding` fit_transform/transform. Added vanilla, robust and paper-style concat profiles, plus independent first/mean/concat aggregation.
- Added explicit device and pretrained weight settings, upstream version selection, and validation split before embedding extraction.
- Retained specified AdamW/StepLR/epoch defaults. Added a configurable batch size, seed, validation-loss checkpoint policy and single-target regression because the original dataset and training helpers and regression methods were missing.
- Added synthetic paired-data demo, CPU tests with mocked TabPFN, opt-in actual TabPFN integration tests, packaging and CI.
- Limitations: no trained checkpoints, RCLoRA, or direct external architecture benchmarks; no real GPU/TabPFN run was possible in the refactor environment. DAFT requires maps, so embedding-only visual adaptation is not offered with DAFT.
