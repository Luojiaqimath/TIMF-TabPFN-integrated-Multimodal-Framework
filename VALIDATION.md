# Validation report

The original archive contained `ImagingModel.py`, `MultiModal.py`, `fusionmethod.py`, and incomplete `tiadapter.py` / `timf.py`. It did not include the referenced dataset, training, metrics or utility modules; regression classes were empty. Therefore the completed estimator and training layer is new, while the supplied core architecture and its settings were preserved wherever possible.

Official sources reviewed on 2026-12-06:

- https://github.com/PriorLabs/tabpfn-extensions/tree/main/examples/embedding
- https://github.com/PriorLabs/tabpfn-extensions/blob/main/examples/embedding/get_embeddings.py
- https://github.com/PriorLabs/tabpfn-extensions/blob/main/src/tabpfn_extensions/embedding/tabpfn_embedding.py
- https://github.com/PriorLabs/TabPFN (latest release 10.3.0; default weights TabPFN-3.5)
- https://pypi.org/project/tabpfn-extensions/ (released version 0.6.3 with the new embedding interface)

Environment: Python 3.13.5, PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu, NumPy 2.3.5, scikit-learn 1.8.0. CUDA unavailable. Neither TabPFN nor tabpfn-extensions is installed in this environment. The configured pip index did not provide the TabPFN extension, and model checkpoint access was not available.

Verified offline: actual torchvision ResNet networks; all four fusion modes in both networks; singleton inference; local ResNet weights; freeze flags and nine RCAdapter2 blocks; embedding aggregation alignment and wrapper arguments; synthetic classification/regression fit/predict/score with all four estimators; validation context isolation at wrapper API level; sklearn clone; synthetic image preparation. Offline tests mock the TabPFN constructor and embedding API, not its model inference. No performance figures from those tests represent actual TabPFN performance.

Not verified: complete dependency installation from public PyPI, real TabPFN embeddings/weight downloading, model-license flow, actual CUDA execution, reproducibility of paper results, or full sklearn estimator compliance. The real-weight demo and opt-in integration tests are provided for the user's environment. No source publication or PyPI upload has been performed.

Final build checks: 20 offline tests passed; 2 real-weight tests were skipped by design. The wheel was built successfully and installed into a separate temporary target with pip install --no-index --no-deps --target. All 20 offline tests passed against the installed package. The synthetic demo CLI help was exercised. Full online dependency resolution and actual TabPFN inference remain unverified.

Version 0.1.1 is a documentation-focused update. The algorithm and default checkpoint-selection code are unchanged; the v0.1.0 test results above remain historical. The TabPFN-3.5 default and local checkpoint filename were rechecked against the upstream documentation on 2026-12-06. Real checkpoint execution and CUDA remain unverified.

Version 0.1.2 replaces the CLI demo with `examples/synthetic_demo.ipynb`. Notebook schema validation passed, and all code cells executed in IPython on CPU using the existing mock TabPFN API, randomly initialized real ResNet networks, 32 synthetic samples, 32-pixel images and one epoch (temporary smoke-test overrides, not shipped defaults). The 20 offline unit tests passed again; two real-model integration tests were deselected. The updated wheel built successfully. Real pretrained TabPFN, ResNet weight downloading and CUDA notebook execution remain unverified. Notebook outputs are intentionally cleared so mock metrics cannot be mistaken for real-model results.

## Version 0.1.3 (2026-12-21)

The source was revised in response to the MulTaBench integration feedback. No changes were made to the vision architecture, feature fusion, conv-adapter placement, or TabPFN embedding implementation.

Local CPU environment: Python 3.12.16, PyTorch 2.5.1+cpu, torchvision 0.20.1+cpu, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0. Ran `python -m pytest -q -m 'not integration'`: **28 passed, 2 deselected** (one unrelated pytest-plugin deprecation warning). This includes the previous architecture and estimator tests plus eight new cases that cover:

- Exact equality with the prior Resize + ToTensor preprocessing for cached path/PIL images; repeated dataset access does not decode again.
- Float image cache preservation and isolation from in-place transforms.
- ImageNet channel normalization, missing paths/values and black placeholders, and propagating corrupt-image errors.
- Internal validation, early stopping, and optional fresh refit, for classification and regression: selection context excludes validation rows, refit context includes only the input training fold, and test rows are used only for prediction.
- Default settings, sklearn cloning and external-validation refit guards.

The tests use real PyTorch/torchvision; the TabPFN embedding interface is mocked, and the new refit/control tests also use a small neural network to isolate training logic. The two integration tests were deselected because real licensed TabPFN weights and CUDA hardware were not available. No actual MulTaBench timing, accuracy, or memory improvement is claimed. Image caching trades repeated decode/resize work for host RAM; its peak RAM and wall-clock impact should be measured in the benchmark environment. The new validation stopping criterion is enabled by default; the original package's fixed-epoch training behavior can be restored with `early_stopping_patience=None`.

Release checks: built both the wheel and source distribution successfully; `twine check --strict` passed on both using Twine 7.0.0. Verified wheel metadata: Name=timf-tiadapter, Version=0.1.3, Metadata-Version=2.4, License-Expression=MIT, License-File=LICENSE. Installed the wheel with `pip install --no-index --no-deps --target` into a fresh target and reran the offline tests against the installed module (confirmed import location): **28 passed, 2 deselected**. No external publication has been performed.

## Version 0.1.4 (2026-12-28)

The source was checked byte-for-byte against the supplied v0.1.3 wheel before making changes. This version keeps the same TabPFN embedding extractor, 10-fold/eight-estimator default, residual-block placements, fusion operators and parameter counts. It changes the default image normalization, BN policy for frozen backbones, ConvAdapter initialization, and regression target processing. The default remains no refit; explicit refit is documented as the full-training-fold benchmark option.

CPU tests use real torchvision ResNet networks and a mock of the TabPFN embedding interface. The offline suite reports **37 passed, 2 deselected**. New tests cover:
- Identity ConvAdapter output in train/eval modes, subsequent gradient flow, legacy random initialization, and unchanged parameter counts.
- Frozen original ResNet BatchNorm running mean/variance/counter, trainable new adapter BatchNorm, repeated train/eval transitions, and fully fine-tuned TIMF retaining training-mode BN.
- Both regressor families with and without refit: original-scale labels in the TabPFN context, strictly training-phase-only target scaling, validation on the same scale, a freshly fitted full-training scaler on refit, and single/batched predictions inverse-transformed into original units. The tests also check float32 neural targets, large-offset regression values, constant-target scaler handling, disabled scaling, and unmodified class labels.
- Existing fusion, image normalization, input alignment, early-stopping, and sklearn clone tests continue to pass.

The regression tests for preprocessing and refit use an isolated small head and mocked TabPFN where appropriate; the other fit/predict smoke tests run real ResNet training with mock TabPFN. No real TabPFN checkpoint, GPU or MulTaBench dataset training was performed. The changes are intended to improve training stability, not a demonstrated benchmark gain. OOF context discrepancy and probability calibration remain separate empirical questions.

Release verification: Python 3.12.16, PyTorch 2.5.1+cpu, torchvision 0.20.1+cpu, pandas 2.2.3, NumPy 2.3.5 and scikit-learn 1.8.0. Built the wheel and sdist, verified distribution metadata (Name=timf-tiadapter, Version=0.1.4, Metadata-Version=2.4, SPDX MIT), and passed Twine 7.0.0 strict checks. Installed the wheel in an independent target using pip with no dependencies or network; reran the offline tests against that installation: **37 passed, 2 deselected**, with one unrelated pytest-plugin deprecation warning. The synthetic notebook passed nbformat schema validation and its Python cells compile; no new real-weight notebook run was performed. No external publication or GitHub update was performed.
