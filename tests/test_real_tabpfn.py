"""Opt-in integration tests; downloads/loads real licensed TabPFN model weights."""
import os
import numpy as np
import pytest
import torch
from timf import TIAdapterClassifier, TIMFRegressor
from timf.synthetic import make_synthetic

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(os.getenv("TIMF_REAL_TEST") != "1", reason="Set TIMF_REAL_TEST=1 with licensed TabPFN weights")]


@pytest.mark.parametrize("estimator", [TIAdapterClassifier, TIMFRegressor])
def test_real_embedding_training(estimator):
    pytest.importorskip("tabpfn")
    pytest.importorskip("tabpfn_extensions.embedding")
    x, im, cls, reg = make_synthetic(40, 32, 42)
    is_cls = estimator is TIAdapterClassifier
    y = cls if is_cls else reg
    model_path = os.getenv("TIMF_CLF_PATH" if is_cls else "TIMF_REG_PATH", "auto")
    m = estimator(embedding_method="concat", n_fold=2, n_estimators=2, epochs=1,
                  image_size=32, image_weights=None, batch_size=8,
                  model_path=model_path, device=os.getenv("TIMF_TEST_DEVICE", "auto"), validation_fraction=0)
    m.fit(x[:32], im[:32], y[:32])
    pred = m.predict(x[32:], im[32:])
    assert pred.shape == (8,)
    assert np.isfinite(pred).all()
    if is_cls:
        np.testing.assert_allclose(m.predict_proba(x[32:], im[32:]).sum(1), 1, atol=1e-6)
