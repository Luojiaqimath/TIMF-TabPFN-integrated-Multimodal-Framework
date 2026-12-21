"""Small paired synthetic dataset for demonstrations (not a benchmark)."""
import numpy as np


def make_synthetic(n_samples=120, image_size=64, random_state=42):
    """Both modalities and targets are synthetic; both signals affect the target.

    Returns (tabular, images_uint8_NHWC, class_labels, regression_targets).
    The image signal controls the brightness of a central colored square;
    the tabular signal depends on independent numerical attributes.
    """
    if n_samples < 4 or image_size < 16:
        raise ValueError("Require n_samples >= 4 and image_size >= 16")
    rng = np.random.default_rng(random_state)
    tab = rng.normal(size=(n_samples, 8)).astype(np.float32)
    image_signal = rng.uniform(-1, 1, size=n_samples)
    images = rng.normal(0.15, 0.045, (n_samples, image_size, image_size, 3))
    lo, hi = image_size // 4, 3 * image_size // 4
    images[:, lo:hi, lo:hi, 0] = 0.5 + 0.4 * image_signal[:, None, None]
    images[:, lo:hi, lo:hi, 1] = 0.25
    images = np.uint8(np.clip(images, 0, 1) * 255)
    target = (0.85 * tab[:, 0] - 0.5 * tab[:, 1] + 1.6 * image_signal
              + 0.4 * tab[:, 2] * image_signal + rng.normal(0, 0.05, n_samples))
    labels = (target > 0).astype(np.int64)
    return tab, images, labels, target.astype(np.float32)
