"""Paired datasets, deterministic image preparation and optional CPU caching."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from pandas import NA
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import functional as TF


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _missing_image(image):
    # Do not evaluate isna on an image array/tensor.
    if image is None:
        return True
    if isinstance(image, (float, np.floating)):
        return bool(np.isnan(image))
    # pandas.NA can occur in a nullable path column.
    if image is NA:
        return True
    return isinstance(image, str) and not image.strip()


def _placeholder(image_size, missing_image):
    if missing_image == "zeros":
        return torch.zeros((3, *image_size), dtype=torch.uint8)
    raise FileNotFoundError("Missing image; set missing_image='zeros' to use a black placeholder")


def _resize_image(image, image_size, missing_image):
    """PIL/path images are cached losslessly as uint8; array/tensor inputs as float32."""
    if _missing_image(image):
        return _placeholder(image_size, missing_image)
    if isinstance(image, (str, Path)):
        try:
            with Image.open(image) as f:
                return _resize_image(f, image_size, missing_image)
        except FileNotFoundError:
            if missing_image == "error":
                raise
            return _placeholder(image_size, missing_image)
    if isinstance(image, Image.Image):
        return TF.pil_to_tensor(TF.resize(image.convert("RGB"), list(image_size), antialias=True))
    return _resize_array(image, image_size)


def _resize_array(image, image_size):
    is_tensor = isinstance(image, torch.Tensor)
    x = image.detach().cpu() if is_tensor else torch.as_tensor(np.array(image, copy=True))
    if x.ndim == 2:
        x = x.unsqueeze(0)
    elif x.ndim == 3:
        if is_tensor and x.shape[0] in (1, 3, 4):
            pass
        elif x.shape[-1] in (1, 3, 4):
            x = x.permute(2, 0, 1)
        elif x.shape[0] not in (1, 3, 4):
            raise ValueError("Image must have 1, 3, or 4 channels")
    else:
        raise ValueError(f"Expected a single HW, HWC or CHW image; got {tuple(x.shape)}")
    if x.shape[0] == 1:
        x = x.expand(3, -1, -1)
    elif x.shape[0] == 4:
        x = x[:3]
    if x.dtype == torch.uint8:
        x = x.float().div(255)
    elif x.is_floating_point():
        x = x.float()
        if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("Float images must be finite with values in [0,1]")
    else:
        raise TypeError("Use uint8 images or floating point images in [0,1]")
    return TF.resize(x, list(image_size), antialias=True).contiguous()


def _float_image(image):
    return image.float().div(255) if image.dtype == torch.uint8 else image


def prepare_image(image, image_size, *, normalization="none", missing_image="error"):
    """Return resized RGB CHW float image; optional ImageNet normalization.

    Missing paths/None/NaN can explicitly be replaced by a black image. Corrupt
    images, invalid inputs and permission errors are not silently swallowed.
    """
    if missing_image not in ("error", "zeros"):
        raise ValueError("missing_image must be 'error' or 'zeros'")
    x = _float_image(_resize_image(image, image_size, missing_image))
    return normalize_image(x, normalization)


def normalize_image(image, normalization):
    if normalization == "none":
        return image
    if normalization == "imagenet":
        return TF.normalize(image, IMAGENET_MEAN, IMAGENET_STD)
    raise ValueError("image_normalization must be 'none' or 'imagenet'")


def take_rows(x, indices):
    if hasattr(x, "iloc"):
        return x.iloc[indices]
    if isinstance(x, (np.ndarray, torch.Tensor)):
        return x[indices]
    return [x[int(i)] for i in indices]


class PairedDataset(Dataset):
    def __init__(self, images, embeddings, image_size, labels=None, transform=None,
                 *, cache_images=False, normalization="none", missing_image="error"):
        self.images = images
        self.embeddings = torch.from_numpy(np.ascontiguousarray(embeddings, dtype=np.float32))
        self.labels = None if labels is None else torch.as_tensor(labels)
        self.image_size = image_size
        self.transform = transform
        self.normalization = normalization
        self.missing_image = missing_image
        if len(images) != len(embeddings) or (labels is not None and len(labels) != len(images)):
            raise ValueError("Images, tabular rows and labels must align")
        # Eager per-dataset CPU cache (one decode/resize per row per training
        # phase). Do not cache user transforms or augmented/normalized tensors.
        self._cache = None
        if cache_images:
            self._cache = [self._prepare(i) for i in range(len(self))]

    def _prepare(self, i):
        image = self.images.iloc[i] if hasattr(self.images, "iloc") else self.images[i]
        return _resize_image(image, self.image_size, self.missing_image)

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, i):
        raw = self._cache[i] if self._cache is not None else self._prepare(i)
        image = _float_image(raw)
        # Float array caches may otherwise be mutated by in-place custom transforms.
        if self.transform is not None:
            image = self.transform(image.clone() if self._cache is not None and raw.is_floating_point() else image)
        image = normalize_image(image, self.normalization)
        pair = (image, self.embeddings[i])
        return pair if self.labels is None else (*pair, self.labels[i])


class TrainingBatches(Sampler):
    """Shuffle every epoch; merge a final singleton with the preceding batch.

    This prevents singleton BatchNorm failures without dropping a training row.
    """
    def __init__(self, n, batch_size, generator):
        self.n = n
        self.batch_size = batch_size
        self.generator = generator
        if n < 2 or batch_size < 2:
            raise ValueError("Training requires at least two samples and batch_size >= 2")

    def __iter__(self):
        idx = torch.randperm(self.n, generator=self.generator).tolist()
        batches = [idx[i:i + self.batch_size] for i in range(0, self.n, self.batch_size)]
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2].extend(batches.pop())
        yield from batches

    def __len__(self):
        q, r = divmod(self.n, self.batch_size)
        return q + int(r > 0 and (r != 1 or q == 0))
