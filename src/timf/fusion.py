"""Original Cat/Sum/Max/DAFT fusion operations and linear prediction heads."""
import torch
from torch import nn
from torch.nn import functional as F


class DAFTBlock(nn.Module):
    def __init__(self, image_dim, tabular_dim, r=7):
        super().__init__()
        h1 = image_dim + tabular_dim
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.multimodal_projection = nn.Sequential(nn.Linear(h1, max(1, h1 // r)), nn.ReLU(inplace=True), nn.Linear(max(1, h1 // r), 2 * image_dim))

    def forward(self, image_map, tabular):
        pooled = self.global_pool(image_map).flatten(1)
        scale, shift = self.multimodal_projection(torch.cat((pooled, tabular), dim=1)).chunk(2, dim=1)
        return scale[:, :, None, None] * image_map + shift[:, :, None, None]


class DAFT(nn.Module):
    """Original DAFT head, using the shared backbone's spatial features."""
    def __init__(self, img_dim, tabular_dim, num_outputs):
        super().__init__()
        self.daft = DAFTBlock(img_dim, tabular_dim)
        c = img_dim // 4
        self.conv = nn.Sequential(nn.Conv2d(img_dim, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                                  nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                                  nn.Conv2d(c, img_dim, 1, bias=False), nn.BatchNorm2d(img_dim))
        self.act = nn.ReLU(inplace=True)
        self.head = nn.Linear(img_dim, num_outputs)

    def forward(self, image_map, tabular):
        x = self.act(self.conv(self.daft(image_map, tabular)) + image_map)
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


class VectorFusion(nn.Module):
    def __init__(self, image_dim, tabular_dim, num_outputs, mode="cat"):
        super().__init__()
        self.mode = mode
        if mode == "cat":
            self.head = nn.Linear(image_dim + tabular_dim, num_outputs)
        elif mode in ("sum", "max"):
            self.image_proj = nn.Linear(image_dim, tabular_dim)
            self.head = nn.Linear(tabular_dim, num_outputs)
        else:
            raise ValueError(f"Invalid vector fusion {mode}")

    def forward(self, image, tabular):
        if self.mode == "cat":
            x = torch.cat((image, tabular), dim=1)
        elif self.mode == "sum":
            x = self.image_proj(image) + tabular
        else:
            x, _ = torch.max(torch.stack((self.image_proj(image), tabular), dim=1), dim=1)
        return self.head(x)
