"""ResNet and ConvAdapter, based on the supplied ImagingModel.py."""
from __future__ import annotations
import torch
from torch import nn
from torchvision import models


def load_resnet(backbone="resnet50", weights="auto"):
    """Auto: original torchvision IMAGENET1K_V2 (ResNet-50). Local: full state dict."""
    if not backbone.startswith("resnet") or not hasattr(models, backbone):
        raise ValueError("backbone must name a torchvision ResNet")
    constructor = getattr(models, backbone)
    if weights == "auto":
        enum = models.get_model_weights(constructor)
        selected = getattr(enum, "IMAGENET1K_V2", enum.DEFAULT)
        return constructor(weights=selected)
    if weights is None:
        return constructor(weights=None)
    model = constructor(weights=None)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    return model


class ConvAdapter(nn.Module):
    def __init__(self, channels, hidden_channels=16, conv_adapter_init="identity"):
        super().__init__()
        if conv_adapter_init not in ("identity", "random"):
            raise ValueError("conv_adapter_init must be 'identity' or 'random'")
        self.adapter = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 3, stride=1, padding=1, dilation=1, groups=1),
            nn.BatchNorm2d(hidden_channels), nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )
        if conv_adapter_init == "identity":
            # Zero the final BN affine transform, not the convolutions.
            # The residual branch starts at zero while its BN remains trainable.
            nn.init.zeros_(self.adapter[-1].weight)
            nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, x):
        return x + self.adapter(x)


class AdaptedBlock(nn.Module):
    def __init__(self, block, out_channels, hidden_channels=16, conv_adapter_init="identity"):
        super().__init__()
        self.block = block
        self.adapter = ConvAdapter(out_channels, hidden_channels, conv_adapter_init)

    def forward(self, x):
        return self.adapter(self.block(x))


def add_conv_adapters_to_resnet50(model, adapter_layers=("layer3", "layer4"), hidden_channels=16,
                                 conv_adapter_init="identity"):
    if len(set(adapter_layers)) != len(adapter_layers):
        raise ValueError("adapter_layers contains duplicates")
    for name in adapter_layers:
        if name not in {"layer1", "layer2", "layer3", "layer4"}:
            raise ValueError(f"Invalid adapter stage {name}")
        blocks = getattr(model, name)
        if any(not hasattr(b, "bn3") for b in blocks):
            raise ValueError("RCAdapter requires ResNet bottleneck blocks (e.g. ResNet-50)")
        setattr(model, name, nn.Sequential(*(
            AdaptedBlock(b, b.bn3.num_features, hidden_channels, conv_adapter_init) for b in blocks
        )))
    return model


class Adapter(nn.Module):
    """Original residual embedding adapter: Linear-ReLU-Linear, zero up projection."""
    def __init__(self, dim, bottleneck_dim=16):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck_dim)
        self.act = nn.ReLU(inplace=True)
        self.up = nn.Linear(bottleneck_dim, dim)
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(self.act(self.down(x)))


class ImageEncoder(nn.Module):
    """One backbone, exposing pooled vectors and spatial maps for DAFT."""
    def __init__(self, backbone="resnet50", finetune_strategy="fully", weights="auto",
                 adapter_layers=("layer3", "layer4"), hidden_channels=16, freeze_backbone_bn=True,
                 conv_adapter_init="identity"):
        super().__init__()
        if finetune_strategy not in ("fully", "frozen", "embedding", "residual"):
            raise ValueError("Invalid finetune_strategy")
        self.encoder = load_resnet(backbone, weights)
        self.feature_dim = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.strategy = finetune_strategy
        self.freeze_backbone_bn = freeze_backbone_bn
        if finetune_strategy != "fully":
            self.encoder.requires_grad_(False)
        if finetune_strategy == "residual":
            if not adapter_layers:
                raise ValueError("Residual adaptation requires at least one stage")
            add_conv_adapters_to_resnet50(self.encoder, adapter_layers, hidden_channels, conv_adapter_init)
        self.image_adapter = Adapter(self.feature_dim, hidden_channels) if finetune_strategy == "embedding" else nn.Identity()
        # Apply the frozen-BN policy immediately, even for low-level users who
        # perform a forward pass before their first explicit model.train().
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_backbone_bn and self.strategy != "fully":
            for m in self.encoder.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
                    m.eval()
        return self

    def forward_map(self, x):
        e = self.encoder
        x = e.maxpool(e.relu(e.bn1(e.conv1(x))))
        return e.layer4(e.layer3(e.layer2(e.layer1(x))))

    def forward(self, x):
        x = self.encoder.avgpool(self.forward_map(x)).flatten(1)
        return self.image_adapter(x)
