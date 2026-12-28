"""Low-level PyTorch networks. Image first, tabular embeddings second."""
from torch import nn
from .vision import Adapter, ImageEncoder
from .fusion import DAFT, VectorFusion


def normalize_fusion(fusion):
    fusion = str(fusion).lower()
    return "cat" if fusion == "concat" else fusion


class _Network(nn.Module):
    def __init__(self, num_outputs, n_tabular_feature, backbone, strategy, fusion_mode,
                 image_weights, adapter_layers, adapter_hidden_channels, freeze_backbone_bn, tabular_adapter,
                 conv_adapter_init="identity"):
        super().__init__()
        self.fusion_mode = normalize_fusion(fusion_mode)
        if self.fusion_mode not in ("cat", "sum", "max", "daft"):
            raise ValueError("fusion must be cat/concat, sum, max or daft")
        if self.fusion_mode == "daft" and strategy == "embedding":
            raise ValueError("DAFT requires spatial features; choose residual, frozen or fully visual adaptation instead of embedding")
        self.image_encoder = ImageEncoder(backbone, strategy, image_weights, adapter_layers,
                                          adapter_hidden_channels, freeze_backbone_bn, conv_adapter_init)
        self.tabular_adapter = Adapter(n_tabular_feature, adapter_hidden_channels) if tabular_adapter else nn.Identity()
        d = self.image_encoder.feature_dim
        self.fusion = (DAFT(d, n_tabular_feature, num_outputs) if self.fusion_mode == "daft"
                       else VectorFusion(d, n_tabular_feature, num_outputs, self.fusion_mode))

    def forward(self, x_i, x_tab):
        x_tab = self.tabular_adapter(x_tab)
        image = self.image_encoder.forward_map(x_i) if self.fusion_mode == "daft" else self.image_encoder(x_i)
        return self.fusion(image, x_tab)


class TIMFNetwork(_Network):
    def __init__(self, num_classes, n_tabular_feature, backbone="resnet50", num_heads=1,
                 finetune_strategy="fully", fusion_mode="cat", image_weights="auto", freeze_backbone_bn=True):
        if finetune_strategy not in ("fully", "frozen"):
            raise ValueError("TIMF supports fully or frozen; use TIAdapter for adapter tuning")
        super().__init__(num_classes, n_tabular_feature, backbone, finetune_strategy, fusion_mode,
                         image_weights, (), 16, freeze_backbone_bn, False)


class TIAdapterNetwork(_Network):
    def __init__(self, num_classes, n_tabular_feature, adapter_layers=("layer3", "layer4"), fusion_mode="cat",
                 backbone="resnet50", image_weights="auto", adapter_hidden_channels=16,
                 finetune_strategy="residual", freeze_backbone_bn=True, tabular_adapter=True,
                 conv_adapter_init="identity"):
        if finetune_strategy not in ("residual", "embedding", "frozen"):
            raise ValueError("TIAdapter supports residual, embedding or frozen visual tuning")
        super().__init__(num_classes, n_tabular_feature, backbone, finetune_strategy, fusion_mode,
                         image_weights, adapter_layers, adapter_hidden_channels, freeze_backbone_bn, tabular_adapter,
                         conv_adapter_init)
