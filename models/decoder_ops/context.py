"""融合点增强算子 (fusion_attn): 替换 CTHBNet ronghe1-4 处的 CBAM 注意力.

统一接口: forward(x[B, C, H, W]) -> [B, C, H, W]  (通道/空间尺寸不变)
默认档 cbam 与官方 CTHBNet 完全一致; 其余为轻量注意力/条带池化替换档,
用于消融"融合点增强算子该用哪种".
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttentionModule(nn.Module):
    """CBAM 通道注意力 (自 cthbnet.py 挪入, 实现不变)."""

    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return self.sigmoid(avg_out + max_out)


class SpatialAttentionModule(nn.Module):
    """CBAM 空间注意力 (自 cthbnet.py 挪入, 实现不变)."""

    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x))


class CBAM(nn.Module):
    """默认档: 与官方 CTHBNet ronghe_cbam 完全一致."""

    def __init__(self, channel):
        super().__init__()
        self.channel_attention = ChannelAttentionModule(channel)
        self.spatial_attention = SpatialAttentionModule()

    def forward(self, x):
        out = self.channel_attention(x) * x
        out = self.spatial_attention(out) * out
        return out


class ECA(nn.Module):
    """ECA (Wang et al., CVPR 2020): 1D 卷积通道注意力, 近似零参数."""

    def __init__(self, channels, kernel_size=5):
        super().__init__()
        # 1D conv 在通道维上聚合局部交互, 不引入通道降维
        padding = kernel_size // 2
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 全局池化 -> [B, 1, C] 一维卷积 -> 恢复 [B, C, 1, 1]
        w = F.adaptive_avg_pool2d(x, 1).squeeze(-1)      # [B, C, 1]
        w = self.conv(w.transpose(1, 2))                 # [B, 1, C]
        w = self.sigmoid(w).transpose(1, 2).unsqueeze(-1)  # [B, C, 1, 1]
        return x * w


class CoordAttn(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021):
    分别沿 H/W 池化保留方向信息, 再经共享 1x1 conv 生成坐标感知注意力."""

    def __init__(self, channels, reduction=32):
        super().__init__()
        mid = max(8, channels // reduction)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1 = nn.Conv2d(channels, mid, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, channels, 1, bias=True)
        self.conv_w = nn.Conv2d(mid, channels, 1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.shape
        x_h = self.pool_h(x)                     # [B, C, H, 1]
        x_w = self.pool_w(x).permute(0, 1, 3, 2) # [B, C, 1, W] -> [B, C, W, 1]
        y = self.relu(self.conv1(torch.cat([x_h, x_w], dim=2)))  # [B, mid, H+W, 1]
        y_h, y_w = torch.split(y, [h, w], dim=2)
        a_h = self.sigmoid(self.conv_h(y_h))                      # [B, C, H, 1]
        a_w = self.sigmoid(self.conv_w(y_w)).permute(0, 1, 3, 2)  # [B, C, 1, W]
        return x * a_h * a_w


class StripPool(nn.Module):
    """Strip Pooling (Hou et al., CVPR 2020, SPNet):
    Hx1 / 1xW 条带池化捕获长程各向异性上下文.
    无卷积参数, 经零初始化门控做残差, 恒等启动."""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        # 条带池化后广播相加得到方向敏感权重; gate 从 0 学起, 起步等价恒等
        sp = F.adaptive_avg_pool2d(x, (None, 1)) + F.adaptive_avg_pool2d(x, (1, None))
        return x + self.gate * sp


# fusion_attn_type -> 实现类
FUSION_ATTN_REGISTRY = {
    "cbam": CBAM,            # 默认, 与官方 CTHBNet 等价 (state_dict 键不变)
    "eca": ECA,
    "coord_attn": CoordAttn,
    "strip_pool": StripPool,
}


def build_fusion_attn(attn_type: str, channels: int, **kwargs) -> nn.Module:
    """按 fusion_attn_type 构造融合点增强算子.

    接口: forward(x[B, C, H, W]) -> [B, C, H, W]
    """
    if attn_type not in FUSION_ATTN_REGISTRY:
        raise ValueError(
            f"不支持的 fusion_attn_type: {attn_type!r}, 可选值为 {sorted(FUSION_ATTN_REGISTRY)}"
        )
    return FUSION_ATTN_REGISTRY[attn_type](channels, **kwargs)
