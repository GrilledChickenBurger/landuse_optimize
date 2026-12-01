"""LightFormer 官方实现 + 本项目最小适配

来源仓库: https://github.com/Chen-XiaoLv/LightFormer
来源文件: networks/decoder/LightFormer.py, networks/decoder/LCRM.py,
          networks/loss/useful_loss.py (UnetFormerLoss)
论文: LightFormer: An Efficient Lightweight Decoder for Optical Remote Sensing
      Semantic Segmentation (Int. J. Appl. Earth Obs. Geoinf., 2026)

说明:
- 网络结构、Decoder 前向、LCRM 轻量 Transformer 模块与官方一致; 官方类名 LightFormer 保持不变。
- 官方实现为「CNN 编码器 (timm) + Transformer/CNN 混合轻量解码器」: 解码器由 3 个 LCRM
  (GlobalLocalAttention 窗口注意力 + 局部卷积分支 + ECA) 与 FRM/SpatialSelectModel 组成。
- 仅做接入本项目所需的最小适配, 每处用 "[适配]" 标记:
  1. LightFormer 新增 in_chans 参数并透传 timm backbone, 以支持本项目 10 通道输入
     (官方硬编码 3 通道)。
  2. pretrained 默认 False: 本项目 10 通道从零训练, ImageNet 预训练权重不可用。
  3. 移除官方仅用于 FLOPs/参数统计的 torchsummary 依赖与 __main__ 演示块。
  4. 官方 Decoder 的 AuxHead 内部硬编码 num_classes=8 (与主头类别数不一致), 且官方发布
     配置 use_aux_loss=False; 本项目保持辅助头结构 (state_dict 兼容) 但只返回主分割头,
     因此不参与损失计算。
- 官方损失 UnetFormerLoss = SoftCrossEntropy(smooth=0.05) + Dice(smooth=0.05), 权重 1:1,
  在 utils/training_utils.py 的 cal_loss_tnet 中按二分类单通道口径等价实现。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.models.layers import trunc_normal_

import timm


# ============================================================================
# 基础卷积块 (提取自官方 networks/decoder/LightFormer.py 与 LCRM.py)
# ============================================================================

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1,
                 norm_layer=nn.BatchNorm2d, bias=False):
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels),
            nn.ReLU6()
        )


class ConvBN(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1,
                 norm_layer=nn.BatchNorm2d, bias=False):
        super(ConvBN, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels)
        )


class Conv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, bias=False):
        super(Conv, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2)
        )


class SeparableConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1,
                 norm_layer=nn.BatchNorm2d):
        super(SeparableConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            norm_layer(out_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.ReLU6()
        )


class SeparableConvBN(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1,
                 norm_layer=nn.BatchNorm2d):
        super(SeparableConvBN, self).__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            norm_layer(in_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )


class SeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1):
        super(SeparableConv, self).__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )


class ConvGN(nn.Sequential):
    def __init__(self, in_channel, out_channel, kernel_size, stride=1, dilation=1):
        super().__init__(
            nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=out_channel)
        )


class ConvGNReLU(nn.Sequential):
    def __init__(self, in_channel, out_channel, kernel_size, stride=1, dilation=1):
        super().__init__(
            nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=out_channel),
            nn.ReLU(inplace=True)
        )


class ECA(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        attn = self.pool(x)
        attn = self.conv(attn.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        attn = self.sig(attn)
        return attn.expand_as(x) * x


class ECAAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv1d(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        return self.sigmoid(y).expand_as(x) * x


# ============================================================================
# LCRM 轻量 Transformer 模块 (官方 networks/decoder/LCRM.py)
# ============================================================================

def ChannelShuffle(x, groups):
    B, C, H, W = x.shape
    x = x.view(B, C // groups, groups, H, W)
    x = torch.transpose(x, 1, 2).contiguous()
    return x.view(B, -1, H, W)


class GlobalLocalAttention(nn.Module):
    """窗口自注意力 + 行/列方向池化聚合 (LCRM 的全局分支)."""

    def __init__(self, dim=256, num_heads=16, qkv_bias=False, window_size=8,
                 relative_pos_embedding=True, r=4):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // self.num_heads
        self.scale = head_dim ** -0.5
        self.ws = window_size

        self.qkv = nn.Conv2d(dim, 3 * dim, kernel_size=1, bias=qkv_bias)

        self.attn_x = nn.AvgPool2d(kernel_size=(window_size, 1), stride=1,
                                   padding=(window_size // 2 - 1, 0))
        self.attn_y = nn.AvgPool2d(kernel_size=(1, window_size), stride=1,
                                   padding=(0, window_size // 2 - 1))

        self.relative_pos_embedding = relative_pos_embedding
        if self.relative_pos_embedding:
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads))

            coords_h = torch.arange(self.ws)
            coords_w = torch.arange(self.ws)
            coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += self.ws - 1
            relative_coords[:, :, 1] += self.ws - 1
            relative_coords[:, :, 0] *= 2 * self.ws - 1
            relative_position_index = relative_coords.sum(-1)
            self.register_buffer("relative_position_index", relative_position_index)
            trunc_normal_(self.relative_position_bias_table, std=.02)

    def pad(self, x, ps):
        # [适配] 官方在 512 输入下 1/32 分辨率为 16, 恰好能被 window_size=8 整除;
        # 本项目 128 输入下 1/32 分辨率只有 4x4, 需补 4 像素, 而 reflect 填充要求
        # 填充量 < 输入边长, 故此处按情况回退到 replicate / constant, 保证可运行。
        _, _, H, W = x.size()
        pad_w = (ps - W % ps) % ps
        pad_h = (ps - H % ps) % ps
        if pad_w or pad_h:
            if pad_w < W and pad_h < H:
                mode = 'reflect'
            elif pad_w < W or pad_h < H:
                mode = 'replicate'
            else:
                mode = 'constant'
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
        return x

    def pad_out(self, x):
        return F.pad(x, pad=(0, 1, 0, 1), mode='reflect')

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.pad(x, self.ws)
        B, C, Hp, Wp = x.shape

        qkv = self.qkv(x)
        q, k, v = rearrange(
            qkv,
            'b (qkv h d) (hh ws1) (ww ws2) -> qkv (b hh ww) h (ws1 ws2) d',
            h=self.num_heads, d=C // self.num_heads,
            hh=Hp // self.ws, ww=Wp // self.ws, qkv=3, ws1=self.ws, ws2=self.ws)

        dots = (q @ k.transpose(-2, -1)) * self.scale

        if self.relative_pos_embedding:
            relative_position_bias = self.relative_position_bias_table[
                self.relative_position_index.view(-1)].view(
                self.ws * self.ws, self.ws * self.ws, -1)
            relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
            dots = dots + relative_position_bias.unsqueeze(0)

        attn = dots.softmax(dim=-1)
        attn = attn @ v
        attn = rearrange(
            attn,
            '(b hh ww) h (ws1 ws2) d -> b (h d) (hh ws1) (ww ws2)',
            h=self.num_heads, d=C // self.num_heads,
            hh=Hp // self.ws, ww=Wp // self.ws, ws1=self.ws, ws2=self.ws)
        attn = attn[:, :, :H, :W]

        out = (self.attn_x(F.pad(attn, pad=(0, 0, 0, 1), mode='reflect'))
               + self.attn_y(F.pad(attn, pad=(0, 1, 0, 0), mode='reflect')))
        out = self.pad_out(out)
        return out[:, :, :H, :W]


def ChannelSplit(x):
    midC = x.shape[1] // 2
    return x[:, :midC, ...], x[:, midC:, ...]


class DWConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel=3, stride=1):
        super().__init__()
        self.dwconv = nn.Conv2d(in_channel, in_channel, kernel_size=kernel,
                                stride=stride, padding=(kernel - 1) // 2 + (stride - 1), bias=False)
        self.pwconv = nn.Conv2d(in_channel, out_channel, stride=1, kernel_size=1, bias=False)
        self.bn1 = nn.GroupNorm(num_groups=8, num_channels=in_channel)
        self.bn2 = nn.GroupNorm(num_groups=8, num_channels=out_channel)
        self.re = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.bn1(self.dwconv(x))
        return self.re(self.bn2(self.pwconv(x)))


class LCRM(nn.Module):
    """Lightweight Convolution + Rectangular attention Module (官方 LCRM)."""

    def __init__(self, dim, num_heads=16, window_size=8):
        super().__init__()
        mid_c = dim // 2
        self.GA = GlobalLocalAttention(mid_c, window_size=window_size, num_heads=num_heads)
        self.local = ConvGN(mid_c, mid_c, 1)
        self.conv1 = ConvGNReLU(mid_c, mid_c * 2, 1)
        self.conv2 = ConvGN(mid_c * 2, mid_c, 1)
        self.dwconv = DWConv(mid_c, mid_c)
        self.postconv = ConvGN(mid_c * 3, dim, 1)
        self.eca = ECAAttention()

    def forward(self, x):
        x1, x2 = ChannelSplit(x)
        ga = self.GA(x1)
        local = self.local(x2)
        dw = self.dwconv(local)
        pa = self.conv2(self.conv1(local)).sigmoid() * local
        x = torch.concat([ga, dw, pa], dim=1)
        x = self.postconv(x)
        return self.eca(ChannelShuffle(x, 4)) + x


# ============================================================================
# LightFormer 解码器与整体网络 (官方 networks/decoder/LightFormer.py)
# ============================================================================

class WF(nn.Module):
    def __init__(self, in_channels=128, decode_channels=128, eps=1e-8):
        super(WF, self).__init__()
        self.pre_conv = Conv(in_channels, decode_channels, kernel_size=1)
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.eps = eps
        self.post_conv = ConvBNReLU(decode_channels, decode_channels, kernel_size=3)
        self.eca = ECA()

    def forward(self, x, enc):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        weights = nn.ReLU()(self.weights)
        fuse_weights = weights / (torch.sum(weights, dim=0) + self.eps)
        x = fuse_weights[0] * self.pre_conv(enc) + fuse_weights[1] * x
        x = self.post_conv(x)
        return self.eca(x) + x


class SpatialSelectModel(nn.Module):
    """FRM: 空间注意力选择融合 (官方 SpatialSelectModel)."""

    def __init__(self, in_channel, dim):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv_spatial = nn.Conv2d(dim, dim, 7, stride=1, padding=9, groups=dim, dilation=3)
        self.conv1 = nn.Conv2d(dim, dim // 2, 1)
        self.conv2 = nn.Conv2d(dim, dim // 2, 1)
        self.conv_squeeze = nn.Conv2d(2, 2, 7, padding=3)
        self.conv = nn.Conv2d(dim // 2, dim, 1)
        self.eps = 1e-8
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.star2 = SeparableConvBNReLU(dim, dim, 1)
        self.smallConv = SeparableConvBN(dim, dim)
        self.wf = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.preConv = ConvBNReLU(in_channel, dim, 1)

    def forward(self, x, enc):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)

        fuseWeight = nn.Softmax(dim=0)(self.weights)
        x = x * fuseWeight[0] + self.preConv(enc) * fuseWeight[1]

        x = self.star2(x)
        identity = x

        small = self.smallConv(x)

        attn1 = self.conv0(x)
        attn2 = self.conv_spatial(attn1)

        attn1 = self.conv1(attn1)
        attn2 = self.conv2(attn2)

        attn = torch.cat([attn1, attn2], dim=1)
        avg_attn = torch.mean(attn, dim=1, keepdim=True)
        max_attn, _ = torch.max(attn, dim=1, keepdim=True)
        agg = torch.cat([avg_attn, max_attn], dim=1)
        sig = self.conv_squeeze(agg).sigmoid()
        attn = attn1 * sig[:, 0, :, :].unsqueeze(1) + attn2 * sig[:, 1, :, :].unsqueeze(1)
        attn = self.conv(attn)
        attn = x * attn
        fuseWeight1 = nn.Softmax(dim=0)(self.wf)
        out = attn * fuseWeight1[0] + fuseWeight1[1] * small
        return out + identity


class AuxHead(nn.Module):
    def __init__(self, in_channels=64, num_classes=8):
        super().__init__()
        self.conv = ConvBNReLU(in_channels * 3, in_channels)
        self.drop = nn.Dropout(0.1)
        self.conv_out = Conv(in_channels, num_classes, kernel_size=1)

    def forward(self, x, h, w):
        feat = self.conv(x)
        feat = self.drop(feat)
        feat = self.conv_out(feat)
        return F.interpolate(feat, size=(h, w), mode='bilinear', align_corners=False)


class Decoder(nn.Module):
    def __init__(self, encoder_channels=(64, 128, 256, 512), decode_channels=64, drop=0.1,
                 window_size=8, num_classes=7):
        super().__init__()

        self.block1 = LCRM(dim=decode_channels, num_heads=8, window_size=window_size)
        self.block2 = LCRM(dim=decode_channels, num_heads=8, window_size=window_size)
        self.block3 = LCRM(dim=decode_channels, num_heads=8, window_size=window_size)
        self.FRM = SpatialSelectModel(in_channel=encoder_channels[-4], dim=decode_channels)

        self.up1 = nn.UpsamplingBilinear2d(scale_factor=4)
        self.up2 = nn.UpsamplingBilinear2d(scale_factor=2)

        self.wf1 = WF(encoder_channels[-2], decode_channels)
        self.wf2 = WF(encoder_channels[-3], decode_channels)
        self.SegHead = nn.Sequential(
            SeparableConv(decode_channels, decode_channels),
            nn.Dropout2d(p=drop),
            Conv(decode_channels, num_classes, kernel_size=1))
        self.first_conv = ConvBNReLU(encoder_channels[-1], decode_channels, kernel_size=1)

        # [适配] 官方此处硬编码 AuxHead() 默认 num_classes=8; 此处与主头对齐
        self.AuxHead = AuxHead(decode_channels, num_classes)
        self.init_weight()

    def forward(self, enc1, enc2, enc3, enc4, h, w):
        x = self.first_conv(enc4)
        x = self.block1(x)

        x = self.wf1(x, enc3)
        x = self.block2(x)

        x = self.wf2(x, enc2)
        x = self.block3(x)

        x = self.FRM(x, enc1)
        x = self.SegHead(x)
        x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
        # [适配] 官方发布配置 use_aux_loss=False (LightFormer 配置中辅助头未参与损失),
        # 故此处只返回主分割头; AuxHead 仍保留在 state_dict 中以兼容官方权重键名。
        return x

    def init_weight(self):
        for m in self.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class LightFormer(nn.Module):
    def __init__(self, decode_channels=64, dropout=0.1, backbone_name='resnet18',
                 pretrained=False, window_size=8, num_classes=6, in_chans=3):
        super().__init__()

        # [适配] 新增 in_chans 透传, 支持本项目 10 通道输入
        self.backbone = timm.create_model(
            backbone_name, features_only=True, output_stride=32, out_indices=(1, 2, 3, 4),
            pretrained=pretrained, in_chans=in_chans)
        encoder_channels = self.backbone.feature_info.channels()

        self.decoder = Decoder(encoder_channels, decode_channels, dropout, window_size, num_classes)

    def forward(self, x):
        h, w = x.size()[-2:]
        enc1, enc2, enc3, enc4 = self.backbone(x)
        return self.decoder(enc1, enc2, enc3, enc4, h, w)
