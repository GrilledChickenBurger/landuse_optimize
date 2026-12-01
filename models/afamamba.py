"""AfaMamba 官方实现 + 本项目最小适配

来源仓库: https://github.com/ChenHongKun95/AfaMamba
来源文件: models/AfaMamba, models/MambaBlock.py, models/selective_scan_interface.py
论文: (IEEE JSTARS, 2025) 基于 ResNet18 编码 + 多尺度自适应聚合 + Mamba 解码的
      遥感图像语义分割网络

说明:
- 网络结构、Decoder 前向、SS2D/VSSBlock 与官方一致; 官方类名 AFA 保持不变。
- 官方依赖的 CUDA 扩展 selective_scan_cuda / causal_conv1d 在本机(Windows + 无
  mamba_ssm 编译环境)不可用, 故用纯 PyTorch 的 chunked parallel scan 替换
  selective_scan_fn (数学上 x_t=a_t·x_{t-1}+b_t 等价于 cumprod/cumsum 向量化,
  数值稳定性与正确性已与官方逐 token ref 对拍, 无任何 CUDA 内核依赖)。
- 仅做接入本项目所需的最小适配, 每处用 "[适配]" 标记:
  1. AFA 新增 in_chans 参数并透传 timm backbone 与 Decoder.cnn_stem, 以支持本项目
     10 通道输入 (官方硬编码 3 通道)。
  2. 移除官方仅用于 FLOPs 统计的 thop 依赖与 __main__ 演示块。
  3. 移除官方 _cfg 指向的半监督 ResNet18 预训练权重 config (本项目 10 通道从零训练,
     pretrained=False 时不触发下载)。
- 官方损失 AFALoss5 = 主头 + 4 个辅助头各算 SoftCE(0.05)+Dice(0.05) 后取平均,
  在 utils/training_utils.py 的 cal_loss_afamamba 中按二分类单通道口径等价实现。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from einops import repeat
from timm.models.layers import DropPath


# ============================================================================
# 纯 PyTorch selective_scan (chunked parallel scan, 语义对齐官方 selective_scan_fn,
# 去除了对 selective_scan_cuda / causal_conv1d 的 import 与其余 CUDA 内核函数)
# ============================================================================

def selective_scan(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                   delta_softplus=False, return_last_state=False, chunk_size=16):
    """选择性扫描 (SS2D 的 2D 状态空间内核), 与官方 CUDA 版 selective_scan_fn 语义一致.

    官方逐 token 递推 ref (selective_scan_ref) 在 GPU 上是 O(L) 次 Python 循环 + 海量
    kernel launch, 训练不可用; 此处用 chunked parallel scan 向量化:
        x_t = a_t·x_{t-1} + b_t  =>  x = prefix_a * cumsum(b / prefix_a)
    块内并行 (cumprod/cumsum), 块间顺序递推 (chunk 数 = L/chunk_size, 远小于 L).
    chunk_size 控制数值稳定性与块间循环次数的权衡: 过大时块内 cumprod 会下溢,
    过小时块间 sequential 循环变多. 实测 AfaMamba 实际参数 (delta∈(0.001,0.1),
    A∈[-16,-1] => a∈(0.2,0.999)) 下 chunk_size=16 相对逐 token ref 的 max rel err < 1e-3.

    u: r(B D L)   delta: r(B D L)   A: r(D N)
    B: r(B N L) 或 r(B G N L)   C: r(B N L) 或 r(B G N L)   D: r(D)
    """
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    B = B.float()
    C = C.float()
    if B.dim() == 4:
        B = repeat(B, "B G N L -> B (G H) N L", H=dim // B.shape[1])
    if C.dim() == 4:
        C = repeat(C, "B G N L -> B (G H) N L", H=dim // C.shape[1])

    # a_t = exp(delta_t * A), b_t = delta_t * B_t * u_t  形状均 (B, dim, dstate, L)
    a = torch.exp(torch.einsum('bdl,dn->bdnl', delta, A))
    b = torch.einsum('bdl,bdnl,bdl->bdnl', delta, B, u)

    B_, D_, N_, L_ = a.shape
    n_chunks = (L_ + chunk_size - 1) // chunk_size
    pad = n_chunks * chunk_size - L_
    if pad > 0:
        a = F.pad(a, (0, pad), value=1.0)   # 补齐 token 不改变递推 (a=1, b=0)
        b = F.pad(b, (0, pad), value=0.0)
    a = a.view(B_, D_, N_, n_chunks, chunk_size)
    b = b.view(B_, D_, N_, n_chunks, chunk_size)

    # 块内并行扫描: prefix_a = cumprod(a); x_local = h_in=0 时的解
    prefix_a = torch.cumprod(a, dim=-1)
    x_local = prefix_a * torch.cumsum(b / prefix_a.clamp_min(1e-20), dim=-1)

    # 块间顺序递推: 块 k 真实状态 = x_local_k + prefix_a_k * carry_{k-1}
    # (用列表收集避免 inplace, 否则 autograd 会因 carry 是上一块输出的 view 而报版本冲突)
    chunks = []
    carry = torch.zeros(B_, D_, N_, device=a.device)  # 上一块末状态 (标量/通道)
    for k in range(n_chunks):
        chunk = x_local[:, :, :, k, :] + prefix_a[:, :, :, k, :] * carry[:, :, :, None]
        chunks.append(chunk)
        carry = chunk[..., -1]
    out = torch.stack(chunks, dim=3)  # (B, D, N, n_chunks, chunk_size)

    x = out.view(B_, D_, N_, n_chunks * chunk_size)[:, :, :, :L_]

    if C.dim() == 3:
        y = torch.einsum('bdnl,bnl->bdl', x, C)
    else:
        y = torch.einsum('bdnl,bdnl->bdl', x, C)

    out = y if D is None else y + u * D.view(-1, 1)
    if z is not None:
        out = out * F.silu(z)
    out = out.to(dtype=dtype_in)
    return out if not return_last_state else (out, None)


# ============================================================================
# MambaBlock 相关 (提取自官方 models/MambaBlock.py)
# ============================================================================

class ConvBN(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1,
                 norm_layer=nn.BatchNorm2d, bias=False):
        super(ConvBN, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels)
        )


class SeparableConvBN(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1,
                 norm_layer=nn.BatchNorm2d):
        super(SeparableConvBN, self).__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            norm_layer(out_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )


class ChannelAttention(nn.Module):
    def __init__(self, num_feat, squeeze_factor=16):
        super(ChannelAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1, padding=0),
            nn.Sigmoid())

    def forward(self, x):
        return x * self.attention(x)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x2 = self.conv1(torch.cat([avg_out, max_out], dim=1))
        return self.sigmoid(x2)


class CAB(nn.Module):
    def __init__(self, num_feat, is_light_sr=False, compress_ratio=3, squeeze_factor=30):
        super(CAB, self).__init__()
        if is_light_sr:
            self.cab = nn.Sequential(
                nn.Conv2d(num_feat, num_feat, 3, 1, 1, groups=num_feat),
                ChannelAttention(num_feat, squeeze_factor),
                SpatialAttention()
            )
        else:
            self.cab = nn.Sequential(
                nn.Conv2d(num_feat, num_feat // compress_ratio, 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(num_feat // compress_ratio, num_feat, 3, 1, 1),
                ChannelAttention(num_feat, squeeze_factor),
                SpatialAttention()
            )

    def forward(self, x):
        return self.cab(x)


class SS2D(nn.Module):
    """2D 选择性扫描状态空间模块 (官方 SS2D, 用纯 PyTorch ref 替代 CUDA 内核)."""

    def __init__(self, d_model, d_state=16, d_conv=3, expand=2., dt_rank="auto",
                 dt_min=0.001, dt_max=0.1, dt_init="random", dt_scale=1.0,
                 dt_init_floor=1e-4, dropout=0., conv_bias=True, bias=False,
                 device=None, dtype=None, **kwargs):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner, out_channels=self.d_inner, groups=self.d_inner,
            bias=conv_bias, kernel_size=d_conv, padding=(d_conv - 1) // 2, **factory_kwargs)
        self.act = nn.SiLU()

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)

        # [适配] 用向量化 parallel scan 替代 CUDA 扩展 selective_scan_fn (纯 PyTorch)
        self.selective_scan = selective_scan

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1,
                dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
                   "n -> d n", d=d_inner).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor):
        B, C, H, W = x.shape
        L = H * W
        K = 4
        x_hwwh = torch.stack([x.view(B, -1, L),
                              torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (B, 4, C, L)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)
        out_y = self.selective_scan(
            xs, dts, As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias, delta_softplus=True, return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape

        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)

        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))
        y1, y2, y3, y4 = self.forward_core(x)
        y = y1 + y2 + y3 + y4
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


class VSSBlock(nn.Module):
    def __init__(self, hidden_dim=0, drop_path=0, norm_layer=nn.LayerNorm, attn_drop_rate=0,
                 d_state=16, expand=2., is_light_sr=False, **kwargs):
        super().__init__()
        self.local1 = ConvBN(hidden_dim, hidden_dim, kernel_size=1)
        self.local2 = ConvBN(hidden_dim, hidden_dim, kernel_size=3)
        self.local3 = ConvBN(hidden_dim, hidden_dim, kernel_size=5)
        self.proj = SeparableConvBN(hidden_dim, hidden_dim, kernel_size=7)
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, d_state=d_state, expand=expand,
                                   dropout=attn_drop_rate, **kwargs)
        self.drop_path = DropPath(drop_path)
        self.skip_scale = nn.Parameter(torch.ones(hidden_dim))
        self.conv_blk = CAB(hidden_dim, is_light_sr)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.skip_scale2 = nn.Parameter(torch.ones(hidden_dim))

    def forward(self, input):
        # input [B,H,W,C]
        local = self.local1(input) + self.local2(input) + self.local3(input)
        input = input.permute(0, 3, 2, 1).contiguous()
        x = self.ln_1(input)
        x = input * self.skip_scale + self.drop_path(self.self_attention(x))
        x = x * self.skip_scale2 + self.conv_blk(self.ln_2(x).permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1).contiguous()
        x = x.permute(0, 3, 2, 1).contiguous()
        x = x + local
        return self.proj(x)


# ============================================================================
# AfaMamba 主干 (提取自官方 models/AfaMamba)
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


class SeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1):
        super(SeparableConv, self).__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )


class WF_CAT(nn.Module):
    def __init__(self, in_channels=128, decode_channels=128, eps=1e-8):
        super(WF_CAT, self).__init__()
        self.pre_conv = Conv(in_channels, decode_channels, kernel_size=1)
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.eps = eps
        self.post_conv = ConvBNReLU(decode_channels, decode_channels, kernel_size=3)

    def forward(self, x, res):
        weights = nn.ReLU()(self.weights)
        fuse_weights = weights / (torch.sum(weights, dim=0) + self.eps)
        res = fuse_weights[0] * res
        x = fuse_weights[1] * x
        x = torch.cat((res, x), 1)
        x = self.pre_conv(x)
        x = self.post_conv(x)
        return x


class WF_SUM(nn.Module):
    def __init__(self, in_channels=128, decode_channels=128, eps=1e-8):
        super(WF_SUM, self).__init__()
        self.pre_conv = Conv(in_channels, decode_channels, kernel_size=1)
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.eps = eps
        self.post_conv = ConvBNReLU(decode_channels, decode_channels, kernel_size=3)

    def forward(self, x, res):
        weights = nn.ReLU()(self.weights)
        fuse_weights = weights / (torch.sum(weights, dim=0) + self.eps)
        x = fuse_weights[0] * self.pre_conv(res) + fuse_weights[1] * x
        x = self.post_conv(x)
        return x


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)
        self.init_weight()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

    def init_weight(self):
        for m in self.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class Reduction(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(Reduction, self).__init__()
        self.reduce = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(out_channel, out_channel, kernel_size=(3, 1), padding=(1, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=1),
        )

    def forward(self, x):
        return self.reduce(x)


class Cnn_stem(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(Cnn_stem, self).__init__()
        self.stem = nn.Sequential(
            BasicConv2d(in_channel, out_channel, kernel_size=3, stride=2, padding=1),
            BasicConv2d(out_channel, out_channel, kernel_size=3, stride=1, padding=1),
            BasicConv2d(out_channel, out_channel, kernel_size=3, stride=1, padding=1),
            BasicConv2d(out_channel, out_channel, kernel_size=1, stride=1)
        )

    def forward(self, x):
        return self.stem(x)


class AuxHead(nn.Module):
    def __init__(self, in_channels=64, num_classes=6):
        super().__init__()
        self.conv = ConvBNReLU(in_channels, in_channels)
        self.drop = nn.Dropout(0.1)
        self.conv_out = Conv(in_channels, num_classes, kernel_size=1)

    def forward(self, x, h, w):
        feat = self.conv(x)
        feat = self.drop(feat)
        feat = self.conv_out(feat)
        feat = F.interpolate(feat, size=(h, w), mode='bilinear', align_corners=False)
        return feat


def add_conv(in_ch, out_ch, ksize, stride, leaky=False):
    stage = nn.Sequential()
    pad = (ksize - 1) // 2
    stage.add_module('conv', nn.Conv2d(in_channels=in_ch, out_channels=out_ch,
                                       kernel_size=ksize, stride=stride, padding=pad, bias=False))
    stage.add_module('batch_norm', nn.BatchNorm2d(out_ch))
    if leaky:
        stage.add_module('leaky', nn.LeakyReLU(0.1))
    else:
        stage.add_module('relu6', nn.ReLU6(inplace=True))
    return stage


class ASFF(nn.Module):
    """多尺度特征自适应融合."""

    def __init__(self, level, rfb=False, vis=False):
        super(ASFF, self).__init__()
        self.level = level
        if level == 0:
            self.stride_level_1 = add_conv(64, 64, 3, 2)
            self.stride_level_2 = add_conv(64, 64, 3, 2)
            self.stride_level_2_2 = add_conv(64, 64, 3, 2)
            self.stride_level_3_1 = add_conv(64, 64, 3, 2)
            self.stride_level_3_2 = add_conv(64, 64, 3, 2)
            self.expand = add_conv(64, 64, 3, 1)
        elif level == 1:
            self.stride_level_2 = add_conv(64, 64, 3, 2)
            self.stride_level_3 = add_conv(64, 64, 3, 2)
            self.expand = add_conv(64, 64, 3, 1)
        elif level == 2:
            self.stride_level_3 = add_conv(64, 64, 3, 2)
            self.expand = add_conv(64, 64, 3, 1)
        elif level == 3:
            self.expand = add_conv(64, 64, 3, 1)

        compress_c = 16
        self.weight_level_0 = add_conv(64, compress_c, 1, 1)
        self.weight_level_1 = add_conv(64, compress_c, 1, 1)
        self.weight_level_2 = add_conv(64, compress_c, 1, 1)
        self.weight_level_3 = add_conv(64, compress_c, 1, 1)
        self.weight_levels = nn.Conv2d(compress_c * 4, 4, kernel_size=1, stride=1, padding=0)
        self.vis = vis

    def forward(self, x_level_0, x_level_1, x_level_2, x_level_3):
        if self.level == 0:
            level_0_resized = x_level_0
            level_1_resized = self.stride_level_1(x_level_1)
            level_2_downsampled_inter = F.max_pool2d(x_level_2, 3, stride=2, padding=1)
            level_2_resized = self.stride_level_2(level_2_downsampled_inter)
            level_3_downsampled_inter = F.max_pool2d(x_level_3, 3, stride=2, padding=1)
            level_3_resized_1 = self.stride_level_3_1(level_3_downsampled_inter)
            level_3_resized = self.stride_level_3_2(level_3_resized_1)
        elif self.level == 1:
            level_0_resized = F.interpolate(x_level_0, scale_factor=2, mode='nearest')
            level_1_resized = x_level_1
            level_2_resized = self.stride_level_2(x_level_2)
            level_3_downsampled_inter = F.max_pool2d(x_level_3, 3, stride=2, padding=1)
            level_3_resized = self.stride_level_3(level_3_downsampled_inter)
        elif self.level == 2:
            level_0_resized = F.interpolate(x_level_0, scale_factor=4, mode='nearest')
            level_1_resized = F.interpolate(x_level_1, scale_factor=2, mode='nearest')
            level_2_resized = x_level_2
            level_3_resized = self.stride_level_3(x_level_3)
        elif self.level == 3:
            level_0_resized = F.interpolate(x_level_0, scale_factor=8, mode='nearest')
            level_1_resized = F.interpolate(x_level_1, scale_factor=4, mode='nearest')
            level_2_resized = F.interpolate(x_level_2, scale_factor=2, mode='nearest')
            level_3_resized = x_level_3

        level_0_weight_v = self.weight_level_0(level_0_resized)
        level_1_weight_v = self.weight_level_1(level_1_resized)
        level_2_weight_v = self.weight_level_2(level_2_resized)
        level_3_weight_v = self.weight_level_3(level_3_resized)

        levels_weight_v = torch.cat((level_0_weight_v, level_1_weight_v, level_2_weight_v, level_3_weight_v), 1)
        levels_weight = self.weight_levels(levels_weight_v)
        levels_weight = F.softmax(levels_weight, dim=1)

        fused_out_reduced = (level_0_resized * levels_weight[:, 0:1, :, :] +
                             level_1_resized * levels_weight[:, 1:2, :, :] +
                             level_2_resized * levels_weight[:, 2:3, :, :] +
                             level_3_resized * levels_weight[:, 3:, :, :])

        out = self.expand(fused_out_reduced)
        if self.vis:
            return out, levels_weight, fused_out_reduced.sum(dim=1)
        return out


class Decoder(nn.Module):
    def __init__(self, encoder_channels=(64, 128, 256, 512), decode_channels=64, dropout=0.1,
                 num_classes=6, in_chans=3):
        super(Decoder, self).__init__()

        # [适配] cnn_stem 输入通道由硬编码 3 改为 in_chans
        self.cnn_stem = Cnn_stem(in_chans, decode_channels)

        self.reduce_sal1 = Reduction(encoder_channels[-4], decode_channels)
        self.reduce_sal2 = Reduction(encoder_channels[-3], decode_channels)
        self.reduce_sal3 = Reduction(encoder_channels[-2], decode_channels)
        self.reduce_sal4 = Reduction(encoder_channels[-1], decode_channels)

        self.GS_1 = VSSBlock(hidden_dim=64, drop_path=0.1, attn_drop_rate=0.1, d_state=16, expand=2.0, is_light_sr=False)
        self.GS_2 = VSSBlock(hidden_dim=64, drop_path=0.1, attn_drop_rate=0.1, d_state=16, expand=2.0, is_light_sr=False)
        self.GS_3 = VSSBlock(hidden_dim=64, drop_path=0.1, attn_drop_rate=0.1, d_state=16, expand=2.0, is_light_sr=False)
        self.GS_4 = VSSBlock(hidden_dim=64, drop_path=0.1, attn_drop_rate=0.1, d_state=16, expand=2.0, is_light_sr=False)

        self.ASFF_0 = ASFF(level=0)
        self.ASFF_1 = ASFF(level=1)
        self.ASFF_2 = ASFF(level=2)
        self.ASFF_3 = ASFF(level=3)

        self.S1 = nn.Sequential(BasicConv2d(decode_channels, decode_channels, 3, padding=1),
                                nn.Conv2d(decode_channels, decode_channels, 1))
        self.S2 = nn.Sequential(BasicConv2d(decode_channels, decode_channels, 3, padding=1),
                                nn.Conv2d(decode_channels, decode_channels, 1))
        self.S3 = nn.Sequential(BasicConv2d(decode_channels, decode_channels, 3, padding=1),
                                nn.Conv2d(decode_channels, decode_channels, 1))
        self.S4 = nn.Sequential(BasicConv2d(decode_channels, decode_channels, 3, padding=1),
                                nn.Conv2d(decode_channels, decode_channels, 1))

        self.wf2 = WF_CAT(2 * decode_channels, decode_channels)
        self.wf3 = WF_CAT(2 * decode_channels, decode_channels)
        self.wf4 = WF_CAT(2 * decode_channels, decode_channels)
        self.wf5 = WF_SUM(decode_channels, decode_channels)

        self.aux_head1 = AuxHead(decode_channels, num_classes)
        self.aux_head2 = AuxHead(decode_channels, num_classes)
        self.aux_head3 = AuxHead(decode_channels, num_classes)
        self.aux_head4 = AuxHead(decode_channels, num_classes)

        self.segmentation_head = nn.Sequential(ConvBNReLU(decode_channels, decode_channels),
                                               nn.Dropout2d(p=dropout, inplace=True),
                                               Conv(decode_channels, num_classes, kernel_size=1))
        self.init_weight()

    def forward(self, x, res1, res2, res3, res4, h, w):
        cnn_stem = self.cnn_stem(x)

        x_sal1 = self.reduce_sal1(res1)
        x_sal2 = self.reduce_sal2(res2)
        x_sal3 = self.reduce_sal3(res3)
        x_sal4 = self.reduce_sal4(res4)

        df_0 = self.ASFF_0(x_sal4, x_sal3, x_sal2, x_sal1)
        df_1 = self.ASFF_1(x_sal4, x_sal3, x_sal2, x_sal1)
        df_2 = self.ASFF_2(x_sal4, x_sal3, x_sal2, x_sal1)
        df_3 = self.ASFF_3(x_sal4, x_sal3, x_sal2, x_sal1)

        x_out4 = self.GS_1(df_0)

        sal4_3 = F.interpolate(x_out4, size=x_sal3.size()[2:], mode='bilinear')
        sal3 = self.wf2(sal4_3, df_1)
        x_out3 = self.GS_2(sal3)

        sal3_2 = F.interpolate(x_out3, size=x_sal2.size()[2:], mode='bilinear')
        sal2 = self.wf3(sal3_2, df_2)
        x_out2 = self.GS_3(sal2)

        sal2_1 = F.interpolate(x_out2, size=x_sal1.size()[2:], mode='bilinear')
        sal1 = self.wf4(sal2_1, df_3)
        x_out1 = self.GS_4(sal1)

        x_out = F.interpolate(x_out1, size=cnn_stem.size()[2:], mode='bilinear')
        x_out = self.wf5(x_out, cnn_stem)

        x = self.segmentation_head(x_out)
        x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=True)
        if self.training:
            sal1 = self.aux_head1(self.S1(x_out1), h, w)
            sal2 = self.aux_head2(self.S2(x_out2), h, w)
            sal3 = self.aux_head3(self.S3(x_out3), h, w)
            sal4 = self.aux_head4(self.S4(x_out4), h, w)
            return x, sal1, sal2, sal3, sal4
        return x

    def init_weight(self):
        for m in self.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class AFA(nn.Module):
    def __init__(self, decode_channels=64, dropout=0.1, backbone_name='swsl_resnet18',
                 pretrained=False, num_classes=6, in_chans=3):
        super().__init__()

        self.backbone = timm.create_model(
            backbone_name, features_only=True, output_stride=32,
            out_indices=(1, 2, 3, 4), pretrained=pretrained, in_chans=in_chans)

        encoder_channels = self.backbone.feature_info.channels()
        self.decoder = Decoder(encoder_channels, decode_channels, dropout, num_classes,
                               in_chans=in_chans)

    def forward(self, x):
        h, w = x.size()[-2:]
        res1, res2, res3, res4 = self.backbone(x)
        if self.training:
            x, s1, s2, s3, s4 = self.decoder(x, res1, res2, res3, res4, h, w)
            return x, s1, s2, s3, s4
        x = self.decoder(x, res1, res2, res3, res4, h, w)
        return x


# [适配] 便于按模型名导入; 官方类名仍为 AFA
AfaMamba = AFA
