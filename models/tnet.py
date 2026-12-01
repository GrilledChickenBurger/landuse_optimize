"""
TNet 官方实现 + 本项目最小适配

来源仓库: https://github.com/daichengqian/TNet
来源文件: geoseg/models/TNET.py
提交版本: 5bdccb5f8ef71cfa4f56582e27b17bee0e978ff5 (2025-07-31)
论文: TNet: Terrace Convolutional Decoder Network for Remote Sensing Image Semantic Segmentation

说明:
- 网络结构、Decoder 前向、初始化方式与官方一致; 官方类名 TNET 保持不变。
- 仅做接入本项目所需的最小适配, 每处用 "[适配]" 标记:
  1. 新增 in_chans 参数并透传给 timm backbone, 以支持本项目 10 通道输入。
  2. 新增 pretrained 可由配置控制; 本项目从零训练且 10 通道无对应预训练权重, 配置中设为 False。
  3. 移除官方仅用于 FLOPs/可视化演示的未使用依赖 (einops / fvcore / torchinfo / thop)
     及 __main__ 演示块, 不影响网络与前向。
- 官方损失函数 (SoftCrossEntropyLoss(smooth=0.05) + DiceLoss(smooth=0.05), 权重 1:1)
  在 utils/training_utils.py 的 cal_loss_tnet 中按二分类单通道口径等价实现。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import timm

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, norm_layer=nn.BatchNorm2d, bias=False):
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels),
            nn.ReLU6()
        )


class Conv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, bias=False):
        super(Conv, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2)
        )

class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, bias=False,
                 norm_layer=None, act_layer=None, **kwargs):
        super(BasicConv2d, self).__init__()
        layers = [nn.Conv2d(in_channels, out_channels,
                            kernel_size=kernel_size, stride=stride, padding=padding, bias=bias, **kwargs)]
        if norm_layer is not None:
            layers.append(norm_layer(out_channels))
        if act_layer is not None:
            layers.append(act_layer())

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        x = self.block(x)
        return x
    
class BasicDeconv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False,
                 norm_layer=None, act_layer=None, **kwargs):
        super(BasicDeconv2d, self).__init__()
        layers = [nn.ConvTranspose2d(in_channels, out_channels,
                                     kernel_size=kernel_size, stride=stride, padding=padding, bias=bias, **kwargs)]
        if norm_layer is not None:
            layers.append(norm_layer(out_channels))
        if act_layer is not None:
            layers.append(act_layer())

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        x = self.block(x)
        return x

class Decoder(nn.Module):
    def __init__(self,
                 encoder_channels=(64, 128, 256, 512),
                 decode_channels=64,
                 dropout=0.1,
                 window_size=8,
                 num_classes=6):
        super(Decoder, self).__init__()


        self.segmentation_head = nn.Sequential(ConvBNReLU(encoder_channels[-4], decode_channels),
                                               nn.Dropout2d(p=dropout, inplace=True),
                                               Conv(decode_channels, num_classes, kernel_size=1))
        
        self.conv32_16 = nn.Sequential(nn.ConvTranspose2d(encoder_channels[-1], encoder_channels[-2], 3, padding=1, output_padding=1, stride=2, bias=False),
                                        nn.BatchNorm2d(encoder_channels[-2]))
        self.conv16 = BasicConv2d(encoder_channels[-2], encoder_channels[-2], 3, 1, 1, norm_layer=nn.BatchNorm2d)

        self.conv16_8 = nn.Sequential(nn.ConvTranspose2d(encoder_channels[-2], encoder_channels[-3], 3, padding=1, output_padding=1, stride=2, bias=False),
                                        nn.BatchNorm2d(encoder_channels[-3]))
        self.conv8 = BasicConv2d(encoder_channels[-3], encoder_channels[-3], 3, 1, 1, norm_layer=nn.BatchNorm2d)

        self.conv8_4 = nn.Sequential(nn.ConvTranspose2d(encoder_channels[-3], encoder_channels[-4], 3, padding=1, output_padding=1, stride=2, bias=False),
                                        nn.BatchNorm2d(encoder_channels[-4]))
        self.conv4 = BasicConv2d(encoder_channels[-4], encoder_channels[-4], 3, 1, 1, norm_layer=nn.BatchNorm2d)

        self.init_weight()

    def forward(self, res1, res2, res3, res4, h, w):

        conv16 = F.relu6(self.conv16(res3) + self.conv32_16(res4), inplace=True)
        conv8 = F.relu6(self.conv8(res2) + self.conv16_8(conv16), inplace=True)
        x = F.relu6(self.conv4(res1) + self.conv8_4(conv8), inplace=True)
        x = self.segmentation_head(x)
        x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)

        return x     

    def init_weight(self):
        for m in self.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class TNET(nn.Module):
    def __init__(self,
                 decode_channels=64,
                 dropout=0.1,
                 backbone_name='swsl_resnet18',
                 pretrained=True,
                 window_size=8,
                 num_classes=6,
                 in_chans=3
                 ):
        super().__init__()

        if backbone_name == "swsl_resnet18":
            self.backbone = timm.create_model(backbone_name, features_only=True, output_stride=32,
                                            out_indices=(1, 2, 3, 4), pretrained=pretrained, in_chans=in_chans)
        elif backbone_name == 'convnext_base':
            self.backbone = timm.create_model(backbone_name, features_only=True, output_stride=32,
                                            out_indices=(0, 1, 2, 3), pretrained=pretrained, in_chans=in_chans)   
        elif backbone_name == 'efficientnet_b0.ra_in1k':
            self.backbone = timm.create_model(backbone_name, features_only=True, output_stride=32,
                                            out_indices=(1, 2, 3, 4), pretrained=pretrained, in_chans=in_chans)   
        elif backbone_name == 'tiny_vit_21m_512.dist_in22k_ft_in1k':
            self.backbone = timm.create_model(backbone_name, features_only=True, 
                                            out_indices=(0, 1, 2, 3), pretrained=pretrained, in_chans=in_chans)   
        elif backbone_name == 'mobilenetv2_100':
            self.backbone = timm.create_model(backbone_name, features_only=True, output_stride=32,
                                            out_indices=(1, 2, 3, 4), pretrained=pretrained, in_chans=in_chans)   
        elif backbone_name == 'efficientnetv2_rw_s':
            self.backbone = timm.create_model(backbone_name, features_only=True, output_stride=32,
                                            out_indices=(1, 2, 3, 4), pretrained=pretrained, in_chans=in_chans)   
        # state_dict = torch.load('backbone_bin/pytorch_model.bin')
        # msg = self.backbone.load_state_dict(state_dict, strict=False)
        # print('[INFO] ', msg)
        encoder_channels = self.backbone.feature_info.channels()
        print(encoder_channels)
        self.decoder = Decoder(encoder_channels, decode_channels, dropout, window_size, num_classes)


    def forward(self, x):
        h, w = x.size()[-2:]
        res1, res2, res3, res4 = self.backbone(x)

        #guide 1/4 64
        #res1 1/4 size 64
        #res2 1/8 size 128
        #res3 1/16 size 256 
        #res4 1/32 size 512
        x = self.decoder(res1, res2, res3, res4, h, w)
        return x


# [适配] 便于按模型名导入; 官方类名仍为 TNET
TNet = TNET