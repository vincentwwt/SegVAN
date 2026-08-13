import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone_van import van_b3

class ConvBNReLU(nn.Module):
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1, *args, **kwargs):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(in_chan,
                              out_chan,
                              kernel_size=ks,
                              stride=stride,
                              padding=padding,
                              bias=False)
        self.bn = nn.BatchNorm2d(out_chan)
        self.relu = nn.ReLU(inplace=True)
        self.init_weight()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)

class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x

        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_w * a_h

        return out


class FAFM(nn.Module):

    def __init__(self,in_channels=[64,128,320,512],decode_channerls = 256):
        super(FAFM, self).__init__()

        c1_in_channels, c2_in_channels, c3_in_channels, c4_in_channels = in_channels


        self.cov32 = ConvBNReLU(c4_in_channels, decode_channerls, ks=3, stride=1, padding=1)

        self.cov16 = ConvBNReLU(c3_in_channels, decode_channerls, ks=3, stride=1, padding=1)

        self.cov8 = ConvBNReLU(c2_in_channels, decode_channerls, ks=3, stride=1, padding=1)

        self.cov4 = ConvBNReLU(c1_in_channels, decode_channerls, ks=3, stride=1, padding=1)

        self.conv_avg = ConvBNReLU(c4_in_channels, decode_channerls, ks=1, stride=1, padding=0)


    def forward(self, inputs):

        c1, c2, c3, c4 = inputs
        avg = torch.mean(c4, dim=(2, 3), keepdim=True)

        c4 =self.cov32(c4)+self.conv_avg(avg)
        c4 = F.interpolate(c4, size=(c1.size(2),c1.size(3)), mode='bilinear', align_corners=False)


        c3 = self.cov16(c3)
        c3 = F.interpolate(c3, size=(c1.size(2), c1.size(3)), mode='bilinear', align_corners=False)


        c2 = self.cov8(c2)
        c2 = F.interpolate(c2, size=(c1.size(2),c1.size(3)), mode='bilinear', align_corners=False)

        c1 = self.cov4(c1)

        c = c1 + c2 + c3 + c4

        return c


class Seghead(nn.Module):
    def __init__(self, num_classes=6, decode_channels = 256, dropout_ratio=0.1):
        super(Seghead, self).__init__()

        self.linear_pred = nn.Conv2d(decode_channels, num_classes, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout_ratio)

    def forward(self,x):

        _, _, h, w = x.shape
        x = self.dropout(x)
        x = self.linear_pred(x)
        x = F.interpolate(x, size=(h * 4, w * 4), mode='bilinear', align_corners=False)

        return x


class SegVAN(nn.Module):
    def __init__(self, num_classes=6, phi='s', pretrained_backbone=True):
        super(SegVAN, self).__init__()

        self.in_channels = [64, 128, 320, 512]

        self.embedding_dim=256

        self.backbone = van_b3(pretrained=pretrained_backbone)

        self.fafm =FAFM(in_channels=self.in_channels, decode_channerls=self.embedding_dim)

        self.att = CoordAtt(self.embedding_dim, self.embedding_dim)

        self.head = Seghead(num_classes, self.embedding_dim)

    def forward(self, inputs):

        x = self.backbone.forward(inputs)

        x= self.fafm(x)

        x = self.att(x)

        x = self.head(x)

        return x


if __name__ =="__main__":

    device = torch.device("cuda:0")

    x = torch.randn((4,3,512,512)).to(device)

    model = SegVAN(pretrained_backbone=True).to(device)

    for key ,value in model.named_children():
        print(key)

    out = model(x)
    print(out.shape)
