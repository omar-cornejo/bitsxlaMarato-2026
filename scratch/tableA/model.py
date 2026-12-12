"""U-Net 2D compatible con el checkpoint de unet2d_v1."""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UNet2D(nn.Module):
    def __init__(self, in_ch=1, out_ch=12, base=32, dropout=0.1):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]

        self.down1 = DoubleConv(in_ch, c[0])
        self.down2 = DoubleConv(c[0], c[1])
        self.down3 = DoubleConv(c[1], c[2])
        self.down4 = DoubleConv(c[2], c[3], dropout=dropout)

        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2)
        self.conv3 = DoubleConv(c[2] * 2, c[2])

        self.up2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2)
        self.conv2 = DoubleConv(c[1] * 2, c[1])

        self.up1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2)
        self.conv1 = DoubleConv(c[0] * 2, c[0])

        self.out = nn.Conv2d(c[0], out_ch, 1)

    def forward(self, x):
        x1 = self.down1(x)
        x2 = self.down2(self.pool(x1))
        x3 = self.down3(self.pool(x2))
        x4 = self.down4(self.pool(x3))

        y = self.up3(x4)
        y = torch.cat([y, x3], dim=1)
        y = self.conv3(y)

        y = self.up2(y)
        y = torch.cat([y, x2], dim=1)
        y = self.conv2(y)

        y = self.up1(y)
        y = torch.cat([y, x1], dim=1)
        y = self.conv1(y)

        return self.out(y)


if __name__ == "__main__":
    x = torch.randn(1, 1, 256, 256)
    y = UNet2D()(x)
    print(y.shape)
