import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module): #simple resnet style residual block
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = F.relu(out, inplace=True)

        return out


class EmbeddingNet(nn.Module):
    def __init__(self, embedding_dim=128): #embedding dim 128 cause 256 takes too long to train
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3, bias=False) #1x256x256 -> 32x128x128
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1) #32x64x64
        self.layer1 = self._make_layer(32, 32, num_blocks=2, stride=1) #32x64x64
        self.layer2 = self._make_layer(32, 64, num_blocks=2, stride=2) #64x32x32
        self.layer3 = self._make_layer(64, 128, num_blocks=2, stride=2) #128x16x16
        self.layer4 = self._make_layer(128, 256, num_blocks=2, stride=2) #256x8x8
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1)) # 256x1x1
        self.fc = nn.Linear(256, embedding_dim)

    def _make_layer(self, in_channels, out_channels, num_blocks, stride): #first block may downsample?
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride=stride))
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)
        x = self.pool1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = F.normalize(x, p=2, dim=1)
        return x


class SiameseNet(nn.Module): #shares embeddingnet for both inputs
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.embedding_net = EmbeddingNet(embedding_dim=embedding_dim)
    def forward(self, img1, img2):
        f1 = self.embedding_net(img1)
        f2 = self.embedding_net(img2)
        return f1, f2
