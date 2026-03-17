import math
from dataclasses import dataclass
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


#Resnet18 implementation from scratch cause I'm not sure if I'm allowed to use models.resnet18() from torchvision
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out=F.relu(self.bn1(self.conv1(x)))
        out=self.bn2(self.conv2(out))
        out+=self.shortcut(x)
        out=F.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=1000):
        super(ResNet, self).__init__()
        self.in_planes = 64
        self.conv1= nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1= nn.BatchNorm2d(64)
        self.relu= nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1= self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2= self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3= self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4= self._make_layer(block, 512, num_blocks[3], stride=2)
        self.avgpool= nn.AdaptiveAvgPool2d((1, 1))
        self.fc= nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out= self.conv1(x)
        out= self.bn1(out)
        out= self.relu(out)
        out= self.maxpool(out)
        out= self.layer1(out)
        out= self.layer2(out)
        out= self.layer3(out)
        out= self.layer4(out)
        out= self.avgpool(out)
        out= torch.flatten(out, 1)
        out= self.fc(out)
        return out


def resnet18_scratch():
    return ResNet(BasicBlock, [2, 2, 2, 2])

class RadialSpectrum(nn.Module):
    def __init__(self, h:int=256, w:int=256, n_bins:int=64, eps:float=1e-8):
        super().__init__()
        self.h = h
        self.w = w
        self.n_bins = n_bins
        self.eps = eps



        freq_width=w//2+1
        xfreq=torch.linspace(0.0, 0.5, steps=freq_width)[None, :].expand(h, freq_width) #0.0 left, 0.5 right
        yfreq=torch.linspace(-0.5, 0.5, steps=h)[:, None].expand(h, freq_width) #-0.5 top, 0.5 bot
        rdist=torch.sqrt(xfreq*xfreq+yfreq*yfreq)
        rdist=rdist/(rdist.max() + 1e-12) #normalize


        bin_idx = torch.clamp((rdist * (n_bins-1)).long(), 0, n_bins-1)
        flat_idx = bin_idx.reshape(-1)
        counts = torch.bincount(flat_idx, minlength=n_bins).float().clamp_min(1.0)
        #Should've paid more attention in that signals class


        self.register_buffer("bin_idx", flat_idx, persistent=False)
        self.register_buffer("bin_counts", counts, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        X = torch.fft.rfft2(x, norm="ortho")
        mag = torch.abs(X)
        pwr = torch.log1p(mag * mag)
        pwr = pwr.squeeze(1)
        flat = pwr.reshape(B, -1)



        out = flat.new_zeros((B, self.n_bins))
        out.scatter_add_(1, self.bin_idx.unsqueeze(0).expand(B, -1), flat)
        out = out/self.bin_counts.unsqueeze(0)
        out = out-out.mean(dim=1, keepdim=True)
        out = out/(out.std(dim=1, keepdim=True)+self.eps)
        return out



def img_stats(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor: #calculates mean, std dev, skewness, kurtosis
    B=x.shape[0]
    v=x.view(B, -1)
    mean=v.mean(dim=1, keepdim=True)
    std=v.std(dim=1, keepdim=True).clamp_min(eps)
    z=(v-mean)/std
    skew=(z**3).mean(dim=1, keepdim=True)
    krt=(z**4).mean(dim=1, keepdim=True) - 3.0
    return torch.cat([mean, std, skew, krt], dim=1)


class RNNoise(nn.Module):
    def __init__(self):
        super().__init__()
        m = resnet18_scratch()
        m.conv1=nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False) #1 channel means higher resolution preservation
        m.maxpool=nn.Identity()
        self.feature_dim=m.fc.in_features
        m.fc=nn.Identity()
        self.backbone=m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)  



@dataclass
class SiameseCfg:
    h:int=256
    w:int=256
    n_freq_bins:int=64
    use_moments:bool=True
    freq_mlp_dim:int=128
    emb_dim:int=512
    head_hidden:int=512
    dropout:float=0.5


class FreqAwareSiamese(nn.Module):
    def __init__(self, cfg: SiameseCfg = SiameseCfg()):
        super().__init__()
        self.cfg = cfg

        self.spatial = RNNoise() #extracting pixel patterns
        self.freq = RadialSpectrum(h=cfg.h, w=cfg.w, n_bins=cfg.n_freq_bins) #extracts frequency features

        self.freq_mlp = nn.Sequential(
            nn.LayerNorm(cfg.n_freq_bins),
            nn.Linear(cfg.n_freq_bins, cfg.freq_mlp_dim),
            nn.GELU(),
            nn.Linear(cfg.freq_mlp_dim, cfg.freq_mlp_dim),
            nn.GELU(),
        )


        moment_dim = 4 if cfg.use_moments else 0
        fuse_in = self.spatial.feature_dim + cfg.freq_mlp_dim + moment_dim #get total size
        self.fuse = nn.Sequential(
            nn.LayerNorm(fuse_in),
            nn.Linear(fuse_in, cfg.emb_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.emb_dim, cfg.emb_dim),
        )


        pair_in = cfg.emb_dim * 2 #2 cause we check 2 images
        self.head = nn.Sequential(
            nn.BatchNorm1d(pair_in),
            nn.Linear(pair_in, cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, 1),
        )

    def embed_one(self, x: torch.Tensor) -> torch.Tensor:
        s = self.spatial(x)
        f = self.freq(x)
        f = self.freq_mlp(f)
        if self.cfg.use_moments:
            m = img_stats(x)
            z = torch.cat([s, f, m], dim=1)
        else:
            z = torch.cat([s, f], dim=1)

        e = self.fuse(z)
        e = F.normalize(e, dim=1)
        return e

    def forward(
            self,
            img1: torch.Tensor,
            img2: torch.Tensor,
            embeddings: bool = False) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e1=self.embed_one(img1)
        e2=self.embed_one(img2)

        absdiff=torch.abs(e1-e2)
        prod=e1*e2
        pair=torch.cat([absdiff, prod], dim=1)
        logits = self.head(pair).squeeze(1)


        if embeddings:
            return logits, e1, e2
        return logits