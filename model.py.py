import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------
# Laplace Edge Detector (fixed weights, same size output)
# ------------------------------
class Laplace(nn.Module):
    def __init__(self, keep_size: bool = True):
        super().__init__()
        pad = 1 if keep_size else 0
        self.conv1 = nn.Conv2d(3, 1, 3, stride=1, padding=pad, bias=False)
        with torch.no_grad():
            # weight shape: [out_c=1, in_c=3, kH=3, kW=3]
            kernel = torch.ones(1, 3, 3, 3)
            kernel[:, :, 1, 1] = -8
            self.conv1.weight.copy_(kernel)
        for p in self.parameters():
            p.requires_grad = False  # keep edge filter fixed

    def forward(self, x):
        return self.conv1(x)

# ------------------------------
# Utility: Channel-wise LayerNorm via GroupNorm(1,C)
# For image restoration, avoid InstanceNorm (it can wash contrast).
# ------------------------------
class ChanLN(nn.GroupNorm):
    def __init__(self, ch: int):
        super().__init__(num_groups=1, num_channels=ch, eps=1e-6, affine=True)

# ------------------------------
# Pixel Attention
# ------------------------------
class PALayer(nn.Module):
    def __init__(self, channel: int):
        super().__init__()
        self.PA = nn.Sequential(
            nn.Conv2d(channel, channel // 8, 3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            ChanLN(channel // 8),
            nn.Conv2d(channel // 8, 1, 3, padding=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.PA(x)

# ------------------------------
# Channel Attention
# ------------------------------
class CALayer(nn.Module):
    def __init__(self, channel: int):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.CA = nn.Sequential(
            nn.Conv2d(channel, channel // 8, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channel // 8, channel, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        y = self.avg_pool(x)
        return x * self.CA(y)

# ------------------------------
# Residual Dense Block (stable, local feature booster)
# ------------------------------
class RDB(nn.Module):
    def __init__(self, in_ch: int, growth: int = 32, layers: int = 4):
        super().__init__()
        self.layers = nn.ModuleList()
        c_in = in_ch
        for _ in range(layers):
            self.layers.append(nn.Conv2d(c_in, growth, 3, padding=1, bias=True))
            c_in += growth
        self.lff = nn.Conv2d(c_in, in_ch, 1, bias=True)

    def forward(self, x):
        feats = x
        for conv in self.layers:
            out = F.leaky_relu(conv(feats), negative_slope=0.2, inplace=True)
            feats = torch.cat([feats, out], dim=1)
        return self.lff(feats) + x

# ------------------------------
# Basic Block: dual attention + residual
# ------------------------------
class Block(nn.Module):
    def __init__(self, dim: int, kernel_size: int):
        super().__init__()
        p = kernel_size // 2
        self.conv1 = nn.Conv2d(dim, dim, kernel_size, padding=p, bias=True)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size, padding=p, bias=True)
        self.calayer = CALayer(dim)
        self.palayer = PALayer(dim)
        self.res_scale = 0.1

    def forward(self, x):
        res = self.conv1(x)
        res = self.calayer(res) + self.palayer(res)
        res = self.conv2(res)
        return x + self.res_scale * res

# ------------------------------
# Group Structure: stack of Blocks
# ------------------------------
class GS(nn.Module):
    def __init__(self, dim: int, kernel_size: int, blocks: int = 20):
        super().__init__()
        self.gs = nn.Sequential(*[Block(dim, kernel_size) for _ in range(blocks)])

    def forward(self, x):
        return self.gs(x)

# ------------------------------
# Branch stem
# ------------------------------
class Branch(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, bias: bool = True):
        super().__init__()
        p = kernel_size // 2
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=p, bias=bias)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=p, bias=bias)
        self.relu = nn.LeakyReLU(0.2, inplace=True)
        self.norm = ChanLN(out_channels)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x2 = self.relu(x2)
        x2 = self.norm(x2)
        x2 = self.conv2(x2)
        return x1, x2

# ------------------------------
# LANet++ (stable high-PSNR)
#  - Removes InstanceNorm (uses channel-wise LN)
#  - Adds RDB before final recon
#  - Adds global residual: predict residual over input (improves PSNR)
#  - Keeps multi-branch + attention groups
# ------------------------------
class LANet(nn.Module):
    def __init__(self, gps: int = 3, blocks: int = 20, dim: int =96, kernel_size: int = 3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.gps = gps

        # Branches
        self.branch3 = Branch(3, dim, 3)
        self.branch5 = Branch(3, dim, 5)
        self.branch7 = Branch(3, dim, 7)

        # Group Structures
        self.g1 = GS(dim, kernel_size, blocks)
        self.g2 = GS(dim, kernel_size, blocks)
        self.g3 = GS(dim, kernel_size, blocks)

        # Fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(dim * gps, dim, 3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            ChanLN(dim),
            nn.Conv2d(dim, gps, 1, bias=True),
            nn.Sigmoid(),
        )

        # RDB before reconstruction
        self.rdb = RDB(dim, growth=32, layers=4)

        # Final conv produces residual (3ch)
        self.recon = nn.Conv2d(dim, 3, 1, bias=True)

        # Laplace edge map
        self.laplace = Laplace(keep_size=True)

    def forward(self, x):
        # Multi-branch stems
        x11, x1 = self.branch3(x)
        x22, x2 = self.branch5(x)
        x33, x3 = self.branch7(x)

        # Fusion weights
        w = self.fusion(torch.cat([x1, x2, x3], dim=1))
        w = torch.split(w, 1, dim=1)
        x4 = w[0] * x1 + w[1] * x2 + w[2] * x3

        # Hierarchical processing with gating
        res1 = self.g1(x4)
        x5 = self.avg_pool(x4)
        res1 = x5 * res1 + x33

        res2 = self.g2(res1)
        x6 = self.avg_pool(res1)
        res2 = x6 * res2 + x22

        res3 = self.g3(res2)
        x7 = self.avg_pool(res2)
        res3 = x7 * res3 + x11

        # Local feature boost + reconstruction as residual
        res3 = self.rdb(res3)
        residual = self.recon(res3)
        out = x + residual  # global residual learning

        # Edge map on clamped output
        edge_map = self.laplace(out.clamp(0.0, 1.0))
        return out, edge_map

# ------------------------------
# Quick test
# ------------------------------
if __name__ == "__main__":
    model = LANet(blocks=20, dim=96)
    x = torch.randn(1, 3, 128, 128)
    out, edge = model(x)
    print("Output:", out.shape, "Edge map:", edge.shape)
    print("Total parameters:", sum(p.numel() for p in model.parameters())/1e6, "M")

