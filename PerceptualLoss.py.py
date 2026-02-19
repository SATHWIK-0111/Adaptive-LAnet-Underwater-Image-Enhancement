import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import os

# -------------------------
# Perceptual Loss using VGG features
# -------------------------
class LossNetwork(nn.Module):
    """
    Wraps VGG feature extractor for perceptual loss.
    - Clamps input to [0,1] (for stability)
    - Uses weighted layer averaging (early layers weighted more)
    - Falls back to L1 if VGG unavailable
    """
    def __init__(self, vgg_model=None, use_vgg19=True, loss_type="mse", vgg_path=None, device='cpu'):
        super(LossNetwork, self).__init__()
        self.device = device

        if vgg_model is None:
            try:
                if use_vgg19:
                    vgg_model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features[:36]
                else:
                    vgg_model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features[:16]
            except Exception as e:
                print(f"⚠️ Could not load pretrained VGG from torchvision: {e}")
                if vgg_path is not None and os.path.exists(vgg_path):
                    try:
                        state_dict = torch.load(vgg_path, map_location='cpu')
                        vgg_full = models.vgg19()
                        vgg_full.load_state_dict(state_dict)
                        vgg_model = vgg_full.features[:36]
                        print("✓ Loaded VGG from local file:", vgg_path)
                    except Exception as e2:
                        print("⚠️ Failed to load local VGG:", e2)
                        vgg_model = None
                else:
                    vgg_model = None

        self.vgg_layers = vgg_model
        self.loss_type = loss_type

        if self.vgg_layers is not None:
            for param in self.vgg_layers.parameters():
                param.requires_grad = False
            self.vgg_layers.eval()  # ensure deterministic inference
            self.layer_name_mapping = {
                '4': "relu1_2",
                '9': "relu2_2",
                '18': "relu3_3",
                '27': "relu4_2"
            }
        else:
            self.layer_name_mapping = {}

        # ImageNet normalization for VGG input
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    def normalize(self, x):
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def output_features(self, x):
        if self.vgg_layers is None:
            return [x]
        x = self.normalize(x)
        output = {}
        for name, module in self.vgg_layers._modules.items():
            x = module(x)
            if name in self.layer_name_mapping:
                output[self.layer_name_mapping[name]] = x
        return list(output.values())

    def forward(self, dehaze, gt):
        # ✅ Clamp predictions and targets to avoid over/underflow
        dehaze = dehaze.clamp(0.0, 1.0)
        gt = gt.clamp(0.0, 1.0)

        if self.vgg_layers is None:
            return F.l1_loss(dehaze, gt)

        dehaze_features = self.output_features(dehaze)
        gt_features = self.output_features(gt)

        loss = []
        for df, gf in zip(dehaze_features, gt_features):
            if self.loss_type == "mse":
                loss.append(F.mse_loss(df, gf))
            else:
                loss.append(F.l1_loss(df, gf))

        # ✅ Weighted average: early layers (edges/textures) have more influence
        weights = [1.0, 0.8, 0.6, 0.4]
        weighted = [l * w for l, w in zip(loss, weights[:len(loss)])]
        return sum(weighted) / sum(weights[:len(loss)])


# -------------------------
# CombinedLoss helper
# -------------------------
class CombinedLoss(nn.Module):
    """
    Combined loss: lambda_l1 * L1 + lambda_perc * PerceptualLoss
    If VGG/perceptual not available it uses only L1.
    """
    def __init__(self, perceptual_net: LossNetwork = None, lambda_l1=1.0, lambda_perc=0.0, device='cpu'):
        super(CombinedLoss, self).__init__()
        self.l1 = nn.L1Loss()
        self.perc = perceptual_net
        self.lambda_l1 = lambda_l1
        self.lambda_perc = lambda_perc
        self.device = device

    def forward(self, output, target):
        output = output.clamp(0.0, 1.0)
        target = target.clamp(0.0, 1.0)

        loss = self.lambda_l1 * self.l1(output, target)
        if self.perc is not None and self.lambda_perc > 0:
            perc_loss = self.perc(output, target)
            loss = loss + self.lambda_perc * perc_loss
        return loss

