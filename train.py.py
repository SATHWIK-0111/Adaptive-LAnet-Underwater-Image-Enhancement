import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
import argparse
import os
import csv
from dataloader_corrected import TrainDataSet
from model import LANet, Laplace
from PerceptualLoss import LossNetwork, CombinedLoss
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio


# ------------------------------
# Load VGG19 locally or download online
# ------------------------------
def load_vgg19_local(path, device):
    try:
        if os.path.exists(path):
            print(f"📂 Found local VGG19 weights at: {path}")
            state_dict = torch.load(path, map_location=device)
            vgg19 = models.vgg19()
            vgg19.load_state_dict(state_dict)
            vgg19 = vgg19.features[:36].to(device).eval()
            for param in vgg19.parameters():
                param.requires_grad = False
            print("✅ Loaded VGG19 from local path")
        else:
            print("⚠️ Local VGG19 path not found. Downloading from torchvision...")
            vgg19 = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
            vgg19 = vgg19.features[:36].to(device).eval()
            for param in vgg19.parameters():
                param.requires_grad = False
            print("✅ Downloaded and loaded pretrained VGG19 successfully")
        return vgg19
    except Exception as e:
        print(f"⚠️ Could not load VGG19 locally ({e}), attempting online download...")
        try:
            vgg19 = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
            vgg19 = vgg19.features[:36].to(device).eval()
            for param in vgg19.parameters():
                param.requires_grad = False
            print("✅ Downloaded and loaded pretrained VGG19 successfully after fallback")
            return vgg19
        except Exception as e2:
            print(f"❌ Failed to download VGG19 as well: {e2}")
            return None


# ------------------------------
# Training Function
# ------------------------------
def train(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform_list = [transforms.Resize((config.resize, config.resize)), transforms.ToTensor()]
    tsfms = transforms.Compose(transform_list)

    train_dataset = TrainDataSet(config.train_input, config.train_label, tsfms)
    val_dataset = TrainDataSet(config.val_input, config.val_label, tsfms)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)

    print(f"Training on {len(train_dataset)} samples, validating on {len(val_dataset)} samples for {config.num_epochs} epochs")

    # ------------------------------
    # Model, Optimizer, Losses
    # ------------------------------
    model = LANet(blocks=20).to(device)
    laplace = Laplace().to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.lr)
    scaler = torch.cuda.amp.GradScaler()

    # Perceptual network
    vgg_model = load_vgg19_local(config.vgg_path, device)
    perceptual_net = LossNetwork(vgg_model=None, use_vgg19=True, loss_type="mse", vgg_path=config.vgg_path, device=device).to(device)
    perceptual_net.eval()
    combined_loss = CombinedLoss(perceptual_net=perceptual_net, lambda_l1=1.0, lambda_perc=0.0).to(device)

    # Metrics
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)

    best_val_psnr = -1.0
    all_val_psnrs = []

    # ------------------------------
    # Resume from checkpoint if provided
    # ------------------------------
    start_epoch = 1
    if config.resume_checkpoint and os.path.exists(config.resume_checkpoint):
        print(f"🔄 Resuming from checkpoint: {config.resume_checkpoint}")
        checkpoint = torch.load(config.resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1

        best_model_path = "/kaggle/input/upgrade3/LANet_Project/checkpoints/best_model.pth"
        if os.path.exists(best_model_path):
            best_ckpt = torch.load(best_model_path, map_location=device)
            best_val_psnr = best_ckpt.get('val_psnr', -1.0)
            print(f"✅ Found previous best model with Val PSNR = {best_val_psnr:.4f}")
        else:
            best_val_psnr = checkpoint.get('val_psnr', -1.0)
            print(f"⚠️ best_model.pth not found, using last checkpoint PSNR = {best_val_psnr:.4f}")

        print(f"Resumed from epoch {checkpoint['epoch']} | Starting from epoch {start_epoch}")
    else:
        print("🚀 Starting fresh training")
    # ------------------------------
    # Training Loop
    # ------------------------------
    no_improve_epochs = 0

    for epoch in range(start_epoch, config.num_epochs + 1):
        model.train()
        total_loss, total_ssim, total_psnr = 0, 0, 0

        for input_img, label_img in train_loader:
            input_img, label_img = input_img.to(device), label_img.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast(device_type='cuda'):
                generate_img, _ = model(input_img)
                generate_img = generate_img.clamp(0.0, 1.0)
                label_img = label_img.clamp(0.0, 1.0)

                # Warm-up: add perceptual loss only after epoch 10
                if epoch > 10:
                    combined_loss.lambda_perc = 0.05
                else:
                    combined_loss.lambda_perc = 0.0

                total_batch_loss = combined_loss(generate_img, label_img)

            scaler.scale(total_batch_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += total_batch_loss.item()
            total_ssim += ssim_metric(generate_img.float(), label_img).item()
            total_psnr += psnr_metric(generate_img.float(), label_img).item()

        # ------------------------------
        # Validation
        # ------------------------------
        model.eval()
        val_psnr_total, val_ssim_total = 0, 0
        with torch.no_grad():
            for val_input, val_label in val_loader:
                val_input, val_label = val_input.to(device), val_label.to(device)
                val_output, _ = model(val_input)
                val_output = val_output.clamp(0.0, 1.0)
                val_psnr_total += psnr_metric(val_output.float(), val_label).item()
                val_ssim_total += ssim_metric(val_output.float(), val_label).item()

        avg_loss = total_loss / len(train_loader)
        avg_train_psnr = total_psnr / len(train_loader)
        avg_train_ssim = total_ssim / len(train_loader)
        avg_val_psnr = val_psnr_total / len(val_loader)
        avg_val_ssim = val_ssim_total / len(val_loader)
        all_val_psnrs.append(avg_val_psnr)

        print(f"Epoch [{epoch}/{config.num_epochs}] | "
              f"Loss: {avg_loss:.4f} | Train PSNR: {avg_train_psnr:.4f} | Train SSIM: {avg_train_ssim:.4f} | "
              f"Val PSNR: {avg_val_psnr:.4f} | Val SSIM: {avg_val_ssim:.4f}")

        # ------------------------------
        # Save best model
        # ------------------------------
        no_improve_epochs += 1
        if avg_val_psnr > best_val_psnr:
            best_val_psnr = avg_val_psnr
            no_improve_epochs = 0
            print(f"🌟 Best model updated at epoch {epoch} with Val PSNR={avg_val_psnr:.4f}")
            best_path = f"{config.snapshots_folder}/best_model.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'train_psnr': avg_train_psnr,
                'train_ssim': avg_train_ssim,
                'val_psnr': avg_val_psnr,
                'val_ssim': avg_val_ssim
            }, best_path)

        # Halve LR if 10 epochs passed since last improvement
        if no_improve_epochs >= 15:
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.5
            print(f"🔻 LR halved to {param_group['lr']:.10f} after {no_improve_epochs} epochs without improvement")
            no_improve_epochs = 0

        # ------------------------------
        # Save checkpoints
        # ------------------------------
        os.makedirs(config.snapshots_folder, exist_ok=True)
        ckpt_path = f"{config.snapshots_folder}/model_epoch_{epoch}.pth"
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
            'train_psnr': avg_train_psnr,
            'train_ssim': avg_train_ssim,
            'val_psnr': avg_val_psnr,
            'val_ssim': avg_val_ssim
        }, ckpt_path)

        # ------------------------------
        # Log metrics to CSV
        # ------------------------------
        log_path = os.path.join(config.snapshots_folder, "metrics_log.csv")
        file_exists = os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["epoch", "train_loss", "train_psnr", "train_ssim", "val_psnr", "val_ssim"])
            writer.writerow([epoch, avg_loss, avg_train_psnr, avg_train_ssim, avg_val_psnr, avg_val_ssim])

    avg_val_psnr_all = sum(all_val_psnrs) / len(all_val_psnrs)
    print(f"\n📊 Average Validation PSNR over {len(all_val_psnrs)} epochs = {avg_val_psnr_all:.4f}")
    print("✅ Training completed!")


# ------------------------------
# CLI Arguments
# ------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--num_epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--resize', type=int, default=256)
    parser.add_argument('--snapshots_folder', type=str, default="/kaggle/working/LANet_Project/checkpoints/")
    parser.add_argument('--train_input', type=str, default="/kaggle/input/uieb-py3-8-rft-dataset/UIEB py3.8 RFT dataset/UIEB py3.8 RFT dataset/trainA")
    parser.add_argument('--train_label', type=str, default="/kaggle/input/uieb-py3-8-rft-dataset/UIEB py3.8 RFT dataset/UIEB py3.8 RFT dataset/trainB")
    parser.add_argument('--val_input', type=str, default="/kaggle/input/uieb-py3-8-rft-dataset/UIEB py3.8 RFT dataset/UIEB py3.8 RFT dataset/valA")
    parser.add_argument('--val_label', type=str, default="/kaggle/input/uieb-py3-8-rft-dataset/UIEB py3.8 RFT dataset/UIEB py3.8 RFT dataset/valB")
    parser.add_argument('--vgg_path', type=str, default="/kaggle/input/vgg19-weights/vgg19-dcbb9e9d.pth")
    parser.add_argument('--resume_checkpoint', type=str, default="", help="Path to checkpoint file to resume training")
    config = parser.parse_args()
    train(config)

