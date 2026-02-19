import torch
import torchvision
from torchvision import transforms
import os
import argparse
from dataloader_corrected import TestDataSet
from model import LANet

def test(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    model = LANet(blocks=20).to(device)
    checkpoint = torch.load(config.snapshot_pth, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    # Image transforms
    tsfm = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])

    # Initialize dataset
    testset = TestDataSet(config.test_input, config.test_label, tsfm)
    test_dataloader = torch.utils.data.DataLoader(
        testset, batch_size=config.batch_size, shuffle=False, num_workers=0, pin_memory=False
    )

    os.makedirs(config.output_pth, exist_ok=True)
    print(f"Processing {len(testset)} test images...\n")

    # Inference loop
    idx = 0
    for batch in test_dataloader:
        imgs, _, basenames = batch
        imgs = imgs.to(device)

        with torch.no_grad():
            # AMP inference
            with torch.amp.autocast(device_type='cuda'):
                output, _ = model(imgs)
                gen = output

        # Save each image
        for b in range(gen.shape[0]):
            fname = basenames[b]
            single_img = gen[b].detach().cpu().clamp(0, 1)
            save_name = f"enh_{fname}"
            save_path = os.path.join(config.output_pth, save_name)
            torchvision.utils.save_image(single_img, save_path)
            idx += 1
            print(f"✅ Processed {idx}/{len(testset)} -> {save_name}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot_pth', type=str,
                        default="/kaggle/input/upgrade3/LANet_Project/checkpoints/best_model.pth")
    parser.add_argument('--output_pth', type=str,
                        default="/kaggle/working/LANet_Project/results/")
    parser.add_argument('--test_input', type=str,
                        default="/kaggle/input/uieb-py3-8-rft-dataset/UIEB py3.8 RFT dataset/UIEB py3.8 RFT dataset/valA")
    parser.add_argument('--test_label', type=str,
                        default="/kaggle/input/uieb-py3-8-rft-dataset/UIEB py3.8 RFT dataset/UIEB py3.8 RFT dataset/valB")
    parser.add_argument('--batch_size', type=int, default=1)  # <-- Added this
    config = parser.parse_args()

    test(config)

