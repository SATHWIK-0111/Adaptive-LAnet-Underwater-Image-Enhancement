import torch
import glob
import os
from PIL import Image
from torchvision import transforms

# ---------------------------
# Utility to get training pairs
# ---------------------------
def get_train_list(water_img_pth, clear_img_pth):
    train_list = []
    water_img_lst = sorted(glob.glob(os.path.join(water_img_pth, '*')))
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.JPG', '.PNG')

    for img_path in water_img_lst:
        if os.path.isfile(img_path) and img_path.lower().endswith(valid_exts):
            img_file = os.path.basename(img_path)
            clear_img_path = os.path.join(clear_img_pth, img_file)

            if os.path.exists(clear_img_path):
                train_list.append([img_path, clear_img_path])
                continue

            name_without_ext = os.path.splitext(img_file)[0]
            for ext in valid_exts:
                potential_path = os.path.join(clear_img_pth, name_without_ext + ext)
                if os.path.exists(potential_path):
                    train_list.append([img_path, potential_path])
                    break

    print(f"✅ Found {len(train_list)} training pairs")
    return train_list


# ---------------------------
# Utility to get test image list
# ---------------------------
def get_test_list(test_img_pth):
    test_list = []
    test_img_lst = sorted(glob.glob(os.path.join(test_img_pth, '*')))
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.JPG', '.PNG')

    for img_path in test_img_lst:
        if os.path.isfile(img_path) and img_path.lower().endswith(valid_exts):
            img_file = os.path.basename(img_path)
            test_list.append((img_path, img_file))

    print(f"✅ Found {len(test_list)} test images in {test_img_pth}")
    return test_list


# ---------------------------
# Transform Definitions
# ---------------------------
def get_train_transform(size=256):
    """Transform pipeline for training with augmentations."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


def get_test_transform(size=256):
    """Transform pipeline for validation/testing (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


# ---------------------------
# Training Dataset
# ---------------------------
class TrainDataSet(torch.utils.data.Dataset):
    def __init__(self, water_img_pth, clear_img_pth, tsfm=None):
        super(TrainDataSet, self).__init__()
        self.train_lst = get_train_list(water_img_pth, clear_img_pth)
        self.tsfm = tsfm if tsfm else get_train_transform()
        print(f"📦 Total training examples: {len(self.train_lst)}")

    def __getitem__(self, index):
        water_img, clear_img = self.train_lst[index]
        water_image = Image.open(water_img).convert('RGB')
        clear_image = Image.open(clear_img).convert('RGB')
        return self.tsfm(water_image), self.tsfm(clear_image)

    def __len__(self):
        return len(self.train_lst)


# ---------------------------
# Validation / Test Dataset
# ---------------------------
class TestDataSet(torch.utils.data.Dataset):
    def __init__(self, test_input_pth, test_label_pth, tsfm=None):
        super(TestDataSet, self).__init__()
        self.input_lst = get_test_list(test_input_pth)
        self.label_lst = get_test_list(test_label_pth)
        self.tsfm = tsfm if tsfm else get_test_transform()
        print(f"📦 Total evaluation examples: {len(self.input_lst)}")

    def __getitem__(self, index):
        input_img_pth, name = self.input_lst[index]
        label_img_pth, _ = self.label_lst[index]
        input_image = Image.open(input_img_pth).convert('RGB')
        label_image = Image.open(label_img_pth).convert('RGB')
        return self.tsfm(input_image), self.tsfm(label_image), name

    def __len__(self):
        return len(self.input_lst)

