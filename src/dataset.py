import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


class MuralDataset(Dataset):
    def __init__(self, data_list):
        self.data_list = data_list

        # ===== 数据增强 =====
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        img_path, label = self.data_list[idx]

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        return image, label