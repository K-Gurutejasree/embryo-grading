import os
import cv2
import torch
import albumentations as A
from torch.utils.data import Dataset

transform = A.Compose([
    A.Resize(256, 256),
    A.HorizontalFlip(p=0.5),
])


class EmbryoDataset(Dataset):

    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform

        self.images = sorted([
            f for f in os.listdir(root)
            if f.endswith(".jpg")
        ])

        print(f"Loaded {len(self.images)} images from {root}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        img_name = self.images[idx]
        mask_name = img_name.replace(".jpg", "_mask.png")

        img = cv2.imread(os.path.join(self.root, img_name))
        mask = cv2.imread(os.path.join(self.root, mask_name), 0)

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            aug = self.transform(image=img, mask=mask)
            img, mask = aug["image"], aug["mask"]

        img = torch.tensor(img / 255.).permute(2, 0, 1).float()
        mask = torch.tensor(mask).long()

        return img, mask
