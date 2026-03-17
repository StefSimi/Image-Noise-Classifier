import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os
import torchvision.transforms as T

GLOBAL_MEAN = 0.04645796
GLOBAL_STD = 1.7072005


class NoisePair(Dataset):
    def __init__(self, csv_path, img_folder, mode="tr"):
        self.df = pd.read_csv(csv_path)
        self.img_folder = img_folder
        self.mode = mode
        self.transforms = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
        ])

    def __len__(self):
        return len(self.df)

    def get_image(self, img_id):
        path = os.path.join(self.img_folder, img_id + ".npy")
        img = np.load(path).astype(np.float32)
        img = (img - GLOBAL_MEAN) / GLOBAL_STD
        img = torch.tensor(img).unsqueeze(0)  # 1,H,W
        return img

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img1 = self.get_image(row["id_noise_1"])
        img2 = self.get_image(row["id_noise_2"])

        # if we're training, apply the transofrmations
        if self.mode == "tr":
            img1 = self.transforms(img1)
            img2 = self.transforms(img2)

        if "label" in row:
            label = torch.tensor(row["label"], dtype=torch.float32)
        else:
            label = torch.tensor(-1.0)

        return img1, img2, label