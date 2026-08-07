import os
import numpy as np
import pandas as pd
import torch
from PIL import Image

from torch.utils import data
from torchvision import transforms

from torch.utils.data import DataLoader
import cv2


def augment_data(image, annotation, tissue_mask):

    if np.random.rand() > 0.5:
        ax = np.random.choice([0, 1])
        image = np.flip(image, axis=ax)
        annotation = np.flip(annotation, axis=ax)
        tissue_mask = np.flip(tissue_mask, axis=ax)

    if np.random.rand() > 0.5:
        rot = np.random.choice([1, 2, 3])  # 90, 180, or 270 degrees
        image = np.rot90(image, k=rot, axes=[0, 1])
        annotation = np.rot90(annotation, k=rot, axes=[0, 1])
        tissue_mask = np.rot90(tissue_mask, k=rot, axes=[0, 1])

    return image, annotation, tissue_mask


def resize_image(image, size=(128, 128)):
    """Resize image to the specified size."""
    image = image.copy()
    return image.resize(size)


class BaseDataset(data.Dataset):

    def __init__(
        self,
        csv_path,
        mode,
        split_path,
        train_gan=False,
        dataset=None,
        split=None,
        info_path=None,
    ):
        self.mode = mode
        self.train_gan = train_gan
        self.dataset = dataset.lower() if dataset is not None else None
        self.split = split.lower() if split is not None else None
        self.info = None

        if not self.train_gan:
            split = pd.read_csv(split_path)[self.mode]
            split = split.dropna().reset_index(drop=True)
            assert len(split) > 0, "Split should not be empty"

            # prepare slide data
            slide_data = pd.read_csv(csv_path)
            mask = slide_data["slide_id"].isin(split.tolist())
            self.slide_data = slide_data[mask].reset_index(drop=True)

            if info_path is not None:
                self.info = pd.read_csv(info_path)
        else:
            train_split = pd.read_csv(split_path)["train"].dropna().reset_index(drop=True)
            val_split = pd.read_csv(split_path)["val"].dropna().reset_index(drop=True)

            slide_data = pd.read_csv(csv_path)
            # print("slide_data:", slide_data)
            mask = slide_data["slide_id"].isin(train_split.tolist() + val_split.tolist())
            # print("mask:", mask)
            self.slide_data = slide_data[mask].reset_index(drop=True)

    def __len__(self):
        return None

    def __getitem__(self, idx):
        return None


class MnmsDataset(BaseDataset):
    def __init__(self, image_path, anno_path, test=False, augmentation=False, normalize=True, **kwargs):


        super(MnmsDataset, self).__init__(**kwargs)
        self.image_path = image_path
        self.anno_path = anno_path
        self.test = test
        self.augmentation = augmentation
        self.normalize = normalize

        print("self.mode:", self.mode)

        if self.mode == "test":
            self.image_names = [image_name for image_name in self.slide_data["slide_id"].tolist()]
            print(f"Total number of {self.mode} images: {len(self.image_names)}")
        else:
            self.image_names = [image_name for image_name in self.slide_data["slide_id"].tolist()]
            print(f"Total number of {self.mode} images: {len(self.image_names)}")

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        mean = 0.5
        std = 0.5

        width = 128
        height = 128

        if self.mode == "test":
            transform = transforms.Compose([
                transforms.ToTensor(),
            ])

            image_name = self.image_names[idx]
            image = Image.open(os.path.join(self.image_path, f"{image_name}.png"))

            image = np.array(image)
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
            # image = (image - np.mean(image))/np.std(image)
            image = image.astype(np.float32)
            image = np.array(image).copy()

            return transform(image)

        else:
            image_name = self.image_names[idx]

            image = Image.open(os.path.join(self.image_path, f"{image_name}.png"))
            annotation = Image.open(os.path.join(self.image_path, f"{image_name}.png"))
            tissue_mask = np.ones(image.size)

            image = np.array(image)
            annotation = np.array(annotation)
            tissue_mask = np.array(tissue_mask)

            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
            annotation = cv2.resize(annotation, (width, height), interpolation=cv2.INTER_LINEAR)
            tissue_mask = cv2.resize(tissue_mask, (width, height), interpolation=cv2.INTER_LINEAR)

            # image = (image - np.mean(image)) / np.std(image)
            image = image.astype(np.float32)

            if image.max() > 1.0:
                image = image / 255.0

            image = (image - mean) / std

            self.augmentation = True
            if self.augmentation:
                image, annotation, tissue_mask = augment_data(image, annotation, tissue_mask)

            image = np.array(image).copy()
            annotation = np.array(annotation).copy()

            self.train_gan = True
            if not self.train_gan:
                annotation = torch.from_numpy(np.array(annotation)).type(torch.LongTensor)
                transform = transforms.Compose([
                    transforms.ToTensor()
                ])
                return transform(image), annotation, tissue_mask

            else:
                transform = transforms.Compose([
                    transforms.ToTensor()
                ])
                return transform(image)


def create_dataloader(batch_size: int = 128, classes: list = None, image_path: str = None, anno_path: str = None, split_path: str = None, csv_path: str = None, normalize : bool = True):
    train_dataset = MnmsDataset(
        image_path=image_path,
        anno_path=anno_path,
        mode='train',  # or 'test'
        augmentation=True,
        split_path=split_path,
        csv_path=csv_path,
        normalize=normalize
    )

    test_dataset = MnmsDataset(
        image_path=image_path,
        anno_path=anno_path,
        mode='test',  # or 'test'
        augmentation=True,
        split_path=split_path,
        csv_path=csv_path,
        normalize=normalize
    )

    if classes is not None:
        train_dataset.image_names = [image_name for image_name in train_dataset.image_names if image_name in classes]

    # Create DataLoader
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

    return train_dataloader, test_dataloader


if __name__ == "__main__":
    data_root = "./dataset/cs_splits/preprocessed"
    image_path = f"{data_root}/labeled_VendorA_-1/images/"
    anno_path = None
    split_path = f"{data_root}/labeled_VendorA_-1/split.csv"
    csv_path = f"{data_root}/labeled_VendorA_-1/all_slides.csv"

    train_dataloader, test_dataloader = create_dataloader(
        batch_size=8,  # Testing with a small batch size
        image_path=image_path,
        anno_path=anno_path,
        split_path=split_path,
        csv_path=csv_path
    )

    for images in train_dataloader:
        print(f"Images batch shape: {images.shape}")
        print(f"Min: {images.min():.3f}, Max: {images.max():.3f}")
        print(f"Mean: {images.mean():.3f}, Std: {images.std():.3f}")
        break

    for images in train_dataloader:
        print(f"Images batch shape: {images.shape}")
        break






