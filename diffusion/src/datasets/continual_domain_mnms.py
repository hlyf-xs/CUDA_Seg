import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils import data
from torchvision import transforms
import cv2
from avalanche.benchmarks.generators import nc_benchmark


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


def calculate_domain_stats(image_path, csv_path, split_path, width=128, height=128):

    split = pd.read_csv(split_path)['train'].dropna().reset_index(drop=True)
    slide_data = pd.read_csv(csv_path)
    mask = slide_data["slide_id"].isin(split.tolist())
    image_names = slide_data[mask]["slide_id"].tolist()

    all_pixels = []
    sample_size = min(500, len(image_names))
    sample_names = np.random.choice(image_names, sample_size, replace=False)

    for i, name in enumerate(sample_names):

        img = Image.open(os.path.join(image_path, f"{name}.png"))
        img = np.array(img, dtype=np.float32)
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)

        if img.max() > 1.0:
            img = img / 255.0

        all_pixels.extend(img.flatten())

    all_pixels = np.array(all_pixels)
    mean = float(np.mean(all_pixels))
    std = float(np.std(all_pixels))

    test_min = (0.0 - mean) / std
    test_max = (1.0 - mean) / std

    if abs(test_min) > 3.0 or abs(test_max) > 3.0:
        return 0.5, 0.5

    return mean, std


class MyoAvalancheDataset(data.Dataset):

    def __init__(self, image_path, csv_path, split_path, mode='train',
                 augmentation=False, normalize=True, domain_id=0):

        self.mode = mode
        self.augmentation = augmentation
        self.normalize = normalize
        self.domain_id = domain_id
        self.use_domain_stats = True

        domain_stats = {
            0: {'name': 'labeled_VendorA_-1', 'mean': 0.2423, 'std': 0.2847},
            1: {'name': 'labeled_VendorB_-1', 'mean': 0.3402, 'std': 0.3324},
            2: {'name': 'labeled_VendorD_-1', 'mean': 0.3447, 'std': 0.3042}
        }

        # self.mean = 0.5
        # self.std = 0.5

        if self.use_domain_stats:
            self.mean, self.std = calculate_domain_stats(
                image_path, csv_path, split_path
            )
        else:
            self.mean = 0.5
            self.std = 0.5

        split = pd.read_csv(split_path)[mode].dropna().reset_index(drop=True)
        assert len(split) > 0, f"Split should not be empty for {mode}"

        slide_data = pd.read_csv(csv_path)
        mask = slide_data["slide_id"].isin(split.tolist())
        self.slide_data = slide_data[mask].reset_index(drop=True)

        self.image_names = [image_name for image_name in self.slide_data["slide_id"].tolist()]

        self.image_path = image_path

        self.targets = np.zeros(len(self.image_names), dtype=np.int64)

        self._image_tensor_list = None
        self._targets_tensor = torch.as_tensor(self.targets)

        self._cached_images = None

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        image_name = self.image_names[idx]

        image = Image.open(os.path.join(self.image_path, f"{image_name}.png"))
        image = np.array(image, dtype=np.float32)

        width, height = 128, 128
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)

        if image.max() > 1.0:
            image = image / 255.0

        if self.mode == 'train' and self.augmentation:
            tissue_mask = np.ones((width, height))
            annotation = image.copy()
            image, _, _ = augment_data(image, annotation, tissue_mask)

        if self.normalize:
            image = (image - self.mean) / self.std

        transform = transforms.Compose([transforms.ToTensor()])

        image_tensor = transform(image.copy())

        return image_tensor, self.targets[idx]

    @property
    def targets_tensor(self):
        return self._targets_tensor

    def _get_raw_sample(self, idx):

        image_name = self.image_names[idx]

        image = Image.open(os.path.join(self.image_path, f"{image_name}.png"))
        image = np.array(image)

        width, height = 128, 128
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)

        if image.dtype != np.uint8:
            image = image.astype(np.uint8)

        image_tensor = torch.ByteTensor(image)

        return image_tensor, self.targets[idx]


def create_domain_incremental_benchmark(data_root="./dataset/cs_splits/preprocessed", normalize=True, augmentation=True):

    domains_config = [
        {
            'domain_id': 0,
            'name': 'labeled_VendorA_-1',
            'image_path': f"{data_root}/labeled_VendorA_-1/images/",
            'split_path': f"{data_root}/labeled_VendorA_-1/split.csv",
            'csv_path': f"{data_root}/labeled_VendorA_-1/all_slides.csv",
        },
        {
            'domain_id': 1,
            'name': 'labeled_VendorB_-1',
            'image_path': f"{data_root}/labeled_VendorB_-1/images/",
            'split_path': f"{data_root}/labeled_VendorB_-1/split.csv",
            'csv_path': f"{data_root}/labeled_VendorB_-1/all_slides.csv",
        },
        {
            'domain_id': 2,
            'name': 'labeled_VendorD_-1',
            'image_path': f"{data_root}/labeled_VendorD_-1/images/",
            'split_path': f"{data_root}/labeled_VendorD_-1/split.csv",
            'csv_path': f"{data_root}/labeled_VendorD_-1/all_slides.csv",
        }
    ]

    domains = []

    for domain_cfg in domains_config:
        domain_id = domain_cfg['domain_id']

        train_dataset = MyoAvalancheDataset(
            image_path=domain_cfg['image_path'],
            csv_path=domain_cfg['csv_path'],
            split_path=domain_cfg['split_path'],
            mode='train',
            augmentation=augmentation,
            normalize=normalize,
            domain_id=domain_id
        )

        test_dataset = MyoAvalancheDataset(
            image_path=domain_cfg['image_path'],
            csv_path=domain_cfg['csv_path'],
            split_path=domain_cfg['split_path'],
            mode='test',
            augmentation=False,
            normalize=normalize,
            domain_id=domain_id
        )

        domains.append((train_dataset, test_dataset))

    train_datasets = [d[0] for d in domains]
    test_datasets = [d[1] for d in domains]

    for i, ds in enumerate(train_datasets):
        labels = ds.targets

        test_img, test_label = ds._get_raw_sample(0)

    try:
        benchmark = nc_benchmark(
            train_dataset=train_datasets,
            test_dataset=test_datasets,
            n_experiences=len(domains),
            task_labels=True,
            shuffle=False,
            seed=42,
            fixed_class_order=None,
            per_exp_classes=None,
            class_ids_from_zero_from_first_exp=False,
            class_ids_from_zero_in_each_exp=True,
            one_dataset_per_exp=True
        )
        return benchmark
    except Exception as e:
        import traceback
        traceback.print_exc()

        from avalanche.benchmarks import dataset_benchmark

        train_exps = []
        test_exps = []

        for i, (train_ds, test_ds) in enumerate(domains):
            train_exps.append((train_ds, i))
            test_exps.append((test_ds, i))

        benchmark = dataset_benchmark(
            train_datasets=train_exps,
            test_datasets=test_exps
        )

        return benchmark