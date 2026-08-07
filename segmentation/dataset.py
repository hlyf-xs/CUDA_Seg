import os
import re
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage.interpolation import zoom
import numpy as np
import h5py
import torch
import cv2


class BaseDataSets(Dataset):

    def __init__(self, base_dir=None, split='train', transform=None, domain_id=0, target_size=(224, 224)):
        self._base_dir = base_dir
        self.sample_list = []
        self.split = split
        self.transform = transform
        self.domain_id = domain_id
        self.target_size = target_size

        train_ids, val_ids, test_ids = self._get_ids()

        if self.split.find('train') != -1:

            self.all_slices = os.listdir(self._base_dir)

            self.sample_list = []
            self.sample_list.extend(self.all_slices)

        elif self.split.find('val') != -1:
            self.all_slices = os.listdir(self._base_dir)
            self.sample_list = []
            self.sample_list.extend(self.all_slices)

        elif self.split.find('test') != -1:
            self.all_slices = os.listdir(self._base_dir)

            self.sample_list = []
            self.sample_list.extend(self.all_slices)

        print("total {} samples".format(len(self.sample_list)))

    def _get_ids(self):

        if self.domain_id == 0:
            testing_set = ["{:0>3}".format(i) for i in range(250, 301)]
            validation_set = ["{:0>3}".format(i) for i in range(200, 250)]
            training_set = ["{:0>3}".format(i) for i in range(0, 200)]
        else:
            offset = self.domain_id * 100
            testing_set = ["{:0>3}".format(i) for i in range(offset + 150, offset + 200)]
            validation_set = ["{:0>3}".format(i) for i in range(offset + 100, offset + 150)]
            training_set = ["{:0>3}".format(i) for i in range(offset, offset + 100)]

        return [training_set, validation_set, testing_set]

    def _resize_data(self, image, label):
        target_h, target_w = self.target_size

        if len(image.shape) == 2:
            orig_h, orig_w = image.shape
        else:
            orig_h, orig_w = image.shape[:2]

        scale_h = target_h / orig_h
        scale_w = target_w / orig_w

        if len(image.shape) == 2:
            resized_image = zoom(image, (scale_h, scale_w), order=1)
            resized_label = zoom(label.astype(np.float32), (scale_h, scale_w), order=0)
        else:
            resized_image = zoom(image, (scale_h, scale_w, 1), order=1)
            resized_label = zoom(label.astype(np.float32), (scale_h, scale_w), order=0)

        resized_label = resized_label.astype(np.uint8)

        resized_image = resized_image[:target_h, :target_w]
        resized_label = resized_label[:target_h, :target_w]

        return resized_image, resized_label

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        case = self.sample_list[idx]

        try:
            if self.split == "train":
                h5f = h5py.File(os.path.join(self._base_dir, case), 'r')
                image = h5f['image'][:]
                label = h5f['label'][:]

                image, label = self._resize_data(image, label)

                image = (image - image.min()) / (image.max() - image.min())

                sample = {'image': image, 'label': label}
                if self.transform:
                    sample = self.transform(sample)
            else:
                h5f = h5py.File(os.path.join(self._base_dir, case), 'r')
                image = h5f['image'][:]
                label = h5f['label'][:]

                image, label = self._resize_data(image, label)
                image = (image - image.min()) / (image.max() - image.min())

                sample = {'image': image, 'label': label}

            sample["idx"] = idx
            sample['case_name'] = case.replace('.h5', '')
            sample['domain_id'] = self.domain_id
            h5f.close()

        except Exception as e:
            print(f"Error loading {case}: {e}")
            sample = {
                'image': torch.zeros(self.target_size),
                'label': torch.zeros(self.target_size, dtype=torch.long),
                'idx': idx,
                'case_name': f'error_{idx}',
                'domain_id': self.domain_id
            }

        return sample


class Myosaiq_dataset(Dataset):

    def __init__(self, base_dir, list_dir, split, transform=None, domain_id=0, target_size=(224, 224)):
        self.transform = transform
        self.split = split
        self.domain_id = domain_id
        self.target_size = target_size  # 新增

        if domain_id > 0:
            split_file = f'{split}_domain_{domain_id}.txt'
        else:
            split_file = f'{split}.txt'

        list_file_path = os.path.join(list_dir, split_file)
        if os.path.exists(list_file_path):
            self.sample_list = open(list_file_path).readlines()
        else:
            self.sample_list = open(os.path.join(list_dir, self.split + '.txt')).readlines()

        self.data_dir = base_dir

    def _resize_data(self, image, label):
        target_h, target_w = self.target_size

        if len(image.shape) == 2:
            orig_h, orig_w = image.shape
        else:
            orig_h, orig_w = image.shape[:2]

        scale_h = target_h / orig_h
        scale_w = target_w / orig_w

        if len(image.shape) == 2:
            resized_image = zoom(image, (scale_h, scale_w), order=1)
            resized_label = zoom(label.astype(np.float32), (scale_h, scale_w), order=0)
        else:
            resized_image = zoom(image, (scale_h, scale_w, 1), order=1)
            resized_label = zoom(label.astype(np.float32), (scale_h, scale_w), order=0)

        resized_label = resized_label.astype(np.uint8)

        resized_image = resized_image[:target_h, :target_w]
        resized_label = resized_label[:target_h, :target_w]

        return resized_image, resized_label

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        try:
            if self.split in ["train", "val"] or self.sample_list[idx].strip('\n').split(",")[0].endswith(".npz"):
                slice_name = self.sample_list[idx].strip('\n').split(",")[0]
                if slice_name.endswith(".npz"):
                    data_path = os.path.join(self.data_dir, slice_name)
                else:
                    data_path = os.path.join(self.data_dir, slice_name + '.npz')
                data = np.load(data_path)
                try:
                    image, label = data['image'], data['label']
                except:
                    image, label = data['data'], data['seg']
            else:
                vol_name = self.sample_list[idx].strip('\n')
                filepath = os.path.join(self.data_dir, f"{vol_name}.npy.h5")
                data = h5py.File(filepath)
                image, label = data['image'][:], data['label'][:]
                data.close()

            image, label = self._resize_data(image, label)

            sample = {'image': image, 'label': label, 'domain_id': self.domain_id}
            if self.transform:
                sample = self.transform(sample)
            sample['case_name'] = self.sample_list[idx].strip('\n')

        except Exception as e:
            print(f"Error loading sample {idx}: {e}")

            sample = {
                'image': torch.zeros(self.target_size),
                'label': torch.zeros(self.target_size, dtype=torch.long),
                'case_name': f'error_{idx}',
                'domain_id': self.domain_id
            }

        return sample
