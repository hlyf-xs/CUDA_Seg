import numpy as np
from scipy import ndimage
import random
from scipy.ndimage.interpolation import zoom
import torch
import itertools


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)

    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()

    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)

    return image, label


def normalize_image(image):
    image = image.astype(np.float32)

    if image.max() > image.min():
        image = (image - image.min()) / (image.max() - image.min())

    return image


class RandomGenerator(object):

    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)

        x, y = image.shape[:2]
        if x != self.output_size[0] or y != self.output_size[1]:
            print(f"Warning: Image size {image.shape} doesn't match expected {self.output_size}")
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=0)
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)

        assert (image.shape[0] == self.output_size[0]) and (image.shape[1] == self.output_size[1])

        image = normalize_image(image)

        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.uint8))
        sample = {'image': image, 'label': label}

        for key in ['idx', 'case_name', 'domain_id']:
            if key in sample:
                sample[key] = sample[key]

        return sample


def iterate_once(iterable):
    return np.random.permutation(iterable)


def iterate_eternally(indices):
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)

    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n):
    args = [iter(iterable)] * n

    return zip(*args)