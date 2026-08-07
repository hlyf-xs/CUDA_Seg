import os
import yaml
from typing import Any
from munch import DefaultMunch


def get_configuration(yaml_path: str) -> Any:
    with open(yaml_path, "r") as f:
        yaml_dict = yaml.safe_load(f)

        return DefaultMunch.fromDict(yaml_dict)
    

def extract_into_tensor(arr, timesteps, broadcast_shape):

    res = arr.to(timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]

    return res.expand(broadcast_shape)