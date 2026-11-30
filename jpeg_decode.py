"""Decode the stored RGB pixels using the same library as the JPEG experiments."""
import numpy as np
from PIL import Image


def read_observation(path):
    with Image.open(path) as source:
        return np.asarray(source.convert("RGB"), dtype=np.float32)/255
