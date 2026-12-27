"""Lossless RGB stacks for future captures. One modality per stream, never mix targets."""
from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image


def layout(shape):
    if len(shape) not in (3, 4) or shape[-1] != 3 or min(shape) <= 0:
        raise ValueError(shape)
    return shape[-2], int(np.prod(shape[:-2]))


def encode_rgb(array):
    """Return an RGB PNG and the digest of the uncompressed samples in camera order."""
    if array.dtype != np.uint8:
        raise ValueError(array.dtype)
    width, height = layout(array.shape)
    rgb = np.ascontiguousarray(array).reshape(height, width, 3)
    with BytesIO() as out:
        Image.fromarray(rgb).save(out, format='PNG', compress_level=1)
        return out.getvalue(), sha256(rgb.data).hexdigest()


def decode_rgb(data, shape, expected):
    with Image.open(BytesIO(data), formats=['PNG']) as image:
        if image.size != layout(shape) or image.mode != 'RGB' or image.is_animated:
            raise ValueError('Unexpected image layout')
        array = np.array(image).reshape(shape)
    if sha256(array.data).hexdigest() != expected:
        raise ValueError('Unexpected RGB digest')
    return array
