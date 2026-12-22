import os
import numpy as np
from PIL import Image


def load_multispectral_cube(folder, prefix):

    bands = []

    for i in range(1, 32):

        filename = f"{prefix}_ms_{i:02d}.png"

        path = os.path.join(
            folder,
            filename
        )

        img = np.array(
            Image.open(path)
        )

        if img.ndim == 3:
            img = img[:, :, 0]

        bands.append(img)


    cube = np.stack(
        bands,
        axis=-1
    )

    return cube



def load_rgb(folder, prefix):

    filename = f"{prefix}_RGB.bmp"

    path = os.path.join(
        folder,
        filename
    )

    rgb = np.array(
        Image.open(path)
    )

    return rgb
