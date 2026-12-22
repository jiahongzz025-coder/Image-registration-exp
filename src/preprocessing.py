import numpy as np
from sklearn.decomposition import PCA


def normalize_image(img):
    """
    Normalize image values to 0-255
    """

    img = img.astype(np.float32)

    img = (
        (img - img.min())
        /
        (img.max() - img.min())
        *
        255
    )

    return img.astype(np.uint8)



def pca_representation(cube):
    """
    Convert multispectral cube into 3-channel PCA image
    """

    h, w, bands = cube.shape

    pixels = cube.reshape(
        -1,
        bands
    )

    pca = PCA(
        n_components=3
    )

    transformed = pca.fit_transform(
        pixels
    )

    img = transformed.reshape(
        h,
        w,
        3
    )

    return normalize_image(img)



def selected_band_representation(cube):
    """
    Selected wavelength bands.

    Chosen:
    450 nm
    550 nm
    700 nm

    Purpose:
    Test whether manually selected spectral bands
    can preserve spatial features for registration.
    """

    img = cube[:, :, [
        5,    # 450 nm
        15,   # 550 nm
        30    # 700 nm
    ]]

    return normalize_image(img)



def pseudo_rgb_representation(cube):
    """
    Approximate RGB camera response.

    Channels:
    Red   -> 650 nm
    Green -> 550 nm
    Blue  -> 450 nm

    Output order:
    R, G, B
    """

    img = cube[:, :, [
        25,   # Red ~650 nm
        15,   # Green ~550 nm
        5     # Blue ~450 nm
    ]]

    return normalize_image(img)



def average_band_representation(cube):
    """
    Collapse spectral dimension into one grayscale image.
    """

    img = np.mean(
        cube,
        axis=2
    )

    return normalize_image(img)
