import cv2


def rotate_image(image, angle):
    """
    Rotate an image around its center while
    keeping the original image dimensions.
    """

    height, width = image.shape[:2]

    center = (
        width // 2,
        height // 2
    )

    rotation_matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    rotated = cv2.warpAffine(
        image,
        rotation_matrix,
        (width, height)
    )

    return rotated




def scale_image(image, scale_factor):
    """
    Scale image and resize back to original dimensions.
    """

    h, w = image.shape[:2]

    scaled = cv2.resize(
        image,
        None,
        fx=scale_factor,
        fy=scale_factor,
        interpolation=cv2.INTER_LINEAR
    )

    # center crop if enlarged
    if scale_factor > 1.0:
        sh, sw = scaled.shape[:2]

        start_y = (sh - h) // 2
        start_x = (sw - w) // 2

        scaled = scaled[
            start_y:start_y + h,
            start_x:start_x + w
        ]

    # pad if reduced
    elif scale_factor < 1.0:
        sh, sw = scaled.shape[:2]

        top = (h - sh) // 2
        bottom = h - sh - top
        left = (w - sw) // 2
        right = w - sw - left

        scaled = cv2.copyMakeBorder(
            scaled,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=0
        )

    return scaled



import numpy as np


def add_gaussian_noise(image, sigma):
    """
    Add Gaussian noise with standard deviation sigma.
    """

    noise = np.random.normal(
        0,
        sigma,
        image.shape
    )

    noisy = image.astype(np.float32) + noise

    noisy = np.clip(
        noisy,
        0,
        255
    )

    return noisy.astype(np.uint8)


def blur_image(image, kernel_size):
    """
    Apply Gaussian blur using a square kernel.
    """

    if kernel_size == 1:
        return image

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        0
    )


def adjust_brightness(image, factor):
    """
    Adjust image brightness by multiplying pixel values.
    """

    adjusted = image.astype(np.float32) * factor

    adjusted = np.clip(
        adjusted,
        0,
        255
    )

    return adjusted.astype(np.uint8)
