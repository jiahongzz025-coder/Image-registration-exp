import os
import numpy as np
import time

from load_data import (
    load_multispectral_cube,
    load_rgb
)

from preprocessing import (
    selected_band_representation,
    pseudo_rgb_representation
)

from registration import (
    detect_features,
    match_features,
    estimate_homography
)

from augmentation import (
    adjust_brightness
)


def run_registration(rgb, spectral_img):
    """
    Run SIFT + RANSAC between RGB and one spectral representation.
    """

    start_time = time.time()

    kp_rgb, des_rgb = detect_features(rgb)
    kp_spec, des_spec = detect_features(spectral_img)

    if des_rgb is None or des_spec is None:
        runtime = time.time() - start_time
        return 0, 0, 0, runtime

    matches = match_features(
        des_rgb,
        des_spec
    )

    if len(matches) < 4:
        runtime = time.time() - start_time
        return len(matches), 0, 0, runtime

    H, mask = estimate_homography(
        kp_rgb,
        kp_spec,
        matches
    )

    if mask is None:
        runtime = time.time() - start_time
        return len(matches), 0, 0, runtime

    inliers = np.sum(mask)
    ratio = inliers / len(matches)

    runtime = time.time() - start_time

    return (
        len(matches),
        inliers,
        ratio,
        runtime
    )


def run_scene(dataset_path, scene_name):
    """
    Run brightness robustness experiment on one GAP scene.
    """

    scene_folder = os.path.join(
        dataset_path,
        f"{scene_name}_ms",
        f"{scene_name}_ms"
    )

    cube = load_multispectral_cube(
        scene_folder,
        scene_name
    )

    cube = np.squeeze(cube)

    rgb = load_rgb(
        scene_folder,
        scene_name
    )

    representations = {
        "Selected_Bands":
        selected_band_representation(cube),

        "Pseudo_RGB":
        pseudo_rgb_representation(cube)
    }

    brightness_factors = [
        0.5,
        0.75,
        1.0,
        1.25,
        1.5
    ]

    results = []

    for factor in brightness_factors:

        if factor == 1.0:
            augmented_rgb = rgb

        else:
            augmented_rgb = adjust_brightness(
                rgb,
                factor
            )

        for method, spectral_img in representations.items():

            matches, inliers, ratio, runtime = run_registration(
                augmented_rgb,
                spectral_img
            )

            results.append(
                [
                    scene_name,
                    method,
                    "brightness",
                    factor,
                    matches,
                    inliers,
                    ratio,
                    runtime
                ]
            )

    return results
