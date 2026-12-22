import cv2
import numpy as np


def detect_features(image):
    """
    Detect SIFT keypoints and descriptors
    """

    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )
    else:
        gray = image


    sift = cv2.SIFT_create()

    keypoints, descriptors = sift.detectAndCompute(
        gray,
        None
    )

    return keypoints, descriptors



def match_features(des1, des2):
    """
    Match SIFT descriptors using ratio test
    """

    matcher = cv2.BFMatcher()

    matches = matcher.knnMatch(
        des1,
        des2,
        k=2
    )


    good_matches = []

    for m,n in matches:

        if m.distance < 0.75*n.distance:
            good_matches.append(m)


    return good_matches



def estimate_homography(
        kp1,
        kp2,
        matches
):

    """
    Estimate transformation using RANSAC
    """


    if len(matches) < 4:
        return None, None


    src_pts = np.float32(
        [
            kp1[m.queryIdx].pt
            for m in matches
        ]
    )


    dst_pts = np.float32(
        [
            kp2[m.trainIdx].pt
            for m in matches
        ]
    )


    H, mask = cv2.findHomography(
        src_pts,
        dst_pts,
        cv2.RANSAC,
        5.0
    )


    return H, mask



def warp_image(
        image,
        H,
        output_shape
):

    """
    Warp image using homography
    """

    height, width = output_shape


    warped = cv2.warpPerspective(
        image,
        H,
        (width,height)
    )


    return warped
