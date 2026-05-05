import numpy as np
from skimage.color import rgb2gray
from skimage.feature import corner_harris, corner_peaks, BRIEF
from skimage.transform import rescale


def detect_multiscale_harris_brief(
    img,
    scales=(1.0, 0.75, 0.5),
    min_distance=5,
    threshold_rel=0.01,
    brief_patch_size=31
):
    
    gray = rgb2gray(img) if img.ndim == 3 else img

    all_keypoints = []
    all_descriptors = []
    all_scales = []

    for s in scales:
        if s == 1.0:
            img_s = gray
        else:
            img_s = rescale(
                gray,
                s,
                anti_aliasing=True,
                preserve_range=True
            )

        corners_resp = corner_harris(img_s)
        corners = corner_peaks(
            corners_resp,
            min_distance=min_distance,
            threshold_rel=threshold_rel
        )

        if len(corners) == 0:
            continue

        extractor = BRIEF(patch_size=brief_patch_size)
        extractor.extract(img_s, corners)

        valid_kp = corners[extractor.mask]
        valid_desc = extractor.descriptors

        if len(valid_kp) == 0:
            continue

        # ramener au repère original
        kp_xy = valid_kp[:, ::-1].astype(np.float64) / s

        all_keypoints.append(kp_xy)
        all_descriptors.append(valid_desc)
        all_scales.append(np.full(len(kp_xy), s, dtype=np.float64))

    if len(all_keypoints) == 0:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 256), dtype=bool),
            np.empty((0,), dtype=np.float64)
        )

    keypoints_xy = np.vstack(all_keypoints)
    descriptors = np.vstack(all_descriptors)
    scales_used = np.concatenate(all_scales)

    return keypoints_xy, descriptors, scales_used