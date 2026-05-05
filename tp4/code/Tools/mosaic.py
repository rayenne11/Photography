from __future__ import annotations

from pathlib import Path

import numpy as np

from .automatic import estimate_homography_sift
from .blend import blend_sequence
from .homography import calculerHomographie
from .manual import select_correspondences, save_pair_points
from .utils_io import list_images, load_image, load_points
from .warp import compute_output_canvas, warp_image_on_canvas


def compute_pairwise_to_reference(pairwise_H: list[np.ndarray], reference_idx: int, n_images: int) -> list[np.ndarray]:
   
    H_to_ref = [np.eye(3, dtype=np.float64) for _ in range(n_images)]

    for i in range(reference_idx - 1, -1, -1):
        H_to_ref[i] = H_to_ref[i + 1] @ pairwise_H[i]

    for i in range(reference_idx + 1, n_images):
        H_to_ref[i] = H_to_ref[i - 1] @ np.linalg.inv(pairwise_H[i - 1])

    return H_to_ref


def build_mosaic_from_homographies(images: list[np.ndarray], H_to_ref: list[np.ndarray],
                                   blend_mode: str = 'average') -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], tuple[int, int]]:
    canvas_shape, T = compute_output_canvas(images, H_to_ref)
    H_to_canvas = [T @ H for H in H_to_ref]

    warped_images = []
    warped_masks = []
    for img, H in zip(images, H_to_canvas):
        wimg, wmask = warp_image_on_canvas(img, H, canvas_shape)
        warped_images.append(wimg)
        warped_masks.append(wmask)

    mosaic = blend_sequence(warped_images, warped_masks, mode=blend_mode)
    return mosaic, warped_images, warped_masks, canvas_shape


def _find_manual_point_files(points_dir: Path, i: int, j: int) -> tuple[Path | None, Path | None]:
    
    candidates = [
        (points_dir / f'pair_{i:02d}_src.csv', points_dir / f'pair_{i:02d}_dst.csv'),
        (points_dir / f'pair_{i:02d}_src.txt', points_dir / f'pair_{i:02d}_dst.txt'),
    ]

    i1 = i + 1
    j1 = j + 1
    candidates.extend([
        (points_dir / f'pts{i1}_{i1}{j1}.txt', points_dir / f'pts{j1}_{i1}{j1}.txt'),
        (points_dir / f'pts{i1}_{j1}{i1}.txt', points_dir / f'pts{j1}_{j1}{i1}.txt'),
    ])

    for src_path, dst_path in candidates:
        if src_path.exists() and dst_path.exists():
            return src_path, dst_path

    return None, None


def build_manual_mosaic(input_dir: str | Path, reference_idx: int = 0, blend_mode: str = 'average',
                        interactive: bool = False, points_dir: str | Path | None = None) -> dict:
    image_paths = list_images(input_dir)
    if len(image_paths) < 2:
        raise ValueError('Il faut au moins 2 images pour construire une mosaïque.')

    images = [load_image(p) for p in image_paths]
    n = len(images)
    points_dir = Path(points_dir) if points_dir is not None else Path(input_dir)

    pairwise_H = []
    pair_data = []

    for i in range(n - 1):
        src_img = images[i]
        dst_img = images[i + 1]

        src_file, dst_file = _find_manual_point_files(points_dir, i, i + 1)

        if interactive or src_file is None or dst_file is None:
            src_pts, dst_pts = select_correspondences(
                src_img, dst_img,
                title=f'Correspondances manuelles: image {i} -> image {i+1}'
            )
            save_pair_points(points_dir, i, src_pts, dst_pts)
            src_file = points_dir / f'pair_{i:02d}_src.csv'
            dst_file = points_dir / f'pair_{i:02d}_dst.csv'
        else:
            src_pts = load_points(src_file)
            dst_pts = load_points(dst_file)

        H = calculerHomographie(src_pts, dst_pts, normalize=True)
        pairwise_H.append(H)
        pair_data.append({
            'src_pts': src_pts,
            'dst_pts': dst_pts,
            'H': H,
            'src_index': i,
            'dst_index': i + 1,
            'src_points_file': str(src_file),
            'dst_points_file': str(dst_file),
        })

    H_to_ref = compute_pairwise_to_reference(pairwise_H, reference_idx=reference_idx, n_images=n)
    mosaic, warped_images, warped_masks, canvas_shape = build_mosaic_from_homographies(
        images, H_to_ref, blend_mode=blend_mode
    )

    return {
        'image_paths': image_paths,
        'images': images,
        'pair_data': pair_data,
        'H_to_ref': H_to_ref,
        'mosaic': mosaic,
        'warped_images': warped_images,
        'warped_masks': warped_masks,
        'canvas_shape': canvas_shape,
    }


def build_automatic_mosaic(input_dir: str | Path, reference_idx: int = 0, blend_mode: str = 'average',
                           max_ratio: float = 0.8, residual_threshold: float = 2.0,
                           max_trials: int = 1000) -> dict:
    image_paths = list_images(input_dir)
    if len(image_paths) < 2:
        raise ValueError('Il faut au moins 2 images pour construire une mosaïque.')

    images = [load_image(p) for p in image_paths]
    n = len(images)

    pairwise_H = []
    pair_data = []

    for i in range(n - 1):
        result = estimate_homography_sift(
            img_ref=images[i + 1],
            img_other=images[i],
            max_ratio=max_ratio,
            residual_threshold=residual_threshold,
            max_trials=max_trials,
        )
        pairwise_H.append(result['H'])
        result['src_index'] = i
        result['dst_index'] = i + 1
        pair_data.append(result)

    H_to_ref = compute_pairwise_to_reference(pairwise_H, reference_idx=reference_idx, n_images=n)
    mosaic, warped_images, warped_masks, canvas_shape = build_mosaic_from_homographies(
        images, H_to_ref, blend_mode=blend_mode
    )

    return {
        'image_paths': image_paths,
        'images': images,
        'pair_data': pair_data,
        'H_to_ref': H_to_ref,
        'mosaic': mosaic,
        'warped_images': warped_images,
        'warped_masks': warped_masks,
        'canvas_shape': canvas_shape,
    }
