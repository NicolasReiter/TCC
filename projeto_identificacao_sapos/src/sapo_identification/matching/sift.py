from __future__ import annotations

from pathlib import Path

import cv2

from .local_features import (
    run_local_feature_experiment,
)


def run_sift_experiment(
    gallery_dir: str | Path,
    queries_dir: str | Path,
    reports_dir: str | Path,
    nfeatures: int = 2000,
    ratio_threshold: float = 0.75,
    foreground_threshold: int = 5,
    mask_erode_kernel: int = 5,
) -> dict:
    detector = cv2.SIFT_create(
        nfeatures=nfeatures,
    )

    return run_local_feature_experiment(
        gallery_dir=gallery_dir,
        queries_dir=queries_dir,
        reports_dir=reports_dir,
        detector=detector,
        matcher_norm=cv2.NORM_L2,
        method_name=(
            "SIFT + Brute Force Matcher"
        ),
        report_prefix="sift",
        nfeatures=nfeatures,
        ratio_threshold=(
            ratio_threshold
        ),
        foreground_threshold=(
            foreground_threshold
        ),
        mask_erode_kernel=(
            mask_erode_kernel
        ),
        empty_distance=9999.0,
    )