from pathlib import Path

import cv2
import numpy as np

from ..data import list_images
from .utils import largest_component, smooth


def identify_abdomen_border(
    input_dir: str | Path,
    border_dir: str | Path,
    mask_dir: str | Path,
    blue_h_min: int = 85,
    blue_h_max: int = 135,
    saturation_min: int = 45,
    light_value_max: int = 185,
    top_ratio: float = 0.18,
    bottom_ratio: float = 0.78,
    center_search_ratio: float = 0.12,
    width_scale: float = 1.10,
    min_radius_factor: float = 0.80,
    max_radius_factor: float = 1.10,
    smooth_window: int = 41,
    taper_start: float = 0.65,
    taper_strength: float = 0.25,
    max_side_step_ratio: float = 0.015,
    center_anchor_strength: float = 0.55,
    max_center_deviation_ratio: float = 0.08,
) -> tuple[int, int]:
    """Identifica e salva a região abdominal dos espécimes."""

    input_root = Path(input_dir)
    border_root = Path(border_dir)
    mask_root = Path(mask_dir)

    images = list_images(input_root)

    if not images:
        raise ValueError(
            f"Nenhuma imagem encontrada em {input_root}"
        )

    processed = 0
    failed = 0

    for image_path in images:
        image = cv2.imread(
            str(image_path)
        )

        if image is None:
            print(
                f"Não foi possível abrir: "
                f"{image_path}"
            )

            failed += 1
            continue

        height, width = image.shape[:2]

        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV,
        )

        _, saturation, value = (
            cv2.split(hsv)
        )

        blue_mask = cv2.inRange(
            hsv,
            np.array(
                [blue_h_min, 30, 20],
                dtype=np.uint8,
            ),
            np.array(
                [blue_h_max, 255, 255],
                dtype=np.uint8,
            ),
        )

        informative = np.logical_or(
            saturation >= saturation_min,
            value <= light_value_max,
        )

        frog_mask = np.logical_and(
            blue_mask == 0,
            informative,
        ).astype(np.uint8) * 255

        open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (5, 5),
        )

        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (11, 11),
        )

        frog_mask = cv2.morphologyEx(
            frog_mask,
            cv2.MORPH_OPEN,
            open_kernel,
        )

        frog_mask = cv2.morphologyEx(
            frog_mask,
            cv2.MORPH_CLOSE,
            close_kernel,
        )

        frog_mask = largest_component(
            frog_mask
        )

        if frog_mask is None:
            print(
                f"Sapo não localizado: "
                f"{image_path.name}"
            )

            failed += 1
            continue

        contours, _ = cv2.findContours(
            frog_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            failed += 1
            continue

        frog_contour = max(
            contours,
            key=cv2.contourArea,
        )

        (
            x,
            y,
            frog_width,
            frog_height,
        ) = cv2.boundingRect(
            frog_contour
        )

        start_y = (
            y
            + int(
                frog_height
                * top_ratio
            )
        )

        end_y = (
            y
            + int(
                frog_height
                * bottom_ratio
            )
        )

        distance = cv2.distanceTransform(
            frog_mask,
            cv2.DIST_L2,
            5,
        )

        center = (
            x + frog_width // 2
        )

        search_width = max(
            10,
            int(
                frog_width
                * center_search_ratio
            ),
        )

        rows = []
        centers = []
        radii = []

        for row_y in range(
            start_y,
            end_y,
        ):
            left = max(
                x,
                center - search_width,
            )

            right = min(
                x + frog_width,
                center + search_width + 1,
            )

            row = distance[
                row_y,
                left:right,
            ]

            if row.size == 0:
                continue

            index = int(
                np.argmax(row)
            )

            radius = float(
                row[index]
            )

            if radius <= 0:
                continue

            center = left + index

            rows.append(row_y)
            centers.append(center)
            radii.append(radius)

        if len(rows) < 20:
            print(
                f"Abdômen não localizado: "
                f"{image_path.name}"
            )

            failed += 1
            continue

        rows = np.asarray(
            rows,
            dtype=np.int32,
        )

        centers = np.asarray(
            centers,
            dtype=np.float32,
        )

        radii = np.asarray(
            radii,
            dtype=np.float32,
        )

        central_start = int(
            len(radii) * 0.20
        )

        central_end = int(
            len(radii) * 0.70
        )

        central_radii = radii[
            central_start:central_end
        ]

        central_centers = centers[
            central_start:central_end
        ]

        if len(central_radii) == 0:
            central_radii = radii

        if len(central_centers) == 0:
            central_centers = centers

        typical_radius = float(
            np.percentile(
                central_radii,
                65,
            )
        )

        observed_center = float(
            np.median(
                central_centers
            )
        )

        body_center = (
            x + frog_width / 2
        )

        reference_center = (
            0.5 * observed_center
            + 0.5 * body_center
        )

        min_radius = (
            typical_radius
            * min_radius_factor
        )

        max_radius = (
            typical_radius
            * max_radius_factor
        )

        radii = np.clip(
            radii,
            min_radius,
            max_radius,
        )

        radii = (
            (
                0.80 * typical_radius
                + 0.20 * radii
            )
            * width_scale
        )

        centers = smooth(
            centers,
            smooth_window,
        )

        radii = smooth(
            radii,
            smooth_window,
        )

        max_deviation = (
            frog_width
            * max_center_deviation_ratio
        )

        centers = np.clip(
            centers,
            reference_center
            - max_deviation,
            reference_center
            + max_deviation,
        )

        centers = (
            (
                1
                - center_anchor_strength
            )
            * centers
            + center_anchor_strength
            * reference_center
        )

        max_step = max(
            2,
            int(
                frog_width
                * max_side_step_ratio
            ),
        )

        left_points = []
        right_points = []

        previous_left = None
        previous_right = None

        total_height = max(
            1,
            end_y - start_y - 1,
        )

        for (
            row_y,
            center_x,
            radius,
        ) in zip(
            rows,
            centers,
            radii,
            strict=True,
        ):
            relative_y = (
                (row_y - start_y)
                / total_height
            )

            if relative_y > 0.60:
                progress = np.clip(
                    (relative_y - 0.60)
                    / 0.40,
                    0,
                    1,
                )

                anchor = (
                    0.75 * progress
                )

                center_x = (
                    center_x
                    * (1 - anchor)
                    + reference_center
                    * anchor
                )

            scale = 1.0

            if relative_y > taper_start:
                progress = np.clip(
                    (
                        relative_y
                        - taper_start
                    )
                    / max(
                        0.001,
                        1 - taper_start,
                    ),
                    0,
                    1,
                )

                scale -= (
                    taper_strength
                    * progress
                )

            radius *= scale

            left_x = int(
                round(
                    center_x - radius
                )
            )

            right_x = int(
                round(
                    center_x + radius
                )
            )

            left_x = max(
                x,
                left_x,
            )

            right_x = min(
                x + frog_width - 1,
                right_x,
            )

            if previous_left is not None:
                left_x = int(
                    np.clip(
                        left_x,
                        previous_left
                        - max_step,
                        previous_left
                        + max_step,
                    )
                )

            if previous_right is not None:
                right_x = int(
                    np.clip(
                        right_x,
                        previous_right
                        - max_step,
                        previous_right
                        + max_step,
                    )
                )

            if right_x <= left_x:
                continue

            left_points.append(
                [left_x, row_y]
            )

            right_points.append(
                [right_x, row_y]
            )

            previous_left = left_x
            previous_right = right_x

        if (
            len(left_points) < 10
            or len(right_points) < 10
        ):
            failed += 1
            continue

        polygon = np.vstack(
            [
                np.asarray(
                    left_points,
                    dtype=np.int32,
                ),
                np.asarray(
                    right_points[::-1],
                    dtype=np.int32,
                ),
            ]
        )

        abdomen_mask = np.zeros(
            (height, width),
            dtype=np.uint8,
        )

        cv2.fillPoly(
            abdomen_mask,
            [polygon],
            255,
        )

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (5, 5),
        )

        abdomen_mask = cv2.morphologyEx(
            abdomen_mask,
            cv2.MORPH_CLOSE,
            kernel,
        )

        contours, _ = cv2.findContours(
            abdomen_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            failed += 1
            continue

        abdomen_contour = max(
            contours,
            key=cv2.contourArea,
        )

        perimeter = cv2.arcLength(
            abdomen_contour,
            True,
        )

        abdomen_contour = (
            cv2.approxPolyDP(
                abdomen_contour,
                0.002 * perimeter,
                True,
            )
        )

        result = image.copy()

        thickness = max(
            2,
            int(
                min(width, height)
                * 0.004
            ),
        )

        cv2.drawContours(
            result,
            [abdomen_contour],
            -1,
            (0, 255, 0),
            thickness,
        )

        relative_path = (
            image_path.relative_to(
                input_root
            )
        )

        border_path = (
            border_root
            / relative_path
        )

        mask_path = (
            mask_root
            / relative_path
        ).with_suffix(".png")

        border_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        mask_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        border_saved = cv2.imwrite(
            str(border_path),
            result,
        )

        mask_saved = cv2.imwrite(
            str(mask_path),
            abdomen_mask,
        )

        if not border_saved or not mask_saved:
            failed += 1
            continue

        processed += 1

    return processed, failed