from pathlib import Path

import cv2
import numpy as np

from ..data import list_images


def extract_abdomen_roi(
    input_dir: str | Path,
    mask_dir: str | Path,
    output_dir: str | Path,
) -> tuple[int, int]:
    """Extrai a região abdominal utilizando a máscara correspondente."""

    input_root = Path(input_dir)
    mask_root = Path(mask_dir)
    output_root = Path(output_dir)

    images = list_images(input_root)

    if not images:
        raise ValueError(
            f"Nenhuma imagem encontrada em {input_root}"
        )

    processed = 0
    failed = 0

    for image_path in images:
        relative_path = image_path.relative_to(input_root)

        mask_path = (
            mask_root
            / relative_path
        ).with_suffix(".png")

        if not mask_path.exists():
            print(
                f"Máscara não encontrada: {mask_path}"
            )
            failed += 1
            continue

        image = cv2.imread(str(image_path))
        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if image is None or mask is None:
            print(
                f"Erro ao carregar: {image_path.name}"
            )
            failed += 1
            continue

        if image.shape[:2] != mask.shape[:2]:
            print(
                f"Dimensões incompatíveis: {image_path.name}"
            )
            failed += 1
            continue

        _, mask = cv2.threshold(
            mask,
            127,
            255,
            cv2.THRESH_BINARY,
        )

        points = cv2.findNonZero(mask)

        if points is None:
            print(
                f"Máscara vazia: {image_path.name}"
            )
            failed += 1
            continue

        masked_image = cv2.bitwise_and(
            image,
            image,
            mask=mask,
        )

        x, y, width, height = cv2.boundingRect(
            points
        )

        roi = masked_image[
            y:y + height,
            x:x + width,
        ]

        if roi.size == 0:
            print(
                f"ROI inválida: {image_path.name}"
            )
            failed += 1
            continue

        output_path = (
            output_root
            / relative_path
        ).with_suffix(".png")

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not cv2.imwrite(
            str(output_path),
            roi,
        ):
            print(
                f"Erro ao salvar: {output_path}"
            )
            failed += 1
            continue

        processed += 1

    return processed, failed