from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from .data import list_images


MANIFEST_FIELDS = [
    "individual_id",
    "species",
    "role",
    "image_path",
    "source_path",
    "transformation",
]


def _rotate(
    image: np.ndarray,
    angle: float,
) -> np.ndarray:
    height, width = image.shape[:2]
    center = (width / 2, height / 2)

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0,
    )

    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def _brightness(
    image: np.ndarray,
    factor: float,
) -> np.ndarray:
    result = (
        image.astype(np.float32)
        * factor
    )

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


def _contrast(
    image: np.ndarray,
    factor: float,
) -> np.ndarray:
    foreground = np.any(
        image > 0,
        axis=2,
    )

    if not np.any(foreground):
        return image.copy()

    result = image.astype(
        np.float32
    )

    mean = result[
        foreground
    ].mean(axis=0)

    result[foreground] = (
        (
            result[foreground]
            - mean
        )
        * factor
        + mean
    )

    result = np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)

    result[~foreground] = 0

    return result


def _blur(
    image: np.ndarray,
    kernel_size: int,
) -> np.ndarray:
    foreground = np.any(
        image > 0,
        axis=2,
    )

    if kernel_size % 2 == 0:
        kernel_size += 1

    result = cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        0,
    )

    result[~foreground] = 0

    return result


def _load_manifest(
    manifest_path: Path,
) -> list[dict[str, str]]:
    if not manifest_path.exists():
        raise FileNotFoundError(
            "Manifesto não encontrado. "
            "Execute primeiro o comando do dataset."
        )

    with manifest_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(
            csv.DictReader(file)
        )


def _save_manifest(
    manifest_path: Path,
    rows: list[dict[str, str]],
) -> None:
    with manifest_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=MANIFEST_FIELDS,
        )

        writer.writeheader()
        writer.writerows(rows)


def generate_queries(
    gallery_dir: str | Path,
    queries_dir: str | Path,
    metadata_dir: str | Path,
    species: str = "Melanophryniscus spectabilis",
    rotation_angles: tuple[float, ...] = (-5.0, 5.0),
    brightness_factors: tuple[float, ...] = (0.85, 1.15),
    contrast_factors: tuple[float, ...] = (0.85, 1.15),
    blur_kernel: int = 3,
) -> tuple[int, int]:
    """Gera queries sintéticas a partir das imagens da galeria."""

    gallery_root = Path(gallery_dir)
    queries_root = Path(queries_dir)
    metadata_root = Path(metadata_dir)

    images = list_images(
        gallery_root
    )

    if not images:
        raise ValueError(
            f"Nenhuma imagem encontrada em {gallery_root}"
        )

    manifest_path = (
        metadata_root
        / "dataset_manifest.csv"
    )

    summary_path = (
        metadata_root
        / "dataset_summary.json"
    )

    manifest = _load_manifest(
        manifest_path
    )

    # Remove registros antigos de queries.
    manifest = [
        row
        for row in manifest
        if row["role"] != "query"
    ]

    # Queries são dados derivados e podem ser recriadas.
    if queries_root.exists():
        shutil.rmtree(
            queries_root
        )

    queries_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    processed = 0
    failed = 0

    transformation_names = []

    for image_path in images:
        image = cv2.imread(
            str(image_path)
        )

        if image is None:
            print(
                f"Não foi possível abrir: {image_path}"
            )
            failed += 1
            continue

        individual_id = (
            image_path.stem.upper()
        )

        species_folder = (
            image_path.parent.name
        )

        individual_dir = (
            queries_root
            / species_folder
            / individual_id
        )

        individual_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        transformations = []

        for angle in rotation_angles:
            sign = (
                "p"
                if angle >= 0
                else "m"
            )

            name = (
                f"rotate_{sign}"
                f"{abs(int(angle))}"
            )

            transformations.append(
                (
                    name,
                    _rotate(
                        image,
                        angle,
                    ),
                )
            )

        for factor in brightness_factors:
            name = (
                "brightness_"
                f"{int(round(factor * 100)):03d}"
            )

            transformations.append(
                (
                    name,
                    _brightness(
                        image,
                        factor,
                    ),
                )
            )

        for factor in contrast_factors:
            name = (
                "contrast_"
                f"{int(round(factor * 100)):03d}"
            )

            transformations.append(
                (
                    name,
                    _contrast(
                        image,
                        factor,
                    ),
                )
            )

        transformations.append(
            (
                "blur",
                _blur(
                    image,
                    blur_kernel,
                ),
            )
        )

        for (
            transformation,
            query_image,
        ) in transformations:
            filename = (
                f"{individual_id}"
                f"__{transformation}.png"
            )

            output_path = (
                individual_dir
                / filename
            )

            if not cv2.imwrite(
                str(output_path),
                query_image,
            ):
                print(
                    f"Erro ao salvar: {output_path}"
                )

                failed += 1
                continue

            manifest.append(
                {
                    "individual_id": individual_id,
                    "species": species,
                    "role": "query",
                    "image_path": str(
                        output_path.as_posix()
                    ),
                    "source_path": str(
                        image_path.as_posix()
                    ),
                    "transformation": transformation,
                }
            )

            processed += 1

            if (
                transformation
                not in transformation_names
            ):
                transformation_names.append(
                    transformation
                )

    _save_manifest(
        manifest_path,
        manifest,
    )

    summary = {}

    if summary_path.exists():
        with summary_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            summary = json.load(file)

    summary.update(
        {
            "query_images": processed,
            "failed_queries": failed,
            "queries_per_individual": (
                processed // len(images)
                if images
                else 0
            ),
            "transformations": (
                transformation_names
            ),
        }
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return processed, failed