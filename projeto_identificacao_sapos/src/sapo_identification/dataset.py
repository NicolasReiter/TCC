from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from .data import list_images


def _individual_id(image_path: Path) -> str:
    """Obtém o identificador do indivíduo a partir do nome do arquivo."""

    return image_path.stem.upper()


def build_dataset(
    roi_dir: str | Path,
    gallery_dir: str | Path,
    metadata_dir: str | Path,
    species: str = "Melanophryniscus spectabilis",
) -> tuple[int, int]:
    """Organiza as ROIs para o experimento de identificação one-shot."""

    roi_root = Path(roi_dir)
    gallery_root = Path(gallery_dir)
    metadata_root = Path(metadata_dir)

    images = list_images(roi_root)

    if not images:
        raise ValueError(
            f"Nenhuma ROI encontrada em {roi_root}"
        )

    gallery_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = []
    processed = 0
    failed = 0

    for image_path in images:
        individual_id = _individual_id(
            image_path
        )

        relative_path = (
            image_path.relative_to(
                roi_root
            )
        )

        species_folder = (
            relative_path.parent
        )

        output_dir = (
            gallery_root
            / species_folder
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            output_dir
            / f"{individual_id}.png"
        )

        try:
            shutil.copy2(
                image_path,
                output_path,
            )
        except OSError:
            print(
                f"Erro ao copiar: {image_path}"
            )
            failed += 1
            continue

        manifest.append(
            {
                "individual_id": individual_id,
                "species": species,
                "role": "gallery",
                "image_path": str(
                    output_path.as_posix()
                ),
                "source_path": str(
                    image_path.as_posix()
                ),
                "transformation": "original",
            }
        )

        processed += 1

    manifest_path = (
        metadata_root
        / "dataset_manifest.csv"
    )

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "individual_id",
                "species",
                "role",
                "image_path",
                "source_path",
                "transformation",
            ],
        )

        writer.writeheader()
        writer.writerows(manifest)

    summary = {
        "species": species,
        "individuals": processed,
        "gallery_images": processed,
        "failed": failed,
    }

    summary_path = (
        metadata_root
        / "dataset_summary.json"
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