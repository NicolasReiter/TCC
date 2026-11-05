from __future__ import annotations

from pathlib import Path


def extract_identity(
    image_path: Path,
) -> tuple[str, str]:
    parts = image_path.stem.split(
        "__",
        1,
    )

    individual_id = (
        parts[0].upper()
    )

    transformation = (
        parts[1]
        if len(parts) > 1
        else "original"
    )

    return (
        individual_id,
        transformation,
    )