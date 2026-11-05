from __future__ import annotations

from pathlib import Path

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def list_images(
    data_dir: str | Path,
) -> list[Path]:
    root = Path(data_dir)

    if not root.exists():
        raise FileNotFoundError(
            f"Diretório de dados não encontrado: {root}"
        )

    return sorted(
        path
        for path in root.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower()
            in SUPPORTED_EXTENSIONS
        )
    )