from __future__ import annotations

from pathlib import Path

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(data_dir: str | Path) -> list[Path]:
    """Lista imagens suportadas em subdiretórios, onde cada pasta é um indivíduo."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Diretório de dados não encontrado: {root}")
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def validate_imagefolder(data_dir: str | Path) -> dict[str, int]:
    """Retorna a quantidade de imagens por indivíduo e rejeita rótulos inválidos."""
    root = Path(data_dir)
    counts: dict[str, int] = {}
    for image_path in list_images(root):
        relative_parts = image_path.relative_to(root).parts
        if len(relative_parts) < 2:
            raise ValueError(
                f"A imagem deve estar em uma pasta de indivíduo: {image_path}"
            )
        individual = relative_parts[0]
        counts[individual] = counts.get(individual, 0) + 1
    if not counts:
        raise ValueError(f"Nenhuma imagem encontrada em {root}")
    return counts
