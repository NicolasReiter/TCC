from pathlib import Path

from PIL import Image

from ..data import list_images


def convert_to_grayscale(
    input_dir: str | Path,
    output_dir: str | Path,
) -> int:
    """Converte imagens para escala de cinza."""

    input_root = Path(input_dir)
    output_root = Path(output_dir)

    images = list_images(input_root)

    if not images:
        raise ValueError(
            f"Nenhuma imagem encontrada em {input_root}"
        )

    converted = 0

    for image_path in images:
        relative_path = (
            image_path.relative_to(
                input_root
            )
        )

        output_path = (
            output_root
            / relative_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with Image.open(image_path) as image:
            image.convert("L").save(
                output_path
            )

        converted += 1

    return converted