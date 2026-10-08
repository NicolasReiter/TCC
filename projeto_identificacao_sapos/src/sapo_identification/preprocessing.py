from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .data import list_images


def crop_frog_body(
    input_dir: str | Path,
    output_dir: str | Path,
    padding: float = 0.15,
    min_area_ratio: float = 0.01,
) -> tuple[int, int]:
    """
    Detecta a região ocupada pelo sapo e realiza um recorte preservando
    o corpo inteiro.

    O algoritmo utiliza a predominância do fundo azul para separar o
    espécime do restante da imagem.

    Retorna:
        quantidade de imagens processadas e quantidade de falhas.
    """

    input_root = Path(input_dir)
    output_root = Path(output_dir)

    images = list_images(input_root)

    if not images:
        raise ValueError(
            f"Nenhuma imagem encontrada em {input_root}"
        )

    processed = 0
    failed = 0

    for image_path in images:
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Não foi possível abrir: {image_path}")
            failed += 1
            continue

        height, width = image.shape[:2]

        # Converte de BGR para HSV
        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV,
        )

        hue, saturation, value = cv2.split(hsv)

        # -------------------------------------------------
        # 1. Identificação do fundo azul
        # -------------------------------------------------

        blue_background = cv2.inRange(
            hsv,
            np.array([85, 35, 25], dtype=np.uint8),
            np.array([135, 255, 255], dtype=np.uint8),
        )

        # -------------------------------------------------
        # 2. Remove regiões claras pouco relevantes
        #
        # Ajuda a diminuir a influência de:
        # - etiquetas brancas
        # - barbantes
        # - reflexos da iluminação
        # -------------------------------------------------

        informative_region = np.logical_or(
            saturation >= 55,
            value <= 120,
        )

        non_blue = blue_background == 0

        foreground = np.logical_and(
            non_blue,
            informative_region,
        )

        mask = foreground.astype(np.uint8) * 255

        # -------------------------------------------------
        # 3. Limpeza da máscara
        #
        # O kernel relativamente grande é utilizado apenas
        # para LOCALIZAR o corpo.
        #
        # A imagem original não sofre erosão.
        # -------------------------------------------------

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (25, 25),
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel,
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel,
        )

        # -------------------------------------------------
        # 4. Procura os objetos encontrados na imagem
        # -------------------------------------------------

        number_labels, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                mask,
                connectivity=8,
            )
        )

        image_area = width * height

        # Esperamos que o sapo esteja aproximadamente
        # na região central da fotografia.
        expected_x = width / 2
        expected_y = height * 0.55

        best_component = None
        best_score = float("-inf")

        for component in range(1, number_labels):

            x = stats[
                component,
                cv2.CC_STAT_LEFT,
            ]

            y = stats[
                component,
                cv2.CC_STAT_TOP,
            ]

            component_width = stats[
                component,
                cv2.CC_STAT_WIDTH,
            ]

            component_height = stats[
                component,
                cv2.CC_STAT_HEIGHT,
            ]

            area = stats[
                component,
                cv2.CC_STAT_AREA,
            ]

            area_ratio = area / image_area

            if area_ratio < min_area_ratio:
                continue

            center_x, center_y = centroids[component]

            distance = (
                ((center_x - expected_x) / width) ** 2
                + ((center_y - expected_y) / height) ** 2
            )

            # Favorece:
            # - regiões maiores
            # - regiões próximas ao centro da foto
            score = area_ratio - (2.0 * distance)

            if score > best_score:
                best_score = score

                best_component = (
                    x,
                    y,
                    component_width,
                    component_height,
                )

        if best_component is None:
            print(
                f"Sapo não localizado: {image_path.name}"
            )

            failed += 1
            continue

        x, y, crop_width, crop_height = (
            best_component
        )

        # -------------------------------------------------
        # 5. Adiciona uma margem ao redor do sapo
        # -------------------------------------------------

        padding_x = int(
            crop_width * padding
        )

        padding_y = int(
            crop_height * padding
        )

        x1 = max(
            0,
            x - padding_x,
        )

        y1 = max(
            0,
            y - padding_y,
        )

        x2 = min(
            width,
            x + crop_width + padding_x,
        )

        y2 = min(
            height,
            y + crop_height + padding_y,
        )

        # -------------------------------------------------
        # 6. Recorta a IMAGEM ORIGINAL
        # -------------------------------------------------

        cropped_image = image[
            y1:y2,
            x1:x2,
        ]

        relative_path = (
            image_path.relative_to(input_root)
        )

        output_path = (
            output_root / relative_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        cv2.imwrite(
            str(output_path),
            cropped_image,
        )

        processed += 1

    return processed, failed


def convert_to_grayscale(
    input_dir: str | Path,
    output_dir: str | Path,
) -> int:
    """
    Converte as imagens para escala de cinza
    preservando a estrutura de diretórios.
    """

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
            image_path.relative_to(input_root)
        )

        output_path = (
            output_root / relative_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with Image.open(image_path) as image:

            grayscale = image.convert("L")

            grayscale.save(output_path)

        converted += 1

    return converted