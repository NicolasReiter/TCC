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

def _largest_component(
    mask: np.ndarray,
) -> np.ndarray | None:
    """
    Retorna somente o maior componente
    conectado de uma máscara binária.
    """

    number_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )
    )

    if number_labels <= 1:
        return None

    largest_label = (
        1
        + np.argmax(
            stats[
                1:,
                cv2.CC_STAT_AREA,
            ]
        )
    )

    result = np.zeros_like(
        mask
    )

    result[
        labels == largest_label
    ] = 255

    return result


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
) -> tuple[int, int]:
    """
    Identifica uma ROI abdominal regularizada.

    A máscara inicial do sapo é utilizada apenas para:
    - localizar o animal;
    - estimar o eixo central;
    - estimar a largura típica do tronco.

    A ROI final é construída geometricamente para reduzir
    a influência de patas, barbantes, etiquetas e outros
    objetos próximos ao espécime.
    """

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
                f"Não foi possível abrir: {image_path}"
            )
            failed += 1
            continue

        height, width = image.shape[:2]

        # =================================================
        # 1. Conversão para HSV
        # =================================================

        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV,
        )

        _, saturation, value = cv2.split(
            hsv
        )

        # =================================================
        # 2. Identificação do fundo azul
        # =================================================

        lower_blue = np.array(
            [
                blue_h_min,
                30,
                20,
            ],
            dtype=np.uint8,
        )

        upper_blue = np.array(
            [
                blue_h_max,
                255,
                255,
            ],
            dtype=np.uint8,
        )

        blue_mask = cv2.inRange(
            hsv,
            lower_blue,
            upper_blue,
        )

        non_blue = (
            blue_mask == 0
        )

        # =================================================
        # 3. Redução da influência de objetos claros
        # =================================================

        informative = np.logical_or(
            saturation >= saturation_min,
            value <= light_value_max,
        )

        frog_candidate = np.logical_and(
            non_blue,
            informative,
        )

        frog_mask = (
            frog_candidate.astype(np.uint8)
            * 255
        )

        # =================================================
        # 4. Limpeza da máscara
        # =================================================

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

        frog_mask = _largest_component(
            frog_mask
        )

        if frog_mask is None:
            print(
                f"Sapo não localizado: "
                f"{image_path.name}"
            )
            failed += 1
            continue

        # =================================================
        # 5. Contorno principal e bounding box
        # =================================================

        contours, _ = cv2.findContours(
            frog_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            print(
                f"Contorno não encontrado: "
                f"{image_path.name}"
            )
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

        # =================================================
        # 6. Limites verticais da ROI
        # =================================================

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

        start_y = max(
            y,
            start_y,
        )

        end_y = min(
            y + frog_height,
            end_y,
        )

        if end_y <= start_y:
            print(
                f"ROI inválida: "
                f"{image_path.name}"
            )
            failed += 1
            continue

        # =================================================
        # 7. Distance Transform
        # =================================================

        distance = cv2.distanceTransform(
            frog_mask,
            cv2.DIST_L2,
            5,
        )

        initial_center_x = (
            x
            + frog_width // 2
        )

        search_half_width = max(
            10,
            int(
                frog_width
                * center_search_ratio
            ),
        )

        rows = []
        center_values = []
        radius_values = []

        previous_center = (
            initial_center_x
        )

        # =================================================
        # 8. Acompanhamento do eixo central
        # =================================================

        for row_y in range(
            start_y,
            end_y,
        ):

            search_left = max(
                x,
                previous_center
                - search_half_width,
            )

            search_right = min(
                x + frog_width,
                previous_center
                + search_half_width
                + 1,
            )

            if (
                search_right
                <= search_left
            ):
                continue

            row_distance = distance[
                row_y,
                search_left:search_right,
            ]

            if (
                row_distance.size
                == 0
            ):
                continue

            local_index = int(
                np.argmax(
                    row_distance
                )
            )

            radius = float(
                row_distance[
                    local_index
                ]
            )

            if radius <= 0:
                continue

            center_x = (
                search_left
                + local_index
            )

            rows.append(
                row_y
            )

            center_values.append(
                center_x
            )

            radius_values.append(
                radius
            )

            previous_center = (
                center_x
            )

        if len(rows) < 20:
            print(
                f"Não foi possível acompanhar "
                f"o tronco: {image_path.name}"
            )
            failed += 1
            continue

        rows_array = np.array(
            rows,
            dtype=np.int32,
        )

        centers = np.array(
            center_values,
            dtype=np.float32,
        )

        radii = np.array(
            radius_values,
            dtype=np.float32,
        )

        # =================================================
        # 9. Usa apenas a região central para estimar
        #    largura e eixo do abdômen
        # =================================================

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

        # Usa percentil um pouco acima da mediana
        # para evitar uma ROI excessivamente estreita.
        typical_radius = float(
            np.percentile(
                central_radii,
                65,
            )
        )

        # Eixo central de referência do abdômen.
        reference_center = float(
            np.median(
                central_centers
            )
        )

        if typical_radius <= 0:
            print(
                f"Largura abdominal inválida: "
                f"{image_path.name}"
            )
            failed += 1
            continue

        # =================================================
        # 10. Regularização da largura
        # =================================================

        minimum_radius = (
            typical_radius
            * min_radius_factor
        )

        maximum_radius = (
            typical_radius
            * max_radius_factor
        )

        observed_radii = np.clip(
            radii,
            minimum_radius,
            maximum_radius,
        )

        # A largura típica domina.
        # A medição local contribui apenas 20%.
        regularized_radii = (
            0.80 * typical_radius
            + 0.20 * observed_radii
        )

        regularized_radii *= (
            width_scale
        )

        # =================================================
        # 11. Suavização do eixo e da largura
        # =================================================

        current_window = max(
            3,
            int(smooth_window),
        )

        if (
            current_window % 2
            == 0
        ):
            current_window += 1

        current_window = min(
            current_window,
            len(centers),
        )

        if (
            current_window % 2
            == 0
        ):
            current_window -= 1

        if current_window >= 3:

            smoothing_kernel = (
                np.ones(
                    current_window,
                    dtype=np.float32,
                )
                / current_window
            )

            pad = (
                current_window
                // 2
            )

            centers_padded = np.pad(
                centers,
                (pad, pad),
                mode="edge",
            )

            centers = np.convolve(
                centers_padded,
                smoothing_kernel,
                mode="valid",
            )

            radii_padded = np.pad(
                regularized_radii,
                (pad, pad),
                mode="edge",
            )

            regularized_radii = (
                np.convolve(
                    radii_padded,
                    smoothing_kernel,
                    mode="valid",
                )
            )

        # =================================================
        # 12. Limite lateral proporcional ao tamanho
        # =================================================

        max_side_step = max(
            2,
            int(
                frog_width
                * max_side_step_ratio
            ),
        )

        # =================================================
        # 13. Construção das duas laterais
        # =================================================

        left_points = []
        right_points = []

        previous_left = None
        previous_right = None

        total_height = max(
            1,
            end_y
            - start_y
            - 1,
        )

        for (
            row_y,
            center_x,
            radius,
        ) in zip(
            rows_array,
            centers,
            regularized_radii,
        ):

            # ---------------------------------------------
            # Posição relativa na ROI
            # 0 = topo
            # 1 = base
            # ---------------------------------------------

            relative_y = (
                (row_y - start_y)
                / total_height
            )

            # ---------------------------------------------
            # 13.1 Corrige progressivamente o eixo
            #      na parte inferior
            #
            # Isso impede que o centro siga uma perna.
            # ---------------------------------------------

            corrected_center = float(
                center_x
            )

            if relative_y > 0.60:

                center_progress = (
                    relative_y
                    - 0.60
                ) / 0.40

                center_progress = min(
                    max(
                        center_progress,
                        0.0,
                    ),
                    1.0,
                )

                correction_strength = (
                    0.75
                    * center_progress
                )

                corrected_center = (
                    center_x
                    * (
                        1.0
                        - correction_strength
                    )
                    + reference_center
                    * correction_strength
                )

            # ---------------------------------------------
            # 13.2 Afunilamento progressivo na base
            # ---------------------------------------------

            shape_scale = 1.0

            if relative_y > taper_start:

                taper_progress = (
                    relative_y
                    - taper_start
                ) / max(
                    0.001,
                    1.0 - taper_start,
                )

                taper_progress = min(
                    max(
                        taper_progress,
                        0.0,
                    ),
                    1.0,
                )

                shape_scale = (
                    1.0
                    - taper_strength
                    * taper_progress
                )

            local_radius = (
                radius
                * shape_scale
            )

            # ---------------------------------------------
            # 13.3 Bordas geométricas
            # ---------------------------------------------

            left_x = int(
                round(
                    corrected_center
                    - local_radius
                )
            )

            right_x = int(
                round(
                    corrected_center
                    + local_radius
                )
            )

            # Mantém a ROI dentro da região geral
            # ocupada pelo animal.
            left_x = max(
                x,
                left_x,
            )

            right_x = min(
                x + frog_width - 1,
                right_x,
            )

            # ---------------------------------------------
            # 13.4 Limita mudanças bruscas
            # ---------------------------------------------

            if (
                previous_left
                is not None
            ):

                left_x = max(
                    left_x,
                    previous_left
                    - max_side_step,
                )

                left_x = min(
                    left_x,
                    previous_left
                    + max_side_step,
                )

            if (
                previous_right
                is not None
            ):

                right_x = max(
                    right_x,
                    previous_right
                    - max_side_step,
                )

                right_x = min(
                    right_x,
                    previous_right
                    + max_side_step,
                )

            if (
                right_x
                <= left_x
            ):
                continue

            left_points.append(
                [
                    int(left_x),
                    int(row_y),
                ]
            )

            right_points.append(
                [
                    int(right_x),
                    int(row_y),
                ]
            )

            previous_left = (
                left_x
            )

            previous_right = (
                right_x
            )

        if (
            len(left_points) < 10
            or len(right_points) < 10
        ):
            print(
                f"Não foi possível criar "
                f"a ROI: {image_path.name}"
            )
            failed += 1
            continue

        # =================================================
        # 14. Criação do polígono final
        # =================================================

        left_points = np.array(
            left_points,
            dtype=np.int32,
        )

        right_points = np.array(
            right_points[::-1],
            dtype=np.int32,
        )

        polygon = np.vstack(
            (
                left_points,
                right_points,
            )
        )

        # =================================================
        # 15. Máscara da ROI
        #
        # Não fazemos interseção com frog_mask.
        # A máscara inicial só foi usada para medição.
        # =================================================

        abdomen_mask = np.zeros(
            (
                height,
                width,
            ),
            dtype=np.uint8,
        )

        cv2.fillPoly(
            abdomen_mask,
            [polygon],
            255,
        )

        # =================================================
        # 16. Pequena suavização
        # =================================================

        roi_kernel = (
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (5, 5),
            )
        )

        abdomen_mask = cv2.morphologyEx(
            abdomen_mask,
            cv2.MORPH_CLOSE,
            roi_kernel,
        )

        # =================================================
        # 17. Contorno final
        # =================================================

        abdomen_contours, _ = (
            cv2.findContours(
                abdomen_mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
        )

        if not abdomen_contours:
            print(
                f"Borda abdominal não encontrada: "
                f"{image_path.name}"
            )
            failed += 1
            continue

        abdomen_contour = max(
            abdomen_contours,
            key=cv2.contourArea,
        )

        perimeter = cv2.arcLength(
            abdomen_contour,
            True,
        )

        abdomen_contour = (
            cv2.approxPolyDP(
                abdomen_contour,
                0.002
                * perimeter,
                True,
            )
        )

        # =================================================
        # 18. Imagem de validação
        # =================================================

        result = image.copy()

        thickness = max(
            2,
            int(
                min(
                    width,
                    height,
                )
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

        # =================================================
        # 19. Caminhos de saída
        # =================================================

        relative_path = (
            image_path.relative_to(
                input_root
            )
        )

        border_path = (
            border_root
            / relative_path
        )

        border_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # =================================================
        # 20. Salva imagem com o contorno
        # =================================================

        border_saved = cv2.imwrite(
            str(border_path),
            result,
        )

        if not border_saved:
            print(
                f"Erro ao salvar contorno: "
                f"{border_path}"
            )
            failed += 1
            continue

        # =================================================
        # 21. Salva máscara
        # =================================================

        mask_path = (
            mask_root
            / relative_path
        ).with_suffix(
            ".png"
        )

        mask_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        mask_saved = cv2.imwrite(
            str(mask_path),
            abdomen_mask,
        )

        if not mask_saved:
            print(
                f"Erro ao salvar máscara: "
                f"{mask_path}"
            )
            failed += 1
            continue

        processed += 1

    return processed, failed