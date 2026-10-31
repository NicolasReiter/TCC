from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config, set_seed
from .inference import predict_image
from .preprocessing import (
    convert_to_grayscale,
    crop_frog_body,
    extract_abdomen_roi,
    identify_abdomen_border,
)
from .dataset import build_dataset
from .augmentation import generate_queries
from .matching import (
    run_orb_experiment,
    run_sift_experiment,
    run_deep_embedding_experiment,
)
from .training import train


def _load_command_config(
    description: str,
) -> dict:
    parser = argparse.ArgumentParser(
        description=description
    )

    parser.add_argument(
        "--config",
        default="configs/default.yaml",
    )

    args = parser.parse_args()

    return load_config(
        args.config
    )


def _print_result(
    message: str,
    processed: int,
    failed: int = 0,
) -> None:
    print(
        f"{message}: "
        f"{processed} imagens processadas."
    )

    if failed:
        print(
            f"{failed} imagens não puderam "
            f"ser processadas."
        )


def train_command() -> None:
    config = _load_command_config(
        "Treina o identificador de sapos."
    )

    set_seed(
        int(config.get("seed", 42))
    )

    checkpoint = train(config)

    print(
        f"Checkpoint salvo em: "
        f"{checkpoint}"
    )


def predict_command() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Identifica um sapo em uma imagem."
        )
    )

    parser.add_argument(
        "--model",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--image",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.70,
    )

    args = parser.parse_args()

    result = predict_image(
        args.model,
        args.image,
        args.threshold,
    )

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )


def crop_command() -> None:
    config = _load_command_config(
        "Recorta automaticamente os sapos."
    )

    paths = config["paths"]

    crop_config = (
        config.get("preprocessing", {})
        .get("crop", {})
        or {}
    )

    processed, failed = crop_frog_body(
        input_dir=Path(
            paths["raw_data_dir"]
        ),
        output_dir=Path(
            paths["cropped_data_dir"]
        ),
        padding=float(
            crop_config.get(
                "padding",
                0.15,
            )
        ),
        min_area_ratio=float(
            crop_config.get(
                "min_area_ratio",
                0.01,
            )
        ),
    )

    _print_result(
        "Recorte concluído",
        processed,
        failed,
    )


def grayscale_command() -> None:
    config = _load_command_config(
        "Converte imagens para escala de cinza."
    )

    paths = config["paths"]

    processed = convert_to_grayscale(
        input_dir=Path(
            paths["cropped_data_dir"]
        ),
        output_dir=Path(
            paths["grayscale_data_dir"]
        ),
    )

    _print_result(
        "Conversão concluída",
        processed,
    )


def abdomen_command() -> None:
    config = _load_command_config(
        "Identifica a região abdominal dos sapos."
    )

    paths = config["paths"]

    abdomen_config = (
        config.get("preprocessing", {})
        .get("abdomen", {})
        or {}
    )

    defaults = {
        "blue_h_min": 85,
        "blue_h_max": 135,
        "saturation_min": 45,
        "light_value_max": 185,
        "top_ratio": 0.18,
        "bottom_ratio": 0.78,
        "center_search_ratio": 0.12,
        "width_scale": 1.10,
        "min_radius_factor": 0.80,
        "max_radius_factor": 1.10,
        "smooth_window": 41,
        "taper_start": 0.65,
        "taper_strength": 0.25,
        "max_side_step_ratio": 0.015,
        "center_anchor_strength": 0.55,
        "max_center_deviation_ratio": 0.08,
    }

    integer_parameters = {
        "blue_h_min",
        "blue_h_max",
        "saturation_min",
        "light_value_max",
        "smooth_window",
    }

    parameters = {
        key: (
            int(abdomen_config.get(key, default))
            if key in integer_parameters
            else float(
                abdomen_config.get(
                    key,
                    default,
                )
            )
        )
        for key, default in defaults.items()
    }

    processed, failed = (
        identify_abdomen_border(
            input_dir=Path(
                paths["cropped_data_dir"]
            ),
            border_dir=Path(
                paths["abdomen_border_dir"]
            ),
            mask_dir=Path(
                paths["abdomen_mask_dir"]
            ),
            **parameters,
        )
    )

    _print_result(
        "Identificação concluída",
        processed,
        failed,
    )

def roi_command() -> None:
    config = _load_command_config(
        "Extrai a região abdominal dos sapos."
    )

    paths = config["paths"]

    processed, failed = extract_abdomen_roi(
        input_dir=Path(
            paths["cropped_data_dir"]
        ),
        mask_dir=Path(
            paths["abdomen_mask_dir"]
        ),
        output_dir=Path(
            paths["abdomen_roi_dir"]
        ),
    )

    _print_result(
        "Extração concluída",
        processed,
        failed,
    )

def dataset_command() -> None:
    config = _load_command_config(
        "Organiza o dataset para identificação one-shot."
    )

    paths = config["paths"]

    processed, failed = build_dataset(
        roi_dir=Path(
            paths["abdomen_roi_dir"]
        ),
        gallery_dir=Path(
            paths["gallery_dir"]
        ),
        metadata_dir=Path(
            paths["metadata_dir"]
        ),
        species="Melanophryniscus spectabilis",
    )

    _print_result(
        "Dataset organizado",
        processed,
        failed,
    )    

def augmentation_command() -> None:
    config = _load_command_config(
        "Gera queries sintéticas para identificação."
    )

    paths = config["paths"]

    augmentation_config = (
        config.get("augmentation", {})
        or {}
    )

    rotation_angles = tuple(
        float(value)
        for value in augmentation_config.get(
            "rotation_angles",
            [-5, 5],
        )
    )

    brightness_factors = tuple(
        float(value)
        for value in augmentation_config.get(
            "brightness_factors",
            [0.85, 1.15],
        )
    )

    contrast_factors = tuple(
        float(value)
        for value in augmentation_config.get(
            "contrast_factors",
            [0.85, 1.15],
        )
    )

    processed, failed = generate_queries(
        gallery_dir=Path(
            paths["gallery_dir"]
        ),
        queries_dir=Path(
            paths["queries_dir"]
        ),
        metadata_dir=Path(
            paths["metadata_dir"]
        ),
        species="Melanophryniscus spectabilis",
        rotation_angles=rotation_angles,
        brightness_factors=brightness_factors,
        contrast_factors=contrast_factors,
        blur_kernel=int(
            augmentation_config.get(
                "blur_kernel",
                3,
            )
        ),
    )

    _print_result(
        "Queries geradas",
        processed,
        failed,
    )

def orb_command() -> None:
    config = _load_command_config(
        "Executa identificação com ORB e BFMatcher."
    )

    paths = config["paths"]

    orb_config = (
        config
        .get("matching", {})
        .get("orb", {})
        or {}
    )

    summary = run_orb_experiment(
        gallery_dir=Path(
            paths["gallery_dir"]
        ),
        queries_dir=Path(
            paths["queries_dir"]
        ),
        reports_dir=(
            Path(paths["reports_dir"])
            / "orb"
        ),
        nfeatures=int(
            orb_config.get(
                "nfeatures",
                2000,
            )
        ),
        ratio_threshold=float(
            orb_config.get(
                "ratio_threshold",
                0.75,
            )
        ),
        foreground_threshold=int(
            orb_config.get(
                "foreground_threshold",
                5,
            )
        ),
        mask_erode_kernel=int(
            orb_config.get(
                "mask_erode_kernel",
                5,
            )
        ),
    )

    print(
        f"Queries avaliadas: "
        f"{summary['evaluated_queries']}"
    )

    print(
        f"Top-1: "
        f"{summary['top1_accuracy']:.2%}"
    )

    print(
        f"Top-3: "
        f"{summary['top3_accuracy']:.2%}"
    )

def sift_command() -> None:
    config = _load_command_config(
        "Executa identificação com SIFT e BFMatcher."
    )

    paths = config["paths"]

    sift_config = (
        config
        .get("matching", {})
        .get("sift", {})
        or {}
    )

    summary = run_sift_experiment(
        gallery_dir=Path(
            paths["gallery_dir"]
        ),
        queries_dir=Path(
            paths["queries_dir"]
        ),
        reports_dir=(
            Path(paths["reports_dir"])
            / "sift"
        ),
        nfeatures=int(
            sift_config.get(
                "nfeatures",
                2000,
            )
        ),
        ratio_threshold=float(
            sift_config.get(
                "ratio_threshold",
                0.75,
            )
        ),
        foreground_threshold=int(
            sift_config.get(
                "foreground_threshold",
                5,
            )
        ),
        mask_erode_kernel=int(
            sift_config.get(
                "mask_erode_kernel",
                5,
            )
        ),
    )

    print(
        f"Queries avaliadas: "
        f"{summary['evaluated_queries']}"
    )

    print(
        f"Top-1: "
        f"{summary['top1_accuracy']:.2%}"
    )

    print(
        f"Top-3: "
        f"{summary['top3_accuracy']:.2%}"
    )

def deep_embedding_command() -> None:
    config = _load_command_config(
        "Executa identificação com "
        "ResNet-18 Deep Embedding."
    )

    paths = config["paths"]

    deep_config = (
        config
        .get("matching", {})
        .get(
            "deep_embedding",
            {},
        )
        or {}
    )

    summary = (
        run_deep_embedding_experiment(
            gallery_dir=Path(
                paths["gallery_dir"]
            ),
            queries_dir=Path(
                paths["queries_dir"]
            ),
            reports_dir=(
                Path(
                    paths["reports_dir"]
                )
                / "deep_embedding"
            ),
            device=str(
                deep_config.get(
                    "device",
                    "auto",
                )
            ),
        )
    )

    print(
        f"Dispositivo: "
        f"{summary['device']}"
    )

    print(
        f"Queries avaliadas: "
        f"{summary['evaluated_queries']}"
    )

    print(
        f"Top-1: "
        f"{summary['top1_accuracy']:.2%}"
    )

    print(
        f"Top-3: "
        f"{summary['top3_accuracy']:.2%}"
    )