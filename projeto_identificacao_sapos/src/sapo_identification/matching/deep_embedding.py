from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import (
    ResNet18_Weights,
    resnet18,
)

from ..data import list_images


def _extract_identity(
    image_path: Path,
) -> tuple[str, str]:
    parts = image_path.stem.split("__", 1)

    individual_id = parts[0].upper()

    transformation = (
        parts[1]
        if len(parts) > 1
        else "original"
    )

    return individual_id, transformation


def _select_device(
    requested_device: str,
) -> torch.device:
    if requested_device == "auto":
        return torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    if (
        requested_device == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA foi solicitada, "
            "mas não está disponível."
        )

    return torch.device(
        requested_device
    )


def _load_model(
    device: torch.device,
):
    weights = (
        ResNet18_Weights.DEFAULT
    )

    model = resnet18(
        weights=weights
    )

    embedding_dim = (
        model.fc.in_features
    )

    model.fc = nn.Identity()

    model = model.to(
        device
    )

    model.eval()

    transform = (
        weights.transforms()
    )

    return (
        model,
        transform,
        embedding_dim,
    )


def _extract_embedding(
    image_path: Path,
    model: nn.Module,
    transform,
    device: torch.device,
) -> torch.Tensor:
    with Image.open(
        image_path
    ) as image:
        image = image.convert(
            "RGB"
        )

        tensor = transform(
            image
        ).unsqueeze(0)

    tensor = tensor.to(
        device
    )

    with torch.inference_mode():
        embedding = model(
            tensor
        ).squeeze(0)

    embedding = F.normalize(
        embedding,
        p=2,
        dim=0,
    )

    return embedding.cpu()


def _cosine_similarity(
    query_embedding: torch.Tensor,
    gallery_embedding: torch.Tensor,
) -> float:
    return float(
        torch.dot(
            query_embedding,
            gallery_embedding,
        ).item()
    )


def run_deep_embedding_experiment(
    gallery_dir: str | Path,
    queries_dir: str | Path,
    reports_dir: str | Path,
    device: str = "auto",
) -> dict:
    gallery_root = Path(
        gallery_dir
    )

    queries_root = Path(
        queries_dir
    )

    report_root = Path(
        reports_dir
    )

    gallery_images = list_images(
        gallery_root
    )

    query_images = [
        path
        for path in list_images(
            queries_root
        )
        if "__" in path.stem
    ]

    if not gallery_images:
        raise ValueError(
            "Nenhuma imagem encontrada "
            "na galeria."
        )

    if not query_images:
        raise ValueError(
            "Nenhuma query encontrada."
        )

    report_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_device = (
        _select_device(
            device
        )
    )

    (
        model,
        transform,
        embedding_dim,
    ) = _load_model(
        selected_device
    )

    gallery_embeddings = {}

    for image_path in gallery_images:
        individual_id = (
            image_path.stem.upper()
        )

        embedding = (
            _extract_embedding(
                image_path,
                model,
                transform,
                selected_device,
            )
        )

        gallery_embeddings[
            individual_id
        ] = embedding

    ranking_rows = []
    predictions = []

    top1_correct = 0
    top3_correct = 0
    failed_queries = 0

    transformation_results = {}

    for query_path in query_images:
        (
            expected_id,
            transformation,
        ) = _extract_identity(
            query_path
        )

        try:
            query_embedding = (
                _extract_embedding(
                    query_path,
                    model,
                    transform,
                    selected_device,
                )
            )

        except (
            OSError,
            RuntimeError,
            ValueError,
        ) as error:
            print(
                f"Erro em "
                f"{query_path.name}: "
                f"{error}"
            )

            failed_queries += 1
            continue

        rankings = []

        for (
            candidate_id,
            gallery_embedding,
        ) in gallery_embeddings.items():

            similarity = (
                _cosine_similarity(
                    query_embedding,
                    gallery_embedding,
                )
            )

            rankings.append(
                {
                    "candidate_id": (
                        candidate_id
                    ),
                    "similarity": (
                        similarity
                    ),
                }
            )

        rankings.sort(
            key=lambda item: (
                -item["similarity"]
            )
        )

        for rank, result in enumerate(
            rankings,
            start=1,
        ):
            ranking_rows.append(
                {
                    "query": (
                        query_path.name
                    ),
                    "expected_id": (
                        expected_id
                    ),
                    "transformation": (
                        transformation
                    ),
                    "rank": rank,
                    "candidate_id": (
                        result[
                            "candidate_id"
                        ]
                    ),
                    "similarity": (
                        result[
                            "similarity"
                        ]
                    ),
                }
            )

        predicted_top1 = (
            rankings[0][
                "candidate_id"
            ]
        )

        top3 = [
            result["candidate_id"]
            for result in rankings[:3]
        ]

        correct_top1 = (
            predicted_top1
            == expected_id
        )

        correct_top3 = (
            expected_id in top3
        )

        top1_correct += int(
            correct_top1
        )

        top3_correct += int(
            correct_top3
        )

        transformation_data = (
            transformation_results.setdefault(
                transformation,
                {
                    "total": 0,
                    "top1_correct": 0,
                    "top3_correct": 0,
                },
            )
        )

        transformation_data[
            "total"
        ] += 1

        transformation_data[
            "top1_correct"
        ] += int(
            correct_top1
        )

        transformation_data[
            "top3_correct"
        ] += int(
            correct_top3
        )

        predictions.append(
            {
                "query": (
                    query_path.name
                ),
                "expected_id": (
                    expected_id
                ),
                "transformation": (
                    transformation
                ),
                "predicted_top1": (
                    predicted_top1
                ),
                "top1_correct": (
                    correct_top1
                ),
                "top3": (
                    "|".join(top3)
                ),
                "top3_correct": (
                    correct_top3
                ),
                "best_similarity": (
                    rankings[0][
                        "similarity"
                    ]
                ),
            }
        )

    evaluated = len(
        predictions
    )

    for data in (
        transformation_results.values()
    ):
        total = data["total"]

        data["top1_accuracy"] = (
            data["top1_correct"]
            / total
            if total
            else 0.0
        )

        data["top3_accuracy"] = (
            data["top3_correct"]
            / total
            if total
            else 0.0
        )

    summary = {
        "method": (
            "ResNet-18 Deep Embedding"
        ),
        "backbone": "resnet18",
        "weights": (
            "ResNet18_Weights.DEFAULT"
        ),
        "similarity": (
            "cosine"
        ),
        "embedding_dim": (
            embedding_dim
        ),
        "device": str(
            selected_device
        ),
        "gallery_images": len(
            gallery_embeddings
        ),
        "query_images": len(
            query_images
        ),
        "evaluated_queries": (
            evaluated
        ),
        "failed_queries": (
            failed_queries
        ),
        "top1_correct": (
            top1_correct
        ),
        "top1_accuracy": (
            top1_correct / evaluated
            if evaluated
            else 0.0
        ),
        "top3_correct": (
            top3_correct
        ),
        "top3_accuracy": (
            top3_correct / evaluated
            if evaluated
            else 0.0
        ),
        "by_transformation": (
            transformation_results
        ),
    }

    ranking_path = (
        report_root
        / "deep_rankings.csv"
    )

    prediction_path = (
        report_root
        / "deep_predictions.csv"
    )

    summary_path = (
        report_root
        / "deep_summary.json"
    )

    with ranking_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "query",
                "expected_id",
                "transformation",
                "rank",
                "candidate_id",
                "similarity",
            ],
        )

        writer.writeheader()

        writer.writerows(
            ranking_rows
        )

    with prediction_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "query",
                "expected_id",
                "transformation",
                "predicted_top1",
                "top1_correct",
                "top3",
                "top3_correct",
                "best_similarity",
            ],
        )

        writer.writeheader()

        writer.writerows(
            predictions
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

    return summary