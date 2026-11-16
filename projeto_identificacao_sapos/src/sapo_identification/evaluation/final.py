from __future__ import annotations

import ast
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .reports import write_csv, write_json


METHOD_FILES = {
    "ORB": {
        "slug": "orb",
        "filename": "orb_predictions.csv",
    },
    "SIFT": {
        "slug": "sift",
        "filename": "sift_predictions.csv",
    },
    "Deep Embedding": {
        "slug": "deep",
        "filename": "deep_predictions.csv",
    },
}


def _find_predictions_file(
    reports_dir: Path,
    filename: str,
) -> Path:
    matches = sorted(
        path
        for path in reports_dir.rglob(filename)
        if "final" not in path.parts
    )

    if not matches:
        raise FileNotFoundError(
            "Arquivo de previsões não encontrado: "
            f"{filename}"
        )

    if len(matches) > 1:
        found = "\n".join(
            str(path)
            for path in matches
        )

        raise ValueError(
            f"Mais de um arquivo encontrado para "
            f"{filename}:\n{found}"
        )

    return matches[0]


def _to_bool(
    value: object,
) -> bool:
    if isinstance(
        value,
        bool,
    ):
        return value

    return (
        str(value)
        .strip()
        .lower()
        in {
            "1",
            "true",
            "yes",
            "sim",
        }
    )


def _top3_contains(
    raw_top3: str,
    expected_id: str,
) -> bool:
    if not raw_top3:
        return False

    try:
        parsed = ast.literal_eval(
            raw_top3
        )
    except (
        ValueError,
        SyntaxError,
    ):
        parsed = [
            item.strip()
            for item in raw_top3.split(",")
            if item.strip()
        ]

    if not isinstance(
        parsed,
        (
            list,
            tuple,
            set,
        ),
    ):
        return False

    candidates = {
        str(item)
        for item in parsed
    }

    return expected_id in candidates


def _load_predictions(
    path: Path,
    method: str,
) -> list[dict]:
    predictions = []

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(
            file
        )

        required = {
            "query",
            "expected_id",
            "transformation",
            "predicted_top1",
        }

        fieldnames = set(
            reader.fieldnames or []
        )

        missing = (
            required
            - fieldnames
        )

        if missing:
            raise ValueError(
                f"{path} não possui as "
                "colunas obrigatórias: "
                f"{sorted(missing)}"
            )

        for row in reader:
            expected_id = (
                row["expected_id"]
                .strip()
            )

            predicted_top1 = (
                row["predicted_top1"]
                .strip()
            )

            top1_correct = (
                expected_id
                == predicted_top1
            )

            raw_top3_correct = (
                row.get(
                    "top3_correct"
                )
            )

            if (
                raw_top3_correct
                is not None
            ):
                top3_correct = (
                    _to_bool(
                        raw_top3_correct
                    )
                )
            else:
                top3_correct = (
                    _top3_contains(
                        row.get(
                            "top3",
                            "",
                        ),
                        expected_id,
                    )
                )

            predictions.append(
                {
                    "method": method,
                    "query": row[
                        "query"
                    ],
                    "expected_id": (
                        expected_id
                    ),
                    "transformation": row[
                        "transformation"
                    ],
                    "predicted_top1": (
                        predicted_top1
                    ),
                    "top1_correct": (
                        top1_correct
                    ),
                    "top3_correct": (
                        top3_correct
                    ),
                }
            )

    if not predictions:
        raise ValueError(
            "Nenhuma previsão encontrada "
            f"em {path}"
        )

    return predictions


def _build_confusion_matrix(
    predictions: list[dict],
    labels: list[str],
) -> np.ndarray:
    label_to_index = {
        label: index
        for index, label
        in enumerate(labels)
    }

    matrix = np.zeros(
        (
            len(labels),
            len(labels),
        ),
        dtype=np.int32,
    )

    for prediction in predictions:
        expected = prediction[
            "expected_id"
        ]

        predicted = prediction[
            "predicted_top1"
        ]

        if expected not in label_to_index:
            raise ValueError(
                "Classe real desconhecida: "
                f"{expected}"
            )

        if predicted not in label_to_index:
            raise ValueError(
                "Classe prevista desconhecida: "
                f"{predicted}"
            )

        matrix[
            label_to_index[expected],
            label_to_index[predicted],
        ] += 1

    return matrix


def _calculate_metrics(
    matrix: np.ndarray,
    labels: list[str],
) -> tuple[
    dict,
    list[dict],
]:
    support = matrix.sum(
        axis=1
    )

    predicted_total = matrix.sum(
        axis=0
    )

    true_positive = np.diag(
        matrix
    ).astype(
        np.float64
    )

    false_positive = (
        predicted_total
        - true_positive
    )

    false_negative = (
        support
        - true_positive
    )

    precision = np.divide(
        true_positive,
        (
            true_positive
            + false_positive
        ),
        out=np.zeros_like(
            true_positive
        ),
        where=(
            true_positive
            + false_positive
        ) > 0,
    )

    recall = np.divide(
        true_positive,
        (
            true_positive
            + false_negative
        ),
        out=np.zeros_like(
            true_positive
        ),
        where=(
            true_positive
            + false_negative
        ) > 0,
    )

    f1 = np.divide(
        2
        * precision
        * recall,
        precision + recall,
        out=np.zeros_like(
            precision
        ),
        where=(
            precision
            + recall
        ) > 0,
    )

    total = int(
        matrix.sum()
    )

    correct = int(
        true_positive.sum()
    )

    accuracy = (
        correct / total
        if total
        else 0.0
    )

    summary = {
        "queries": total,
        "top1_correct": correct,
        "top1_accuracy": (
            accuracy
        ),
        "errors": (
            total - correct
        ),
        "precision_macro": float(
            precision.mean()
        ),
        "recall_macro": float(
            recall.mean()
        ),
        "f1_macro": float(
            f1.mean()
        ),
    }

    per_class = []

    for index, label in enumerate(
        labels
    ):
        per_class.append(
            {
                "individual_id": (
                    label
                ),
                "support": int(
                    support[index]
                ),
                "precision": float(
                    precision[index]
                ),
                "recall": float(
                    recall[index]
                ),
                "f1": float(
                    f1[index]
                ),
            }
        )

    return (
        summary,
        per_class,
    )


def _save_confusion_csv(
    path: Path,
    labels: list[str],
    matrix: np.ndarray,
) -> None:
    rows = []

    for label, values in zip(
        labels,
        matrix,
        strict=True,
    ):
        row = {
            "expected_id": label
        }

        for (
            predicted_label,
            value,
        ) in zip(
            labels,
            values,
            strict=True,
        ):
            row[
                predicted_label
            ] = int(value)

        rows.append(
            row
        )

    write_csv(
        path,
        [
            "expected_id",
            *labels,
        ],
        rows,
    )


def _save_confusion_png(
    path: Path,
    labels: list[str],
    matrix: np.ndarray,
    title: str,
) -> None:
    figure, axis = (
        plt.subplots(
            figsize=(
                14,
                12,
            )
        )
    )

    image = axis.imshow(
        matrix,
        interpolation="nearest",
        cmap="Blues",
    )

    colorbar = (
        figure.colorbar(
            image,
            ax=axis,
            fraction=0.046,
            pad=0.04,
        )
    )

    colorbar.set_label(
        "Quantidade de consultas"
    )

    axis.set_title(
        title
    )

    axis.set_xlabel(
        "Indivíduo predito"
    )

    axis.set_ylabel(
        "Indivíduo real"
    )

    positions = np.arange(
        len(labels)
    )

    axis.set_xticks(
        positions
    )

    axis.set_yticks(
        positions
    )

    axis.set_xticklabels(
        labels,
        rotation=90,
    )

    axis.set_yticklabels(
        labels
    )

    maximum = (
        int(matrix.max())
        if matrix.size
        else 0
    )

    threshold = (
        maximum / 2
        if maximum
        else 0
    )

    for row_index in range(
        matrix.shape[0]
    ):
        for column_index in range(
            matrix.shape[1]
        ):
            value = int(
                matrix[
                    row_index,
                    column_index,
                ]
            )

            if value == 0:
                continue

            text_color = (
                "white"
                if value
                > threshold
                else "black"
            )

            axis.text(
                column_index,
                row_index,
                str(value),
                horizontalalignment=(
                    "center"
                ),
                verticalalignment=(
                    "center"
                ),
                color=text_color,
                fontsize=8,
            )

    figure.tight_layout()

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


def _build_transformation_comparison(
    predictions_by_method: dict[
        str,
        list[dict],
    ],
) -> list[dict]:
    transformations = sorted(
        {
            prediction[
                "transformation"
            ]
            for predictions
            in predictions_by_method.values()
            for prediction
            in predictions
        }
    )

    rows = []

    for transformation in transformations:
        result = {
            "transformation": (
                transformation
            )
        }

        for (
            method,
            predictions,
        ) in predictions_by_method.items():
            slug = METHOD_FILES[
                method
            ]["slug"]

            selected = [
                prediction
                for prediction
                in predictions
                if prediction[
                    "transformation"
                ]
                == transformation
            ]

            total = len(
                selected
            )

            top1_correct = sum(
                int(
                    prediction[
                        "top1_correct"
                    ]
                )
                for prediction
                in selected
            )

            top3_correct = sum(
                int(
                    prediction[
                        "top3_correct"
                    ]
                )
                for prediction
                in selected
            )

            result[
                f"{slug}_queries"
            ] = total

            result[
                (
                    f"{slug}_"
                    "top1_accuracy"
                )
            ] = (
                top1_correct
                / total
                if total
                else 0.0
            )

            result[
                (
                    f"{slug}_"
                    "top3_accuracy"
                )
            ] = (
                top3_correct
                / total
                if total
                else 0.0
            )

        rows.append(
            result
        )

    return rows


def run_final_evaluation(
    reports_dir: str | Path,
) -> dict:
    reports_root = Path(
        reports_dir
    )

    if not reports_root.exists():
        raise FileNotFoundError(
            "Diretório de relatórios "
            "não encontrado: "
            f"{reports_root}"
        )

    output_root = (
        reports_root
        / "final"
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions_by_method = {}
    prediction_files = {}
    all_predictions = []

    for (
        method,
        settings,
    ) in METHOD_FILES.items():
        predictions_path = (
            _find_predictions_file(
                reports_root,
                settings["filename"],
            )
        )

        predictions = (
            _load_predictions(
                predictions_path,
                method,
            )
        )

        predictions_by_method[
            method
        ] = predictions

        prediction_files[
            method
        ] = str(
            predictions_path
            .as_posix()
        )

        all_predictions.extend(
            predictions
        )

    labels = sorted(
        {
            prediction[
                "expected_id"
            ]
            for prediction
            in all_predictions
        }
    )

    write_csv(
        output_root
        / "all_predictions.csv",
        [
            "method",
            "query",
            "expected_id",
            "transformation",
            "predicted_top1",
            "top1_correct",
            "top3_correct",
        ],
        all_predictions,
    )

    comparison_rows = []
    class_metrics_rows = []

    final_metrics = {
        "individuals": len(
            labels
        ),
        "total_predictions": len(
            all_predictions
        ),
        "prediction_files": (
            prediction_files
        ),
        "methods": {},
    }

    for (
        method,
        predictions,
    ) in predictions_by_method.items():
        slug = METHOD_FILES[
            method
        ]["slug"]

        matrix = (
            _build_confusion_matrix(
                predictions,
                labels,
            )
        )

        (
            metrics,
            per_class,
        ) = _calculate_metrics(
            matrix,
            labels,
        )

        top3_correct = sum(
            int(
                prediction[
                    "top3_correct"
                ]
            )
            for prediction
            in predictions
        )

        top3_accuracy = (
            top3_correct
            / len(predictions)
            if predictions
            else 0.0
        )

        metrics[
            "top3_correct"
        ] = top3_correct

        metrics[
            "top3_accuracy"
        ] = top3_accuracy

        final_metrics[
            "methods"
        ][method] = metrics

        comparison_rows.append(
            {
                "method": method,
                "queries": metrics[
                    "queries"
                ],
                "top1_correct": (
                    metrics[
                        "top1_correct"
                    ]
                ),
                "top1_accuracy": (
                    metrics[
                        "top1_accuracy"
                    ]
                ),
                "top3_correct": (
                    top3_correct
                ),
                "top3_accuracy": (
                    top3_accuracy
                ),
                "errors": metrics[
                    "errors"
                ],
                "precision_macro": (
                    metrics[
                        "precision_macro"
                    ]
                ),
                "recall_macro": (
                    metrics[
                        "recall_macro"
                    ]
                ),
                "f1_macro": metrics[
                    "f1_macro"
                ],
            }
        )

        for class_metrics in per_class:
            class_metrics_rows.append(
                {
                    "method": method,
                    **class_metrics,
                }
            )

        _save_confusion_csv(
            output_root
            / (
                "confusion_matrix_"
                f"{slug}.csv"
            ),
            labels,
            matrix,
        )

        _save_confusion_png(
            output_root
            / (
                "confusion_matrix_"
                f"{slug}.png"
            ),
            labels,
            matrix,
            (
                "Matriz de confusão - "
                f"{method}"
            ),
        )

    write_csv(
        output_root
        / "methods_comparison.csv",
        [
            "method",
            "queries",
            "top1_correct",
            "top1_accuracy",
            "top3_correct",
            "top3_accuracy",
            "errors",
            "precision_macro",
            "recall_macro",
            "f1_macro",
        ],
        comparison_rows,
    )

    write_csv(
        output_root
        / "class_metrics.csv",
        [
            "method",
            "individual_id",
            "support",
            "precision",
            "recall",
            "f1",
        ],
        class_metrics_rows,
    )

    transformation_rows = (
        _build_transformation_comparison(
            predictions_by_method
        )
    )

    transformation_fields = [
        "transformation"
    ]

    for method in METHOD_FILES:
        slug = METHOD_FILES[
            method
        ]["slug"]

        transformation_fields.extend(
            [
                f"{slug}_queries",
                (
                    f"{slug}_"
                    "top1_accuracy"
                ),
                (
                    f"{slug}_"
                    "top3_accuracy"
                ),
            ]
        )

    write_csv(
        output_root
        / (
            "transformation_comparison.csv"
        ),
        transformation_fields,
        transformation_rows,
    )

    final_metrics[
        "transformations"
    ] = transformation_rows

    write_json(
        output_root
        / "final_metrics.json",
        final_metrics,
    )

    return final_metrics