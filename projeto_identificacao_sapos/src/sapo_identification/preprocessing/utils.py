import cv2
import numpy as np


def largest_component(
    mask: np.ndarray,
) -> np.ndarray | None:
    """Retorna o maior componente conectado de uma máscara."""

    number_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )
    )

    if number_labels <= 1:
        return None

    largest_label = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    result = np.zeros_like(mask)
    result[labels == largest_label] = 255

    return result


def smooth(
    values: np.ndarray,
    window: int,
) -> np.ndarray:
    """Suaviza uma sequência por média móvel."""

    window = min(window, len(values))

    if window % 2 == 0:
        window -= 1

    if window < 3:
        return values

    kernel = (
        np.ones(window, dtype=np.float32)
        / window
    )

    pad = window // 2

    padded = np.pad(
        values,
        (pad, pad),
        mode="edge",
    )

    return np.convolve(
        padded,
        kernel,
        mode="valid",
    )