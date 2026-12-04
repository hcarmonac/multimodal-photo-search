import numpy as np
from sklearn.cluster import HDBSCAN

from src.config import CLUSTER_LABEL_CANDIDATES, MIN_CLUSTER_SIZE
from src.encoders import MultimodalEncoder

NOISE_LABEL = "Sin clúster"


def find_clusters(coords_2d: np.ndarray, min_cluster_size: int = MIN_CLUSTER_SIZE) -> np.ndarray:
    """Agrupa los puntos del mapa 2D con HDBSCAN. Devuelve -1 para los puntos sin clúster."""
    if len(coords_2d) < min_cluster_size:
        return np.full(len(coords_2d), -1)
    return HDBSCAN(min_cluster_size=min_cluster_size, copy=True).fit_predict(coords_2d)


def name_clusters(
    cluster_ids: np.ndarray,
    embeddings: list[list[float]],
    encoder: MultimodalEncoder,
    candidates: list[str] = CLUSTER_LABEL_CANDIDATES,
) -> list[str]:
    """Pone nombre a cada clúster eligiendo la etiqueta de texto más parecida a su embedding medio."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    label_vectors = np.asarray(
        [encoder.encode_text(f"una foto de {label}") for label in candidates],
        dtype=np.float32,
    )

    names: dict[int, str] = {}
    used: dict[str, int] = {}
    for cluster_id in sorted(set(cluster_ids.tolist()) - {-1}):
        centroid = matrix[cluster_ids == cluster_id].mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        label = candidates[int(np.argmax(label_vectors @ centroid))]

        # Si dos clústeres reciben la misma etiqueta, se numeran para distinguirlos
        used[label] = used.get(label, 0) + 1
        names[cluster_id] = label.capitalize() if used[label] == 1 else f"{label.capitalize()} {used[label]}"

    return [names.get(cluster_id, NOISE_LABEL) for cluster_id in cluster_ids.tolist()]
