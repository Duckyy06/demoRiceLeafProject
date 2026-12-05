import numpy as np


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def build_prototypes(embeddings: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    prototypes: dict[str, np.ndarray] = {}
    for label in np.unique(labels):
        mask = labels == label
        class_vectors = embeddings[mask]
        center = class_vectors.mean(axis=0)
        prototypes[str(label)] = normalize(center)
    return prototypes


def detect_prototype(
    embeddings: np.ndarray,
    labels: np.ndarray,
    prototypes: dict[str, np.ndarray],
    image_names: np.ndarray,
) -> list[dict]:
    results: list[dict] = []
    class_names = list(prototypes.keys())
    prototype_matrix = np.stack([prototypes[name] for name in class_names], axis=0)
    similarities = embeddings @ prototype_matrix.T

    for i in range(len(embeddings)):
        current_label = str(labels[i])
        current_index = class_names.index(current_label)
        current_similarity = float(similarities[i, current_index])

        if len(class_names) < 2:
            alternative_label = current_label
            alternative_similarity = current_similarity
            score = 0.0
        else:
            alternative_scores = similarities[i].copy()
            alternative_scores[current_index] = -999.0
            best_index = int(np.argmax(alternative_scores))
            alternative_label = class_names[best_index]
            alternative_similarity = float(similarities[i, best_index])
            gap = alternative_similarity - current_similarity
            score = float(np.clip(0.5 + gap / 2.0, 0.0, 1.0))

        results.append({
            "image_name": image_names[i],
            "current_label": current_label,
            "prototype_predicted_label": alternative_label,
            "current_similarity": current_similarity,
            "alternative_similarity": alternative_similarity,
            "prototype_score": score,
        })

    return results
