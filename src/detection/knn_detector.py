
import numpy as np

from sklearn.neighbors import NearestNeighbors


def detect_knn(
    embeddings,
    labels,
    image_names,
    k=10
):

    n = len(embeddings)

    if n < 2:
        raise ValueError("Dataset must contain at least 2 images")

    k = min(k, n - 1)

    searcher = NearestNeighbors(
        n_neighbors=k + 1,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1
    )

    searcher.fit(embeddings)

    distances, indices = searcher.kneighbors(embeddings)

    results = []

    for i in range(n):

        neighbor_indices = [
            j for j in indices[i]
            if j != i
        ][:k]

        neighbor_labels = labels[neighbor_indices]

        current_label = labels[i]

        agreement = np.mean(
            neighbor_labels == current_label
        )

        disagreement = 1.0 - agreement

        unique, counts = np.unique(
            neighbor_labels,
            return_counts=True
        )

        majority_label = unique[np.argmax(counts)]

        majority_ratio = counts.max() / len(neighbor_labels)

        results.append({

            "image_name": image_names[i],

            "current_label": current_label,

            "knn_predicted_label": majority_label,

            "knn_agreement": float(agreement),

            "knn_score": float(disagreement),

            "majority_ratio": float(majority_ratio),

            "neighbor_count": len(neighbor_indices)

        })

    return results
