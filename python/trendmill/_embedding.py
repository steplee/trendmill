"""Private paired embedding snapshots. This optional path is intentionally
separate from the common writer and reader APIs.
"""

from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO
import json
import logging
import math
import time

_LOGGER = logging.getLogger(__name__)


def _plain(value):
    if hasattr(value, "item"):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError("embedding metadata values must be finite JSON scalars")


def _image_png(image, side):
    from PIL import Image

    if hasattr(image, "detach"):
        image = image.detach().cpu()
        if image.ndim == 3:
            image = image.permute(1, 2, 0)
            if image.shape[-1] == 1:
                image = image.squeeze(-1)
        if image.is_floating_point():
            image = image.float().clamp(0, 1).mul(255).round().byte()
        image = image.contiguous().numpy()
    elif not isinstance(image, Image.Image) and getattr(getattr(image, "dtype", None), "kind", None) == "f":
        image = (image.clip(0, 1) * 255).round().astype("uint8")

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    image = image.copy()
    image.thumbnail((side, side), Image.Resampling.LANCZOS)
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def _pair_distance(a, b, metric):
    import numpy as np

    if metric == "euclidean":
        return float(np.linalg.norm(a - b))
    if metric == "cosine":
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        return 1.0 if denominator == 0 else float(np.clip(1 - np.dot(a, b) / denominator, 0, 2))
    raise ValueError("pair-distance metric must be 'cosine' or 'euclidean'")


def log_snapshot(
    writer,
    tag,
    features,
    point_ids,
    pairs,
    *,
    step,
    images_by_id=None,
    metadata=None,
    metric="cosine",
    n_neighbors=15,
    min_dist=0.1,
    seed=0,
    thumbnail_side=160,
):
    """Fit and record a sparse, paired UMAP view for one explicit snapshot.

    ``features`` is an N by D matrix. ``point_ids`` identifies its rows;
    ``pairs`` contains point-ID pairs; ``images_by_id`` may contain only the
    subset of point images to show on hover. Metadata columns are sequences
    with one value per point, for example ``{"class": labels}``.
    Install ``trendmill[embedding]`` to use this specialized helper.
    """
    try:
        import numpy as np
        import umap
    except ImportError as error:
        raise RuntimeError("paired embedding snapshots require 'pip install trendmill[embedding]'") from error

    if not isinstance(tag, str) or not tag:
        raise ValueError("tag must be a nonempty string")
    if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 0:
        raise ValueError("step must be a nonnegative integer")
    if not isinstance(thumbnail_side, int) or thumbnail_side < 1:
        raise ValueError("thumbnail_side must be a positive integer")
    if not isinstance(n_neighbors, int) or n_neighbors < 2:
        raise ValueError("n_neighbors must be at least 2")
    if not math.isfinite(float(min_dist)) or min_dist < 0:
        raise ValueError("min_dist must be finite and nonnegative")
    if metric not in {"cosine", "euclidean"}:
        raise ValueError("metric must be 'cosine' or 'euclidean'")

    if hasattr(features, "detach"):
        features = features.detach().float().cpu().numpy()
    matrix = np.asarray(features, dtype=np.float32)
    ids = [str(value) for value in point_ids]
    if matrix.ndim != 2 or len(matrix) != len(ids) or matrix.shape[0] < 3 or matrix.shape[1] < 1:
        raise ValueError("features must be an N by D matrix with at least three identified points")
    if (not np.isfinite(matrix).all() or len(set(ids)) != len(ids)
            or any(not value or len(value.encode("utf-8")) > 256 or any(char in value for char in "\0\n\r")
                   for value in ids)):
        raise ValueError("features must be finite and point IDs must be unique nonempty values")
    id_index = {point_id: index for index, point_id in enumerate(ids)}
    normalized_pairs = []
    seen_pairs = set()
    paired_ids = set()
    pair_distances = {}
    for left, right in pairs:
        left, right = str(left), str(right)
        if left == right or left not in id_index or right not in id_index:
            raise ValueError("each pair must contain two distinct known point IDs")
        key = tuple(sorted((left, right)))
        if key in seen_pairs or left in paired_ids or right in paired_ids:
            raise ValueError("each point can occur in at most one pair")
        seen_pairs.add(key)
        paired_ids.update((left, right))
        normalized_pairs.append([left, right])
        distance = _pair_distance(matrix[id_index[left]], matrix[id_index[right]], metric)
        pair_distances[left] = pair_distances[right] = distance

    metadata = {} if metadata is None else metadata
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must map field names to per-point sequences")
    columns = {}
    for field, values in metadata.items():
        if not isinstance(field, str) or not field or isinstance(values, (str, bytes)):
            raise ValueError("metadata fields need names and one sequence value per point")
        if hasattr(values, "detach"):
            values = values.detach().cpu().reshape(-1).tolist()
        values = list(values)
        if len(values) != len(ids):
            raise ValueError(f"metadata field {field!r} must have one value per point")
        columns[field] = [_plain(value) for value in values]

    images_by_id = {} if images_by_id is None else images_by_id
    if not isinstance(images_by_id, Mapping) or any(str(key) not in id_index for key in images_by_id):
        raise ValueError("images_by_id must map known point IDs to images")

    model = umap.UMAP(
        n_components=2,
        n_neighbors=min(n_neighbors, len(ids) - 1),
        min_dist=float(min_dist),
        metric=metric,
        random_state=int(seed),
        transform_seed=int(seed),
        n_jobs=1,
        low_memory=True,
    )
    _LOGGER.info(
        "UMAP start: tag=%s step=%d points=%d pairs=%d images=%d dimensions=%d metric=%s",
        tag, step, len(ids), len(normalized_pairs), len(images_by_id), matrix.shape[1], metric,
    )
    started = time.perf_counter()
    try:
        coordinates = np.asarray(model.fit_transform(matrix), dtype=np.float32)
    except Exception:
        _LOGGER.info("UMAP failed: tag=%s step=%d points=%d elapsed=%.2fs",
                     tag, step, len(ids), time.perf_counter() - started)
        raise
    _LOGGER.info("UMAP done: tag=%s step=%d points=%d elapsed=%.2fs",
                 tag, step, len(ids), time.perf_counter() - started)
    if coordinates.shape != (len(ids), 2) or not np.isfinite(coordinates).all():
        raise ValueError("UMAP produced invalid coordinates")

    image_bytes = {str(point_id): _image_png(image, thumbnail_side)
                   for point_id, image in images_by_id.items()}
    points = []
    for index, point_id in enumerate(ids):
        pair_distance = pair_distances.get(point_id)
        points.append({
            "id": point_id,
            "x": float(coordinates[index, 0]),
            "y": float(coordinates[index, 1]),
            "has_image": point_id in image_bytes,
            "metadata": {field: values[index] for field, values in columns.items()},
            "pair_distance": pair_distance,
        })
    payload = json.dumps(
        {
            "points": points,
            "pairs": normalized_pairs,
            "umap": {
                "metric": metric,
                "n_neighbors": min(n_neighbors, len(ids) - 1),
                "min_dist": float(min_dist),
                "seed": int(seed),
            },
        },
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")

    # Write images first; the snapshot is the commit record that makes them visible.
    for point_id, png in image_bytes.items():
        writer._writer.embedding_image(int(step), tag, point_id, png)
    writer._writer.embedding_snapshot(int(step), tag, payload)
    return coordinates
