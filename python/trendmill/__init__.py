"""Write and analyze local Trendmill runs."""

from io import BytesIO
from os import fsdecode
from pathlib import Path

from ._native import NativeWriter
from ._progress import ProgressLogger, configure_logging
from .reader import RunReader
from .live import LivePublisher


def _to_cpu(value):
    return value.detach().cpu() if hasattr(value, "detach") else value


def _sequence(value):
    value = _to_cpu(value)
    if hasattr(value, "reshape"):
        return value.reshape(-1).tolist()
    return list(value)


def _as_image(image):
    from PIL import Image

    if hasattr(image, "detach"):
        tensor = _to_cpu(image)
        if tensor.ndim == 3:
            tensor = tensor.permute(1, 2, 0)
            if tensor.shape[-1] == 1:
                tensor = tensor.squeeze(-1)
        if tensor.is_floating_point():
            tensor = tensor.float().clamp(0, 1).mul(255).round().byte()
        image = Image.fromarray(tensor.contiguous().numpy())
    elif not isinstance(image, Image.Image):
        if getattr(image, "ndim", None) == 3 and image.shape[-1] == 1:
            image = image[..., 0]
        if getattr(getattr(image, "dtype", None), "kind", None) == "f":
            image = (image.clip(0, 1) * 255).round().astype("uint8")
        image = Image.fromarray(image)
    return image


class RunWriter:
    def __init__(self, project_dir, run_path):
        self._run_dir = Path(fsdecode(project_dir)) / fsdecode(run_path)
        self._writer = NativeWriter(fsdecode(project_dir), fsdecode(run_path))
        self._progress = ProgressLogger()

    def log_scalar(self, tag, value, step):
        self.log_scalars({tag: value}, step)

    def log_scalars(self, values, step):
        records = []
        for tag, value in values.items():
            value = _to_cpu(value)
            if hasattr(value, "item"):
                value = value.item()
            records.append((tag, float(value)))
        self._writer.scalars(step, records)
        self._progress.collect(records)

    def add_progress(self, every, tags):
        """Print averaged values for these scalar tags every ``every`` steps.

        Call :meth:`progress` once after logging all metrics for a step. Each
        progress set keeps its own averaging window.
        """
        self._progress.add(every, tags)

    def progress(self, step):
        """Print any scheduled progress summaries for ``step``."""
        self._progress.emit(step)

    def configure_logging(self):
        """Append DEBUG logs to this run's ``training.log`` and print INFO logs."""
        return configure_logging(self._run_dir)

    def log_text(self, tag, text, step=None):
        """Record a text snapshot, optionally associated with a training step."""
        self._writer.text(tag, text, step)

    def log_image(self, tag, image, step, format="jpg"):
        """Log an image as JPEG (default) or PNG."""
        if not isinstance(format, str):
            raise TypeError("image format must be 'jpg', 'jpeg', or 'png'")
        normalized_format = format.lower().lstrip(".")
        if normalized_format in ("jpg", "jpeg"):
            image_format = "JPEG"
        elif normalized_format == "png":
            image_format = "PNG"
        else:
            raise ValueError("image format must be 'jpg', 'jpeg', or 'png'")
        image = _as_image(image)
        if image_format == "JPEG" and image.mode not in ("L", "RGB"):
            image = image.convert("RGB")
        buffer = BytesIO()
        image.save(buffer, format=image_format)
        self._writer.image(step, tag, buffer.getvalue())

    def log_image_file(self, tag, path, step):
        """Record an existing JPEG or PNG file using its original encoded bytes."""
        self._writer.image(step, tag, Path(fsdecode(path)).read_bytes())

    def log_histogram(self, tag, values, step, bins):
        """Bin samples using explicit edges. Tensors and arrays may have any shape."""
        self._writer.histogram(step, tag, _sequence(bins), _sequence(values))

    def log_histogram_counts(self, tag, counts, step, bins):
        """Record precomputed integer counts using explicit bin edges."""
        self._writer.histogram_counts(step, tag, _sequence(bins), _sequence(counts))

    def log_embedding_snapshot(self, tag, features, point_ids, pairs, *, step,
                               images_by_id=None, metadata=None, metric="cosine",
                               n_neighbors=15, min_dist=0.1, seed=0,
                               thumbnail_side=160):
        """Record a paired UMAP embedding snapshot and optional point images.

        Install ``trendmill[embedding]`` to enable this visualization.
        """
        from ._embedding import log_snapshot

        return log_snapshot(
            self, tag, features, point_ids, pairs, step=step,
            images_by_id=images_by_id, metadata=metadata, metric=metric,
            n_neighbors=n_neighbors, min_dist=min_dist, seed=seed,
            thumbnail_side=thumbnail_side,
        )

    def flush(self):
        self._writer.flush()

    def close(self):
        self._writer.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
