"""Optional Trendmill visualizations."""

from .attention import log_image_attention, log_image_attention_layers, log_self_attention


def log_embedding_snapshot(writer, tag, features, point_ids, pairs, **kwargs):
    """Log a paired UMAP snapshot through a ``RunWriter``."""
    return writer.log_embedding_snapshot(tag, features, point_ids, pairs, **kwargs)

__all__ = ["log_embedding_snapshot", "log_image_attention", "log_image_attention_layers", "log_self_attention"]
