"""Record self, cross, and joint image attention."""

from io import BytesIO
from operator import index

from PIL import Image

from .. import _as_image, _to_cpu


def _weights(weights, batch_size, query_cells, key_cells):
    if hasattr(weights, "shape"):
        shape = tuple(weights.shape)
        if len(shape) != 4 or shape[0] != batch_size or shape[1] < 1 or shape[2:] != (query_cells, key_cells):
            raise ValueError("weights must have shape [batch, heads, query cells, key cells]")
        if hasattr(weights, "detach"):
            weights = _to_cpu(weights)
        return shape[1], weights.reshape(-1).tolist()

    if len(weights) != batch_size or not len(weights[0]):
        raise ValueError("weights must contain at least one head per image")
    heads = len(weights[0])
    flat = []
    for sample in weights:
        if len(sample) != heads:
            raise ValueError("every image must have the same number of heads")
        for head in sample:
            if len(head) != query_cells or any(len(row) != key_cells for row in head):
                raise ValueError("each head must be a [query cells, key cells] matrix")
            for row in head:
                flat.extend(row)
    return heads, flat


def _images(images, cell_size):
    if isinstance(cell_size, (tuple, list)):
        cell_height, cell_width = map(index, cell_size)
    else:
        cell_height = cell_width = index(cell_size)
    if min(cell_width, cell_height) < 1:
        raise ValueError("cell size must be positive")

    encoded = []
    dimensions = None
    for image in images:
        if not isinstance(image, Image.Image) and not hasattr(image, "detach"):
            if getattr(image, "ndim", 0) == 3 and image.shape[-1] == 1:
                image = image[..., 0]
        image = _as_image(image)
        if image.mode not in ("L", "RGB"):
            image = image.convert("L" if image.mode in ("1", "I", "I;16", "F") else "RGB")
        if dimensions is None:
            dimensions = image.size
        if image.size != dimensions:
            raise ValueError("every image in the batch must have the same size")
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        encoded.append(buffer.getvalue())

    if dimensions is None:
        raise ValueError("expected at least one image")
    width, height = dimensions
    if width % cell_width or height % cell_height:
        raise ValueError("cell size must divide the image dimensions")
    cells = (width // cell_width) * (height // cell_height)
    return (width, height, cell_width, cell_height), encoded, cells


def log_self_attention(writer, tag, images, weights, step, cell_size):
    """Log a single self-attention layer for an unpaired batch."""
    shape, encoded, cells = _images(images, cell_size)
    heads, flat = _weights(weights, len(encoded), cells, cells)
    writer._writer.self_attention(step, tag, (*shape, heads), encoded, flat)


def log_image_attention(writer, tag, images, weights, step, cell_size, *,
                        mode="self", paired_images=None, paired_cell_size=None):
    """Log one layer. See log_image_attention_layers for the matrix layout."""
    log_image_attention_layers(
        writer, tag, images, [("Attention", mode, weights)], step, cell_size,
        paired_images=paired_images, paired_cell_size=paired_cell_size,
    )


def log_image_attention_layers(writer, tag, images, layers, step, cell_size, *,
                               paired_images=None, paired_cell_size=None):
    """Log ordered (name, mode, weights) layers for one shared image batch.

    Matrices have shape [batch, heads, query cells, key cells], in row-major
    cell order. For paired self layers pass (left_self, right_self). For
    cross layers pass (left_to_right, right_to_left). Use None for an absent
    direction. Joint weights use left cells followed by right cells on both
    axes. With unpaired images, pass a single self matrix.
    """
    shape, encoded, left = _images(images, cell_size)
    batches = [(shape, encoded)]
    right = None
    if paired_images is not None:
        right_shape, right_encoded, right = _images(
            paired_images, cell_size if paired_cell_size is None else paired_cell_size
        )
        if len(right_encoded) != len(encoded):
            raise ValueError("paired batches must have the same length")
        batches.append((right_shape, right_encoded))
    elif paired_cell_size is not None:
        raise ValueError("paired_cell_size requires paired_images")

    packed = []
    names = set()
    for name, mode, weights in layers:
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("layers need unique, nonempty names")
        names.add(name)
        if mode == "self" and right is None:
            matrices = [(weights, left, left)]
        elif mode == "joint" and right is not None:
            matrices = [(weights, left + right, left + right)]
        elif mode in ("self", "cross") and right is not None:
            first, second = weights
            matrices = ([(first, left, left), (second, right, right)] if mode == "self"
                        else [(first, left, right), (second, right, left)])
        else:
            raise ValueError("expected self attention or paired self, cross, or joint attention")
        flat = [None, None]
        heads = None
        for side, (matrix, query_cells, key_cells) in enumerate(matrices):
            if matrix is None:
                continue
            count, flat[side] = _weights(matrix, len(encoded), query_cells, key_cells)
            if heads is not None and count != heads:
                raise ValueError("both directions of a layer must have the same number of heads")
            heads = count
        if heads is None:
            raise ValueError("each layer needs at least one attention matrix")
        packed.append((name, mode, heads, *flat))
    if not packed:
        raise ValueError("expected at least one attention layer")
    writer._writer.image_attention(step, tag, batches, packed)
