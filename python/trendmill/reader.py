"""Read and summarize local Trendmill runs."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from ._native import SegmentReader

_KINDS = {"scalar", "histogram", "text", "image", "self_attention", "image_attention"}


def _unpack_attention(event):
    payload = event.pop("payload")
    offset = 4 + int.from_bytes(payload[:4], "little")
    header = json.loads(payload[4:offset])

    def take(length):
        nonlocal offset
        chunk = payload[offset:offset + length]
        offset += length
        return chunk

    if event["kind"] == "self_attention":
        event["layout"] = header["layout"]
        event["images"] = [take(length) for length in header["image_lengths"]]
        event["transforms"] = header["transforms"]
        event["weights"] = take(len(payload) - offset)
    else:
        for side in header["sides"]:
            side["images"] = [take(length) for length in side.pop("image_lengths")]
        for layer in header["layers"]:
            for matrix in layer["matrices"]:
                if matrix is not None:
                    matrix["weights"] = take(matrix.pop("length"))
        event["sides"] = header["sides"]
        event["layers"] = header["layers"]


class RunReader:
    """Read a .tml segment, a segment directory, or a run directory."""

    def __init__(self, path):
        self.path = Path(path).absolute()

    def _segments(self):
        if self.path.is_file():
            return [self.path]
        directory = self.path / ".trendmill"
        if not directory.is_dir():
            directory = self.path
        return sorted(
            path for path in directory.iterdir()
            if path.suffix == ".tml" and path.is_file() and not path.is_symlink()
        )

    def _events(self, kind, tag, start, end, *, metadata=False):
        if kind is not None and kind not in _KINDS:
            raise ValueError(f"unknown event kind: {kind!r}")
        for bound in (start, end):
            if bound is not None and (not isinstance(bound, int) or not 0 <= bound < 2**64):
                raise ValueError("step bounds must be unsigned 64-bit integers")
        if start is not None and end is not None and start > end:
            raise ValueError("start must be less than or equal to end")

        for path in self._segments():
            reader = SegmentReader(path)
            while (event := reader.next(kind, tag, start, end, metadata)) is not None:
                if not metadata and event["kind"] in {"self_attention", "image_attention"}:
                    _unpack_attention(event)
                yield event

    def events(self, *, kind=None, tag=None, start=None, end=None) -> Iterator[dict]:
        """Stream dictionaries in segment and file order with inclusive step bounds."""
        return self._events(kind, tag, start, end)

    def tags(self) -> dict[str, list[str]]:
        """Return the kinds present and their sorted, unique tags."""
        kinds = defaultdict(set)
        for event in self._events(None, None, None, None, metadata=True):
            kinds[event["kind"]].add(event["tag"])
        return {kind: sorted(tags) for kind, tags in sorted(kinds.items())}

    def scalars(self, tag, *, start=None, end=None) -> list[dict]:
        """Return stored scalar points sorted by step, preserving duplicate steps."""
        return sorted(
            self.events(kind="scalar", tag=tag, start=start, end=end),
            key=lambda event: event["step"],
        )

    def scalar_summary(self, tag, *, start=None, end=None) -> dict | None:
        """Summarize stored points using sample counts as weights."""
        count = 0
        average = 0.0
        minimum = float("inf")
        maximum = float("-inf")
        first = latest = None
        for point in self.events(kind="scalar", tag=tag, start=start, end=end):
            previous_count = count
            count += point["count"]
            if count:
                average = average * (previous_count / count) + point["avg"] * (point["count"] / count)
            minimum = min(minimum, point["min"])
            maximum = max(maximum, point["max"])
            if first is None or point["step"] < first["step"]:
                first = point
            if latest is None or point["step"] >= latest["step"]:
                latest = point
        if first is None:
            return None
        return {
            "tag": tag,
            "count": count,
            "avg": average,
            "min": minimum,
            "max": maximum,
            "first_step": first["step"],
            "last_step": latest["step"],
            "latest": latest,
        }
