"""Publish bounded previews while a Trendmill Live panel is open."""

import base64
from io import BytesIO
from itertools import islice
import json
from math import prod
from os import environ
from threading import Event, Lock, Thread
from time import monotonic
from urllib.parse import urlencode
from urllib.request import Request, urlopen

_MAX_BYTES = 2 * 1024 * 1024


class LivePublisher:
    """Preview one named stream. Use as a context manager around training."""

    def __init__(self, backend, project_id, run, *, stream="preview", enabled=True):
        query = urlencode({"run": run, "stream": stream})
        url = f"{backend.rstrip('/')}/api/v1/projects/{int(project_id)}/live"
        self._url = f"{url}?{query}"
        self._demand_url = f"{url}/demand?{query}"
        self._enabled = enabled and environ.get("RANK", "0") == "0"
        self._closed = Event()
        self._wake = Event()
        self._lock = Lock()
        self._until = self._next_frame = 0
        self._pending = None
        self._thread = None

    def __enter__(self):
        if self._enabled and self._thread is None and not self._closed.is_set():
            self._thread = Thread(target=self._work, name="trendmill-live", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._closed.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join()

    def request(self, step):
        """Reserve a preview opportunity, or return a false context manager."""
        now = monotonic()
        if now >= self._until or self._closed.is_set():
            return _Preview(None, step)
        with self._lock:
            if now >= self._until or now < self._next_frame:
                return _Preview(None, step)
            self._next_frame = now + 1
            return _Preview(self, step)

    def _submit(self, frame):
        with self._lock:
            if monotonic() < self._until and not self._closed.is_set():
                self._pending = frame
                self._wake.set()

    def _work(self):
        next_poll = 0
        while not self._closed.is_set():
            now = monotonic()
            if now >= next_poll:
                until = 0
                try:
                    with urlopen(self._demand_url, timeout=1) as response:
                        until = now + int(response.read(64)) / 1000
                except (OSError, ValueError):
                    pass
                with self._lock:
                    self._until = until
                next_poll = now + 1

            self._wake.clear()
            with self._lock:
                frame, self._pending = self._pending, None
            if self._closed.is_set():
                break
            if frame is not None and monotonic() < self._until:
                try:
                    request = Request(self._url, data=frame, method="PUT",
                                      headers={"Content-Type": "application/json"})
                    with urlopen(request, timeout=1):
                        pass
                except OSError:
                    pass
            self._wake.wait(max(0, next_poll - monotonic()))


class _Preview:
    def __init__(self, publisher, step):
        self._publisher = publisher
        self._step = step
        self._images = []
        self._tensors = []

    def __bool__(self):
        return self._publisher is not None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_exc):
        if self and exc_type is None and (self._images or self._tensors):
            payload = json.dumps({"step": int(self._step), "images": self._images,
                                  "tensors": self._tensors}).encode()
            if len(payload) <= _MAX_BYTES:
                self._publisher._submit(payload)

    def indices(self, size, max_items=8):
        """Choose evenly spaced indices starting at zero."""
        count = max(0, min(size, max_items, 8))
        return [i * size // count for i in range(count)] if self else []

    def send_images(self, tag, images):
        if not self:
            return
        from . import _as_image

        for image in islice(images, 8 - len(self._images)):
            preview = _as_image(image).convert("RGB")
            preview.thumbnail((384, 384))
            with BytesIO() as buffer:
                preview.save(buffer, format="JPEG", quality=80)
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            self._images.append({"tag": str(tag)[:128], "jpeg": encoded})

    def send_tensor(self, tag, tensor):
        if not self or len(self._tensors) >= 8:
            return
        shape = list(tensor.shape)
        if prod(shape) > 256:
            raise ValueError("Pass a tensor slice with at most 256 values")
        from . import _sequence

        values = _sequence(tensor)
        self._tensors.append({"tag": str(tag)[:128], "shape": shape,
                              "dtype": str(tensor.dtype),
                              "values": [str(value) for value in values]})
