"""Training progress summaries and run-local Python logging."""

import logging
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


_PROGRESS_LOGGER = logging.getLogger("trendmill.progress")
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_LOG_LINE_WIDTH = 240
_LOG_PREFIX_WIDTH = len("2000-01-01 00:00:00 INFO trendmill.progress: ")


def configure_logging(run_dir):
    """Append DEBUG logs to ``training.log`` and send INFO logs to stdout."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "training.log"
    root = logging.getLogger()

    managed = [handler for handler in root.handlers
               if getattr(handler, "_trendmill_managed", False)]
    if (any(getattr(handler, "_trendmill_log_path", None) == str(log_path)
            for handler in managed)
            and any(getattr(handler, "_trendmill_stdout", False) for handler in managed)):
        return log_path

    for handler in managed:
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    file_handler._trendmill_managed = True
    file_handler._trendmill_log_path = str(log_path)
    root.addHandler(file_handler)

    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setLevel(logging.INFO)
    stdout_handler.setFormatter(formatter)
    stdout_handler._trendmill_managed = True
    stdout_handler._trendmill_stdout = True
    root.addHandler(stdout_handler)
    root.setLevel(logging.DEBUG)
    return log_path


def _format_number(value):
    text = f"{value:.5g}"
    return re.sub(r"e([+-])0+(\d+)$", r"e\1\2", text)


def _metric_layout(tags):
    parents = [tag.rpartition("/")[0] for tag in tags if "/" in tag]
    grouped = {parent for parent, count in Counter(parents).items() if count > 1}
    layout = []
    members = defaultdict(list)
    emitted = set()
    for tag in tags:
        parent, separator, name = tag.rpartition("/")
        if separator and parent in grouped:
            if parent not in emitted:
                layout.append(("group", parent))
                emitted.add(parent)
            members[("group", parent)].append((tag, name))
        else:
            layout.append(("metric", tag))
            members[("metric", tag)].append((tag, tag))
    return layout, members


def _format_metrics(progress_set, averages, max_width):
    cells = {}
    for tag in progress_set["tags"]:
        parent, separator, name = tag.rpartition("/")
        label = name if separator and parent in progress_set["groups"] else tag
        value = _format_number(averages[tag]) if tag in averages else "—"
        cell = f"{label}={value}"
        progress_set["cell_widths"][tag] = max(progress_set["cell_widths"][tag], len(cell))
        cells[tag] = cell

    blocks = []
    for kind, name in progress_set["layout"]:
        fields = progress_set["members"][(kind, name)]
        if kind == "group":
            blocks.extend(_group_chunks(
                name, fields, max_width, cells, progress_set["cell_widths"],
            ))
        else:
            tag = fields[0][0]
            blocks.append(cells[tag].ljust(progress_set["cell_widths"][tag]))

    lines = []
    current = []
    current_width = 0
    for block in blocks:
        width = len(block)
        extra_width = width + (1 if current else 0)
        if current and current_width + extra_width > max_width:
            lines.append(" ".join(current).rstrip())
            current = []
            current_width = 0
        current.append(block)
        current_width += width + (1 if len(current) > 1 else 0)
    if current:
        lines.append(" ".join(current).rstrip())
    return lines


def _group_chunks(name, fields, max_width, cells, cell_widths):
    """Render a parent group, splitting it at field boundaries to fit a row."""
    overhead = len(name) + 3
    chunks = []
    current = []
    current_width = 0
    for field in fields:
        field_width = cell_widths[field[0]]
        extra_width = field_width + (1 if current else 0)
        if current and overhead + current_width + extra_width > max_width:
            chunks.append(current)
            current = []
            current_width = 0
            extra_width = field_width
        current.append(field)
        current_width += extra_width
    if current:
        chunks.append(current)

    output = []
    for chunk in chunks:
        widths = [cell_widths[tag] for tag, _ in chunk]
        rendered = [cells[tag].ljust(width) for (tag, _), width in zip(chunk[:-1], widths[:-1])]
        rendered.append(cells[chunk[-1][0]])
        block = f"{name}/[{' '.join(rendered)}]"
        block_width = overhead + sum(widths) + len(chunk) - 1
        output.append(block.ljust(block_width))
    return output


class ProgressLogger:
    """Collect selected scalar values and emit scheduled window averages."""

    def __init__(self):
        self._sets = []

    def add(self, every, tags):
        if isinstance(every, bool) or not isinstance(every, int) or every < 1:
            raise ValueError("progress interval must be a positive integer")
        if isinstance(tags, str):
            raise TypeError("progress tags must be a sequence of tag strings")
        tags = tuple(tags)
        if not tags or any(not isinstance(tag, str) or not tag for tag in tags):
            raise ValueError("progress tags must contain nonempty strings")
        if len(set(tags)) != len(tags):
            raise ValueError("progress tags must be unique")
        layout, members = _metric_layout(tags)
        groups = {name for kind, name in layout if kind == "group"}
        self._sets.append({
            "every": every,
            "tags": tags,
            "values": defaultdict(list),
            "layout": layout,
            "members": members,
            "groups": groups,
            "cell_widths": {tag: 0 for tag in tags},
            "step_width": len(str(every)),
        })

    def collect(self, records):
        for progress_set in self._sets:
            selected = set(progress_set["tags"])
            for tag, value in records:
                if tag in selected:
                    progress_set["values"][tag].append(value)

    def emit(self, step):
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a nonnegative integer")
        if step == 0:
            return
        for progress_set in self._sets:
            if step % progress_set["every"]:
                continue
            values = progress_set["values"]
            averages = {
                tag: math.fsum(samples) / len(samples)
                for tag, samples in values.items() if samples
            }
            values.clear()
            if averages:
                progress_set["step_width"] = max(progress_set["step_width"], len(str(step)))
                step_prefix = f"{step:>{progress_set['step_width']}}: "
                max_width = max(1, _LOG_LINE_WIDTH - _LOG_PREFIX_WIDTH - len(step_prefix))
                for line in _format_metrics(progress_set, averages, max_width):
                    _PROGRESS_LOGGER.info("%s%s", step_prefix, line)
