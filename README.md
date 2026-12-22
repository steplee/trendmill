# Trendmill

Trendmill logs PyTorch training scalars and images to binary files and displays runs across projects and backends.

## Start a backend

```sh
cargo run --release
```

Open http://127.0.0.1:7272 and use **Add project** with a directory on the backend. By default Trendmill listens on all IPv4 interfaces at port 7272. From another machine, open the server’s IP address on port 7272 or enter its HTTP URL under **Add backend**. Use these servers on a trusted network. The dashboard groups sidebar entries by host and includes same-named project directories from every configured backend.

## Install for user use

From this repository, install the server and Python package without root access:

```sh
cargo install --path . --locked --force && python3 -m pip install --user --break-system-packages --force-reinstall .
```

The server is installed as `trendmill` in `~/.cargo/bin`; add that directory to
`PATH` if needed. Start it from any directory with `trendmill`. The Python
package is installed to the current user's Python site. After changing this
repository, rerun the install command to rebuild and replace both installs.

An external project can then import the package with the same Python
interpreter used for installation:

```python
from trendmill import RunWriter

with RunWriter("/path/to/training-data", "project/run-1") as run:
    run.log_scalars({"train/loss": 0.25}, step=1)
```

## Log from training

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install maturin Pillow
maturin develop --release
```

```python
from trendmill import RunWriter

with RunWriter("/mnt/training", "resnet50/seed-1") as run:
    run.configure_logging()
    run.add_progress(every=50, tags=["train/loss", "train/accuracy"])
    run.add_progress(every=5_000, tags=["eval/accuracy", "eval/loss"])
    for step, (images, labels) in enumerate(loader, start=1):
        loss, accuracy = train_step(images, labels)
        run.log_scalars({"train/loss": loss, "train/accuracy": accuracy}, step)
        if step and step % 5_000 == 0:
            eval_loss, eval_accuracy = evaluate(model, validation_loader)
            run.log_scalars({"eval/loss": eval_loss, "eval/accuracy": eval_accuracy}, step)
        if step % 100 == 0:
            run.log_image("train/examples/input", images[0], step)
        # Call after logging all metrics for this step, including any eval metrics.
        run.progress(step)
```

`configure_logging()` sends INFO and higher messages to stdout and appends all
Python log levels to `training.log` in the run directory. Log records include a
local datetime; the file handler flushes each record so the file can be tailed
while training. `add_progress(every, tags)` selects scalar tags for a progress
line. Values are averaged since that progress set last printed, and multiple
sets can use different intervals. Call `progress(step)` once after logging the
step's metrics. Each line includes its metric names and values, with per-set
column widths retained as values grow; missing selected values appear as `—`.
Lines wrap at 240 characters including the datetime and logger prefix. Wrapped
rows repeat the step and metric labels so each row can be read independently.
Tags with a shared parent are grouped, for example
`loss/[l1=0.51201 ntxent=0.22321]`; a tag without siblings is printed in full.

Image logging accepts PIL images, NumPy arrays in HW or HWC layout, and PyTorch tensors in HW or CHW layout. It stores JPEG by default; pass `format="png"` for lossless PNG. Floating-point pixels are clipped to 0–1 and converted to 8-bit. Scalar values may be Python or NumPy scalars, or single-value PyTorch tensors; histogram samples, edges, and counts accept NumPy arrays and PyTorch tensors. PyTorch tensors are detached and moved to CPU at the logging API boundary. Logging CUDA tensors can synchronize the device, so log them at suitable intervals.

Use `run.log_image_file(tag, path, step)` to record a JPEG or PNG file with its original encoded bytes.

Steps are nonnegative integers. Scalar windows start at multiples of 50. If two updates for a tag in a window are fewer than ten steps apart, Trendmill stores the average, minimum, maximum, and count for that window. It stores sparse updates individually. Advance to the next window to publish the current one, or call `flush()` to commit a partial window. Closing commits all pending data. A flush, resume, or late update can produce separate records for the same window. Chart buckets combine averages using the recorded counts.

The dashboard plots averages with min/max ranges and can query stored points by step range. Image panels show the latest image at or before the chosen step. Run and metric paths use slash-separated groups, and selections persist in the browser per project.

Each run directory contains a `.trendmill` directory with numbered append-only segments. Use distinct run directories for concurrent writers. Reopening a run starts a new segment.

## Analyze local runs in Python

Use `RunReader` with a run directory, its `.trendmill` directory, or an
individual `.tml` segment. The reader uses local files directly.

```python
from trendmill import RunReader

run = RunReader("/mnt/training/resnet50/seed-1")
print(run.tags())
print(run.scalar_summary("train/loss", start=1_000))
points = run.scalars("train/loss", start=1_000, end=2_000)

for snapshot in run.events(kind="histogram", tag="eval/searchScores"):
    print(snapshot["step"], snapshot["entropy"], snapshot["counts"])
```

Every event has a `kind`, `tag`, and `step`. The remaining fields depend on
the event kind.

| Kind | Fields |
| --- | --- |
| `scalar` | `avg`, `min`, `max`, `count` |
| `histogram` | `bins` (edges), `counts`, `entropy` |
| `text` | `text`. Unstepped text has `step=None`. |
| `image` | `image` bytes and `format` (`"jpeg"` or `"png"`); PNG events also retain the `png` compatibility field |
| `self_attention` | `layout`, PNG `images`, per-head `transforms`, quantized `weights` bytes |
| `image_attention` | `sides` with grids and PNG images, and `layers` with modes, head counts, and quantized matrices |

Attention bytes use the row-major order described below. Each transform stores
a `min` and `max` for one batch item and head. Decode a byte `q` as
`min + (max - min) * q / 255`.

Step bounds are inclusive and apply to recorded steps. Scalar aggregates use
the window's starting step and represent the whole stored window.
`scalar_summary` weights averages by count and returns `None` when there are
no matching points. `scalars` sorts points by step and preserves duplicates.
`events` streams in segment and file order. Unstepped text appears in queries
without step bounds.

Each query scans the selected segments again. A live segment may end with a
partially written frame, which the reader skips until the next query. Invalid
headers and frame checksum errors raise `OSError` with the segment path.

## Log text

Store model descriptions, configuration text, or other text snapshots with `log_text`. The step is optional; stepped snapshots can be browsed in the **More → Text** panel.

```python
run.log_text("model", repr(model))
run.log_text("config", yaml_text)
run.log_text("model/summary", repr(model), step=step)
```

## Log histograms

Pass explicit, increasing bin edges. Each bin includes its lower edge. Only the
last bin includes its upper edge. Samples outside the edges and non-finite
samples are skipped.

```python
run.log_histogram("eval/searchScores", scores, step, bins=[-1.0, -0.5, 0.0, 0.5, 1.0])
```

Use `log_histogram_counts(tag, counts, step, bins=edges)` if you already have bin
counts. Trendmill stores the edges when the layout changes and writes compact
integer counts for each snapshot. The **Histograms** tab has a recorded-step
slider and a separate entropy timeline for each selected histogram. Entropy is
computed from the counts at query time, normalized by the logarithm of the
number of bins. Snapshots with zero total count have no entropy value.

## Log paired embeddings

Install `trendmill[embedding]` to enable paired UMAP snapshots. Points are joined
by IDs, and each point may have an image for hover. The snapshot and its images
are recorded at the requested step.

```python
run.log_embedding_snapshot(
    "eval/search", features, point_ids, pairs, step=step,
    images_by_id=images_by_id, thumbnail_side=96,
)
```

## Log image attention

```python
from trendmill.extra import log_image_attention, log_image_attention_layers

log_image_attention(run, "eval/vision/self", images, weights, step, cell_size=16)

log_image_attention_layers(
    run, "eval/vision/paired", left_images,
    [
        ("Layer 1", "self", (left_self, right_self)),
        ("Layer 2", "cross", (left_to_right, right_to_left)),
        ("Layer 3", "joint", joint),
    ],
    step, cell_size=16, paired_images=right_images, paired_cell_size=(8, 16),
)
```

Pass matrices shaped `[batch, heads, query_cells, key_cells]` with row-major
cell order. For paired self attention, pass the two within-image matrices.
For cross attention, pass the left-to-right and right-to-left matrices.
Use `None` for an absent direction. Joint uses a single matrix with left
cells followed by right cells on both axes. The two image batches must
have the same length. Each side may have its own dimensions and cell size.

Use a list of PIL images, a PyTorch batch in BHW or BCHW layout, or a NumPy
batch in BHW or BHWC layout. A cell size is a pixel count or a
`(height, width)` pair and must divide the corresponding image dimensions.

In **More → Image Attention**, one recorded-step slider drives all layers
in a panel. Each layer displays the image pair at native resolution and
defaults to averaging heads. In a layered panel, batch items share one
horizontal row per layer, and the rows scroll together. Hover a cell to
inspect that same batch item and query cell in every layer. Layers share a single stored image batch and use 8-bit
affine quantization per image, direction, and head.

Existing `log_self_attention` calls and recorded self-attention runs still work.

## View live training previews

Click **Live** next to a run in the dashboard. The publisher needs the backend
URL, the project ID from `/api/v1/projects`, and the run name shown in the
dashboard. The run must already appear in the catalog through normal logging.

```python
from trendmill import LivePublisher

with LivePublisher("http://localhost:7272", 1, "seed-1") as live:
    for step, (images, labels) in enumerate(loader, start=1):
        train_step(images, labels)
        with live.request(step) as preview:
            if preview:
                indices = preview.indices(len(images), max_items=4)
                preview.send_images("inputs", [images[i] for i in indices])
                preview.send_tensor("labels", labels[indices])
```

Keep preview-only computation inside the guard. For example, four indices in
a batch of sixteen are `0, 4, 8, 12`. The publisher offers at most one frame
per second, with up to eight JPEG images and eight tensor slices per frame.
Each tensor slice can contain up to 256 values. Images use the same input
layouts as `log_image` and are resized to fit within 384 × 384 pixels.
Use `stream="validation"` and enter that name in the Live panel to view a
named stream. The default is `preview`.

An open Live panel in a visible tab renews a four-second lease. After it
expires, training does no preview extraction, GPU transfers, encoding, or
uploads. An enabled publisher still checks demand once per second in a
background thread, and the training hook checks the cached lease locally.
Only the latest frame is kept in memory and no frames are written to disk.
Distributed jobs using the `RANK` environment variable publish from rank zero
only. Set `enabled=False` to disable the publisher and its background thread.
