"""Generate an 8-run demo with paired UMAP snapshots at steps 5,000 and 10,000.

Install ``trendmill[embedding]`` to generate the UMAP snapshots.
"""

import argparse
import logging
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from trendmill import RunWriter
from trendmill._embedding import log_snapshot
from trendmill.extra import log_image_attention_layers, log_self_attention


def search_grid(step: int, seed: int) -> Image.Image:
    grid = Image.new("RGB", (512, 512))
    colors = ("#205853", "#344879", "#744436", "#624365")
    for index, color in enumerate(colors):
        tile = Image.new("RGB", (256, 256), color)
        draw = ImageDraw.Draw(tile)
        center = 80 + (step // 1000 * 13 + index * 17 + seed * 7) % 96
        draw.ellipse((center - 36, 75, center + 36, 147), fill="#eac883")
        draw.polygon([(0, 206), (91, 117), (160, 188), (256, 132), (256, 256), (0, 256)],
                     fill="#183338")
        draw.text((12, 12), "Query" if index == 0 else f"Match {index}", fill="white")
        draw.text((12, 229), f"Step {step:,} · Run {seed + 1}", fill="white")
        grid.paste(tile, (index % 2 * 256, index // 2 * 256))
    return grid


def demo_attention(step: int, shift: int = 0):
    size = 8
    heads = []
    for head in range(3):
        matrix = []
        for query in range(size * size):
            qy, qx = divmod(query, size)
            center_x = (qx + head * 2 + step // 2000 + shift) % size
            center_y = (qy + head + shift // 2) % size
            row = []
            for key in range(size * size):
                ky, kx = divmod(key, size)
                distance = (center_x - kx) ** 2 + (center_y - ky) ** 2
                row.append(math.exp(-distance / (2 + head * 2)))
            total = sum(row)
            matrix.append([value / total for value in row])
        heads.append(matrix)
    return [heads]


def demo_embedding_snapshot(writer: RunWriter, step: int, seed: int) -> None:
    feature_rows = []
    point_ids = []
    pairs = []
    classes = []
    images = {}
    image_grid = search_grid(step, seed)
    pair_noise = math.exp(-step / 3_500)
    for class_id in range(4):
        tile = image_grid.crop((class_id % 2 * 256, class_id // 2 * 256,
                               (class_id % 2 + 1) * 256, (class_id // 2 + 1) * 256))
        center = [5.0 if index == class_id else 0.0 for index in range(8)]
        for pair_index in range(6):
            source = random.Random(80_000 + seed * 1_000 + class_id * 100 + pair_index)
            shared = [source.gauss(0, 0.35) for _ in center]
            left_id = f"class-{class_id}/pair-{pair_index}/left"
            right_id = f"class-{class_id}/pair-{pair_index}/right"
            for point_id in (left_id, right_id):
                feature_rows.append([
                    base + common + source.gauss(0, 0.25 + 0.9 * pair_noise)
                    for base, common in zip(center, shared)
                ])
                point_ids.append(point_id)
                classes.append(f"class-{class_id}")
            pairs.append((left_id, right_id))
            if pair_index == 0:
                images[left_id] = tile
                images[right_id] = tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    log_snapshot(
        writer,
        "eval/features/umap",
        feature_rows,
        point_ids,
        pairs,
        step=step,
        images_by_id=images,
        metadata={"class": classes},
        seed=10_000 + seed,
    )


def generate(project: Path) -> None:
    project.mkdir(parents=True, exist_ok=True)
    bins = [index / 4 for index in range(-16, 17)]

    with TemporaryDirectory(prefix="trendmill-demo2-", dir=project.parent) as staging:
        for seed in range(8):
            random_source = random.Random(42 + seed)
            histogram_source = random.Random(43 + seed)

            def noise(scale: float) -> float:
                return random_source.uniform(-scale, scale)

            with RunWriter(staging, f"synthetic/seed-{seed + 1}") as writer:
                writer.configure_logging()
                writer.add_progress(every=50, tags=[
                    "loss/ge/ntxent",
                    "loss/ge/matchability",
                    "loss/terracell/ntxent",
                    "loss/terracell/align/pos",
                    "loss/terracell/align/score",
                ])
                logging.getLogger(__name__).info("Generating synthetic/seed-%d", seed + 1)
                for step in range(10_000):
                    decay = math.exp(-step / (2_400 + seed * 35))
                    offset = (seed - 3.5) * 0.012
                    writer.log_scalars({
                        "loss/ge/ntxent": 0.22 + 2.8 * decay + offset + noise(0.08),
                        "loss/ge/matchability": 0.08 + 0.9 * decay + offset + noise(0.03),
                        "loss/terracell/ntxent": 0.31 + 3.7 * decay + offset + noise(0.10),
                        "loss/terracell/align/pos": 0.13 + 1.4 * decay + offset + noise(0.05),
                        "loss/terracell/align/score": 0.09 + 0.7 * decay + offset + noise(0.025),
                    }, step)
                    if step % 1_000 == 0:
                        writer.log_scalars({
                            "eval/terracell/align/pos": 0.17 + 1.5 * decay + offset + noise(0.055),
                            "eval/ge/recall@1": 0.86 - 0.61 * decay - offset + noise(0.017),
                            "eval/ge/recall@8": 0.97 - 0.42 * decay - offset + noise(0.009),
                        }, step)
                        searches = search_grid(step, seed)
                        writer.log_image("eval/ge/someSearches", searches, step)
                        left = [searches.crop((0, y, 256, y + 256)).resize((128, 128))
                                for y in (0, 256)]
                        right = [searches.crop((256, y, 512, y + 256)).resize((128, 128))
                                 for y in (0, 256)]
                        matrices = {shift: demo_attention(step, shift + seed)
                                    + demo_attention(step, shift + seed + 1)
                                    for shift in range(5)}
                        log_self_attention(writer, "eval/ge/selfAttention", left[:1],
                                           matrices[0][:1], step, cell_size=16)
                        layers = [
                            ("Layer 1", "self", (matrices[0], matrices[1])),
                            ("Layer 2", "cross", (matrices[2], matrices[3])),
                            ("Layer 3", "self", (matrices[1], matrices[4])),
                            ("Layer 4", "cross", (matrices[3], matrices[2])),
                        ]
                        log_image_attention_layers(
                            writer, "eval/ge/pairedAttention", left, layers, step,
                            cell_size=16, paired_images=right,
                        )
                        scores = [histogram_source.gauss(1 - decay, 0.3 + decay)
                                  for _ in range(512)]
                        writer.log_histogram("eval/ge/searchScores", scores, step, bins=bins)
                        if step == 5_000:
                            demo_embedding_snapshot(writer, step, seed)

                    writer.progress(step)
                    if step == 0:
                        # The initial eval is a baseline; report later evals individually.
                        writer.add_progress(every=1_000, tags=[
                            "eval/terracell/align/pos",
                            "eval/ge/recall@1",
                            "eval/ge/recall@8",
                        ])

                demo_embedding_snapshot(writer, 10_000, seed)

        logging.shutdown()
        for seed in range(8):
            relative = Path(f"synthetic/seed-{seed + 1}/.trendmill")
            output = project / relative
            output.mkdir(parents=True, exist_ok=True)
            segment, = (Path(staging) / relative).glob("*.tml")
            segment.replace(output / "demo.tml")
            log_file = Path(staging) / relative.parent / "training.log"
            log_file.replace(output.parent / "training.log")

    print(f"Generated 8 runs with 10,000 steps each in {project}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, nargs="?", default=Path("demo-data-2"))
    generate(parser.parse_args().project.resolve())
