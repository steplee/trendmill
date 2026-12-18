"""Generate a repeatable 10,000-step Trendmill demo run."""

import argparse
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from trendmill import RunWriter
from trendmill.extra import log_image_attention_layers, log_self_attention


def search_grid(step: int) -> Image.Image:
    grid = Image.new("RGB", (512, 512))
    colors = ("#205853", "#344879", "#744436", "#624365")
    for index, color in enumerate(colors):
        tile = Image.new("RGB", (256, 256), color)
        draw = ImageDraw.Draw(tile)
        center = 80 + (step // 1000 * 13 + index * 17) % 96
        draw.ellipse((center - 36, 75, center + 36, 147), fill="#eac883")
        draw.polygon([(0, 206), (91, 117), (160, 188), (256, 132), (256, 256), (0, 256)],
                     fill="#183338")
        draw.text((12, 12), "Query" if index == 0 else f"Match {index}", fill="white")
        draw.text((12, 229), f"Step {step:,}", fill="white")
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
            center_y = (qy + head) % size
            row = []
            for key in range(size * size):
                ky, kx = divmod(key, size)
                distance = (center_x - kx) ** 2 + (center_y - ky) ** 2
                row.append(math.exp(-distance / (2 + head * 2)))
            total = sum(row)
            matrix.append([value / total for value in row])
        heads.append(matrix)
    return [heads]


def generate(project: Path) -> None:
    project.mkdir(parents=True, exist_ok=True)
    random_source = random.Random(42)
    histogram_source = random.Random(43)
    bins = [index / 4 for index in range(-16, 17)]

    def noise(scale: float) -> float:
        return random_source.uniform(-scale, scale)

    with TemporaryDirectory(prefix="trendmill-demo-", dir=project.parent) as staging:
        with RunWriter(staging, "synthetic/seed-42") as writer:
            for step in range(10_000):
                decay = math.exp(-step / 2_500)
                writer.log_scalars({
                    "loss/ge/ntxent": 0.22 + 2.8 * decay + noise(0.08),
                    "loss/ge/matchability": 0.08 + 0.9 * decay + noise(0.03),
                    "loss/terracell/ntxent": 0.31 + 3.7 * decay + noise(0.10),
                    "loss/terracell/align/pos": 0.13 + 1.4 * decay + noise(0.05),
                    "loss/terracell/align/score": 0.09 + 0.7 * decay + noise(0.025),
                }, step)
                if step % 1_000 == 0:
                    writer.log_scalars({
                        "eval/terracell/align/pos": 0.17 + 1.5 * decay + noise(0.055),
                        "eval/ge/recall@1": 0.86 - 0.61 * decay + noise(0.017),
                        "eval/ge/recall@8": 0.97 - 0.42 * decay + noise(0.009),
                    }, step)
                    searches = search_grid(step)
                    writer.log_image("eval/ge/someSearches", searches, step)
                    left = [searches.crop((0, y, 256, y + 256)).resize((128, 128))
                            for y in (0, 256)]
                    right = [searches.crop((256, y, 512, y + 256)).resize((128, 128))
                             for y in (0, 256)]
                    matrices = {shift: demo_attention(step, shift) + demo_attention(step, shift + 1)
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

        relative = Path("synthetic/seed-42/.trendmill")
        output = project / relative
        output.mkdir(parents=True, exist_ok=True)
        segment, = (Path(staging) / relative).glob("*.tml")
        segment.replace(output / "demo.tml")

    print(f"Generated 10,000 steps in {project / 'synthetic/seed-42'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, nargs="?", default=Path("demo-data"))
    generate(parser.parse_args().project.resolve())
