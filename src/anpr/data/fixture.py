"""Synthetic CCPD-style fixture for tests and the Docker EDA smoke run.

The files are grayscale PNGs, blank but for a light box where the plate is,
whose names follow the CCPD file-name format, so the real parser, size reader,
statistics and report all run without downloading data. The fixture
deliberately contains one name that is not a CCPD name and one plate with a
corner outside the image, so both error paths show up in the report.
"""

from __future__ import annotations

import random
import struct
import zlib
from pathlib import Path

from anpr.data.ccpd import ADS, ALPHABETS, PROVINCES

CCPD_WIDTH, CCPD_HEIGHT = 720, 1160
SUBSETS = ("ccpd_base", "ccpd_blur")


def write_png(
    path: str | Path,
    width: int,
    height: int,
    value: int = 128,
    box: tuple[int, int, int, int] | None = None,
    box_value: int = 230,
) -> None:
    """Write an 8-bit grayscale PNG of ``value``, with ``box`` filled with ``box_value``."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    row = b"\x00" + bytes([value]) * width  # filter byte 0, then the pixels
    pixels = [row] * height
    if box is not None:
        x1, y1, x2, y2 = (max(0, v) for v in box)
        x2, y2 = min(x2, width), min(y2, height)
        boxed = b"\x00" + bytes([value]) * x1 + bytes([box_value]) * max(0, x2 - x1)
        boxed += bytes([value]) * (width - max(x1, x2))
        pixels[y1:y2] = [boxed] * max(0, y2 - y1)
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
    data += chunk(b"IDAT", zlib.compress(b"".join(pixels), 9)) + chunk(b"IEND", b"")
    Path(path).write_bytes(data)


def ccpd_name(
    box: tuple[int, int, int, int],
    indices: tuple[int, ...],
    tilt: tuple[int, int] = (90, 90),
    brightness: int = 50,
    blur: int = 10,
    skew: int = 0,
) -> str:
    """Build a CCPD file name for a plate in ``box`` with character ``indices``.

    Vertices are written in CCPD's order, starting from the bottom-right one;
    ``skew`` shifts the bottom edge right to make a parallelogram.
    """
    x1, y1, x2, y2 = box
    vertices = [(x2 + skew, y2), (x1 + skew, y2), (x1, y1), (x2, y1)]
    return (
        "-".join(
            [
                "025",
                f"{tilt[0]}_{tilt[1]}",
                f"{x1}&{y1}_{x2 + skew}&{y2}",
                "_".join(f"{x}&{y}" for x, y in vertices),
                "_".join(str(i) for i in indices),
                str(brightness),
                str(blur),
            ]
        )
        + ".png"
    )


def make_ccpd_fixture(root: str | Path, count: int = 20, seed: int = 0) -> list[Path]:
    """Write ``count`` CCPD-named images plus one badly named file under ``root``.

    The last plate is placed partly outside the image on purpose.
    """
    rng = random.Random(seed)
    root = Path(root)
    paths: list[Path] = []
    for index in range(count):
        width = rng.randrange(120, 300)
        height = round(width / rng.uniform(2.9, 3.4))
        x1 = rng.randrange(10, CCPD_WIDTH - width - 10)
        y1 = rng.randrange(300, CCPD_HEIGHT - height - 300)
        if index == count - 1:
            x1 = CCPD_WIDTH - width // 2  # corner outside the image
        indices = (
            rng.randrange(len(PROVINCES)),
            rng.randrange(len(ALPHABETS) - 1),
            *(rng.randrange(len(ADS) - 1) for _ in range(5)),
        )
        folder = root / SUBSETS[index % len(SUBSETS)]
        folder.mkdir(parents=True, exist_ok=True)
        skew = rng.randrange(0, 12)
        name = ccpd_name(
            (x1, y1, x1 + width, y1 + height),
            indices,
            brightness=rng.randrange(0, 255),
            blur=rng.randrange(0, 100),
            skew=skew,
        )
        path = folder / name
        write_png(path, CCPD_WIDTH, CCPD_HEIGHT, box=(x1, y1, x1 + width + skew, y1 + height))
        paths.append(path)
    bad = root / SUBSETS[0] / "not_a_ccpd_name.png"
    write_png(bad, CCPD_WIDTH, CCPD_HEIGHT)
    paths.append(bad)
    return paths
