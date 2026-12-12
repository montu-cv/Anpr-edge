"""Read image width and height from PNG and JPEG headers without decoding pixels.

EDA needs the size of every image to check that boxes lie inside it; reading
only the header keeps that fast on 300k images and needs no imaging library.
The format is detected from the file's first bytes, not its extension.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import BinaryIO

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# Start-of-frame markers carry the size; C4 (DHT), C8 (JPG) and CC (DAC) do not.
_SOF_MARKERS = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
# Markers that stand alone, without a length field.
_STANDALONE = frozenset({0x01, *range(0xD0, 0xDA)})


def image_size(path: str | Path) -> tuple[int, int]:
    """Return ``(width, height)`` of a PNG or JPEG file.

    Raises:
        ValueError: if the file is neither format or its header is truncated.
    """
    with open(path, "rb") as stream:
        head = stream.read(8)
        if head == PNG_SIGNATURE:
            return _png_size(stream, path)
        if head[:2] == b"\xff\xd8":
            stream.seek(2)
            return _jpeg_size(stream, path)
    raise ValueError(f"not a PNG or JPEG file: {path}")


def _png_size(stream: BinaryIO, path: str | Path) -> tuple[int, int]:
    chunk = stream.read(16)
    if len(chunk) < 16 or chunk[4:8] != b"IHDR":
        raise ValueError(f"PNG without IHDR header: {path}")
    width, height = struct.unpack(">II", chunk[8:16])
    return width, height


def _read_exact(stream: BinaryIO, count: int, path: str | Path) -> bytes:
    data = stream.read(count)
    if len(data) != count:
        raise ValueError(f"truncated JPEG header: {path}")
    return data


def _jpeg_size(stream: BinaryIO, path: str | Path) -> tuple[int, int]:
    while True:
        byte = _read_exact(stream, 1, path)
        if byte != b"\xff":
            raise ValueError(f"corrupt JPEG marker in {path}")
        marker = _read_exact(stream, 1, path)[0]
        while marker == 0xFF:  # fill bytes before a marker
            marker = _read_exact(stream, 1, path)[0]
        if marker in _STANDALONE:
            if marker == 0xD9:
                break
            continue
        (length,) = struct.unpack(">H", _read_exact(stream, 2, path))
        if length < 2:
            raise ValueError(f"corrupt JPEG segment length in {path}")
        if marker in _SOF_MARKERS:
            _precision, height, width = struct.unpack(">BHH", _read_exact(stream, 5, path))
            return width, height
        stream.seek(length - 2, 1)
    raise ValueError(f"JPEG without a frame header: {path}")
