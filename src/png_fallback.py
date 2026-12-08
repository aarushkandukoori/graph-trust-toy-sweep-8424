"""Tiny standard-library PNG canvas (helper for a toy illustration).

Used only when matplotlib is not installed, so the toy demo on synthetic
data still writes results/figure.png. Grayscale, 8 bit, with a 5x7 bitmap
font for upper case letters, digits and a few symbols.
"""

import struct
import zlib

_GLYPHS = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 10001 11001 10101 10011 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 10101 01010",
    "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    ".": "00000 00000 00000 00000 00000 01100 01100",
    ",": "00000 00000 00000 00000 01100 00100 01000",
    "-": "00000 00000 00000 11111 00000 00000 00000",
    "(": "00010 00100 01000 01000 01000 00100 00010",
    ")": "01000 00100 00010 00010 00010 00100 01000",
    "=": "00000 00000 11111 00000 11111 00000 00000",
    ":": "00000 01100 01100 00000 01100 01100 00000",
    "/": "00001 00010 00010 00100 01000 01000 10000",
}
FONT = {ch: rows.split() for ch, rows in _GLYPHS.items()}


class Canvas:
    """A white grayscale image with simple drawing calls (0 is black)."""

    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.px = bytearray([255]) * (width * height)

    def set(self, x, y, color=0):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = color

    def dot(self, x, y, color=0, width=1):
        for ox in range(width):
            for oy in range(width):
                self.set(x + ox, y + oy, color)

    def line(self, x0, y0, x1, y1, color=0, width=1, dash=None, phase=0):
        """Bresenham line. dash is (on, off) in pixels. Returns the phase."""
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        while True:
            if dash is None or (phase % (dash[0] + dash[1])) < dash[0]:
                self.dot(x0, y0, color, width)
            phase += 1
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
        return phase

    def fill_rect(self, x0, y0, x1, y1, color=0):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                self.set(x, y, color)

    def rect(self, x0, y0, x1, y1, color=0):
        self.line(x0, y0, x1, y0, color)
        self.line(x1, y0, x1, y1, color)
        self.line(x1, y1, x0, y1, color)
        self.line(x0, y1, x0, y0, color)

    def marker(self, x, y, kind, color=0):
        """0 hollow square, 1 filled square, 2 triangle, other a star."""
        if kind == 0:
            self.fill_rect(x - 3, y - 3, x + 3, y + 3, 255)
            self.rect(x - 3, y - 3, x + 3, y + 3, color)
        elif kind == 1:
            self.fill_rect(x - 3, y - 3, x + 3, y + 3, color)
        elif kind == 2:
            for row in range(7):
                half = row // 2
                for xx in range(x - half, x + half + 1):
                    self.set(xx, y - 3 + row, color)
        else:
            for k in range(-5, 6):
                self.dot(x + k, y, color, 2)
                self.dot(x, y + k, color, 2)
                self.dot(x + k, y + k, color, 1)
                self.dot(x + k, y - k, color, 1)

    def text_width(self, s, scale=1):
        return max(0, 6 * scale * len(s) - scale)

    def text(self, x, y, s, color=0, scale=1):
        """Draw upper-cased text with the 5x7 font. Unknown chars are blank."""
        for n, ch in enumerate(s.upper()):
            rows = FONT.get(ch)
            if rows is None:
                continue
            cx = x + n * 6 * scale
            for r, row in enumerate(rows):
                for c, bit in enumerate(row):
                    if bit == "1":
                        self.fill_rect(cx + c * scale, y + r * scale,
                                       cx + c * scale + scale - 1,
                                       y + r * scale + scale - 1, color)

    def text_vertical(self, x, y, s, color=0):
        for n, ch in enumerate(s):
            self.text(x, y + 9 * n, ch, color)

    def save(self, path, dpi=120):
        """Write an 8-bit grayscale PNG using zlib and struct only."""
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)
            raw.extend(self.px[y * self.w:(y + 1) * self.w])

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        ppm = int(round(dpi / 0.0254))
        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                + chunk(b"pHYs", struct.pack(">IIB", ppm, ppm, 1))
                + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
                + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(data)
