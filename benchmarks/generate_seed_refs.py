"""Generate deterministic seed benchmark cases, PNG reference sheets, and sample multi-part 3D assets.

Uses only the Python standard library (struct + zlib) so zero extra dependencies are required.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

CASES_DIR = Path(__file__).resolve().parent / "cases"


def _encode_png_rgba(width: int, height: int, pixels: bytearray) -> bytes:
    """Encode an uncompressed RGBA bytearray (height * width * 4) as a valid PNG."""
    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)
        start = y * stride
        raw.extend(pixels[start : start + stride])

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _new_canvas(width: int, height: int, bg: tuple[int, int, int, int]) -> bytearray:
    buf = bytearray(width * height * 4)
    r, g, b, a = bg
    row = bytes((r, g, b, a)) * width
    for y in range(height):
        buf[y * width * 4 : (y + 1) * width * 4] = row
    return buf


def _fill_rect(
    buf: bytearray,
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int, int],
) -> None:
    r, g, b, a = color
    for y in range(max(0, y0), min(height, y1)):
        for x in range(max(0, x0), min(width, x1)):
            idx = (y * width + x) * 4
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b
            buf[idx + 3] = a


def _fill_circle(
    buf: bytearray,
    width: int,
    height: int,
    cx: int,
    cy: int,
    radius: int,
    color: tuple[int, int, int, int],
) -> None:
    r, g, b, a = color
    r2 = radius * radius
    for y in range(max(0, cy - radius), min(height, cy + radius + 1)):
        for x in range(max(0, cx - radius), min(width, cx + radius + 1)):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r2:
                idx = (y * width + x) * 4
                buf[idx] = r
                buf[idx + 1] = g
                buf[idx + 2] = b
                buf[idx + 3] = a


def _generate_perfume_ref(path: Path) -> None:
    w, h = 640, 480
    buf = _new_canvas(w, h, (20, 22, 28, 255))
    # Studio floor band
    _fill_rect(buf, w, h, 0, 355, w, h, (34, 36, 44, 255))
    # Bottle pedestal shadow
    _fill_rect(buf, w, h, 190, 358, 450, 372, (12, 13, 17, 255))
    # Outer thick glass silhouette (amber-tinted luxury flacon)
    _fill_rect(buf, w, h, 210, 165, 430, 355, (198, 128, 48, 255))
    # Inner amber liquid core
    _fill_rect(buf, w, h, 226, 185, 414, 338, (226, 145, 36, 255))
    # Specular vertical glass rim highlight
    _fill_rect(buf, w, h, 232, 175, 246, 345, (252, 224, 170, 255))
    # Brushed gold collar / atomizer neck
    _fill_rect(buf, w, h, 282, 135, 358, 165, (218, 182, 92, 255))
    # Cylindrical brushed gold magnetic cap
    _fill_rect(buf, w, h, 268, 70, 372, 132, (230, 194, 102, 255))
    _fill_rect(buf, w, h, 280, 74, 294, 128, (252, 232, 168, 255))
    # Front minimalist dark-gold plaque
    _fill_rect(buf, w, h, 265, 225, 375, 295, (24, 22, 20, 255))
    _fill_rect(buf, w, h, 269, 229, 371, 291, (215, 178, 86, 255))
    _fill_rect(buf, w, h, 273, 233, 367, 287, (24, 22, 20, 255))
    # Color palette swatches on right side
    _fill_rect(buf, w, h, 520, 90, 580, 140, (226, 145, 36, 255))
    _fill_rect(buf, w, h, 520, 160, 580, 210, (230, 194, 102, 255))
    _fill_rect(buf, w, h, 520, 230, 580, 280, (24, 22, 20, 255))
    path.write_bytes(_encode_png_rgba(w, h, buf))


def _generate_earbuds_ref(path: Path) -> None:
    w, h = 640, 480
    buf = _new_canvas(w, h, (26, 30, 38, 255))
    _fill_rect(buf, w, h, 0, 350, w, h, (40, 46, 56, 255))
    # Matte slate charging case base
    _fill_rect(buf, w, h, 180, 235, 460, 350, (54, 60, 72, 255))
    # Hinged open upper lid tilted upward
    _fill_rect(buf, w, h, 180, 170, 460, 228, (72, 80, 96, 255))
    # Subtle anodized silver rim strip
    _fill_rect(buf, w, h, 180, 228, 460, 235, (195, 204, 216, 255))
    # Left and right earbuds rising above case with copper accent rings
    _fill_circle(buf, w, h, 260, 145, 34, (232, 236, 242, 255))
    _fill_circle(buf, w, h, 260, 145, 22, (206, 148, 92, 255))
    _fill_rect(buf, w, h, 250, 165, 270, 215, (232, 236, 242, 255))
    _fill_circle(buf, w, h, 380, 145, 34, (232, 236, 242, 255))
    _fill_circle(buf, w, h, 380, 145, 22, (206, 148, 92, 255))
    _fill_rect(buf, w, h, 370, 165, 390, 215, (232, 236, 242, 255))
    # Palette swatches
    _fill_rect(buf, w, h, 520, 90, 580, 140, (54, 60, 72, 255))
    _fill_rect(buf, w, h, 520, 160, 580, 210, (232, 236, 242, 255))
    _fill_rect(buf, w, h, 520, 230, 580, 280, (206, 148, 92, 255))
    path.write_bytes(_encode_png_rgba(w, h, buf))


def _generate_studio_mood_ref(path: Path) -> None:
    w, h = 640, 480
    buf = _new_canvas(w, h, (18, 22, 30, 255))
    # Soft gradient stage backdrop
    for y in range(280, h):
        shade = 24 + int((y - 280) * 28 / (h - 280))
        _fill_rect(buf, w, h, 0, y, w, y + 1, (shade, shade + 4, shade + 10, 255))
    # Dramatic cyan/teal studio rim glow & smart speaker silhouette
    _fill_circle(buf, w, h, 320, 230, 130, (28, 68, 92, 255))
    _fill_rect(buf, w, h, 240, 130, 400, 340, (44, 48, 56, 255))
    # Acoustic fabric grille midsection
    _fill_rect(buf, w, h, 242, 165, 398, 305, (64, 70, 82, 255))
    # Glowing cyan top halo ring
    _fill_rect(buf, w, h, 240, 130, 400, 144, (64, 212, 248, 255))
    path.write_bytes(_encode_png_rgba(w, h, buf))


def _fill_gradient_v(
    buf: bytearray,
    width: int,
    height: int,
    y0: int,
    y1: int,
    c_top: tuple[int, int, int, int],
    c_bot: tuple[int, int, int, int],
) -> None:
    span = max(1, y1 - y0 - 1)
    for y in range(max(0, y0), min(height, y1)):
        t = (y - y0) / span
        r = int(c_top[0] + (c_bot[0] - c_top[0]) * t)
        g = int(c_top[1] + (c_bot[1] - c_top[1]) * t)
        b = int(c_top[2] + (c_bot[2] - c_top[2]) * t)
        a = int(c_top[3] + (c_bot[3] - c_top[3]) * t)
        _fill_rect(buf, width, height, 0, y, width, y + 1, (r, g, b, a))


def _fill_ring(
    buf: bytearray,
    width: int,
    height: int,
    cx: int,
    cy: int,
    r_outer: int,
    r_inner: int,
    color: tuple[int, int, int, int],
) -> None:
    r, g, b, a = color
    ro2 = r_outer * r_outer
    ri2 = r_inner * r_inner
    for y in range(max(0, cy - r_outer), min(height, cy + r_outer + 1)):
        for x in range(max(0, cx - r_outer), min(width, cx + r_outer + 1)):
            d2 = (x - cx) ** 2 + (y - cy) ** 2
            if ri2 <= d2 <= ro2:
                idx = (y * width + x) * 4
                buf[idx] = r
                buf[idx + 1] = g
                buf[idx + 2] = b
                buf[idx + 3] = a


def _generate_watch_hero_ref(path: Path) -> None:
    w, h = 640, 480
    buf = _new_canvas(w, h, (14, 16, 22, 255))
    _fill_gradient_v(buf, w, h, 340, h, (24, 28, 36, 255), (14, 16, 22, 255))
    # Obsidian watch stand
    _fill_rect(buf, w, h, 240, 345, 400, 380, (22, 24, 30, 255))
    _fill_rect(buf, w, h, 295, 290, 345, 345, (32, 35, 42, 255))
    # Matte dark leather strap bands
    _fill_rect(buf, w, h, 278, 70, 362, 160, (36, 30, 28, 255))
    _fill_rect(buf, w, h, 278, 300, 362, 360, (36, 30, 28, 255))
    # Brushed titanium case + rose-gold bezel
    _fill_circle(buf, w, h, 320, 228, 86, (164, 172, 184, 255))
    _fill_ring(buf, w, h, 320, 228, 82, 71, (214, 158, 124, 255))
    # Midnight blue sunburst dial
    _fill_circle(buf, w, h, 320, 228, 70, (20, 38, 78, 255))
    # Chronograph subdials
    _fill_circle(buf, w, h, 290, 228, 16, (14, 28, 58, 255))
    _fill_circle(buf, w, h, 350, 228, 16, (14, 28, 58, 255))
    _fill_circle(buf, w, h, 320, 258, 15, (14, 28, 58, 255))
    # Rose-gold hands & crown
    _fill_rect(buf, w, h, 318, 176, 323, 230, (230, 178, 140, 255))
    _fill_rect(buf, w, h, 320, 225, 362, 230, (230, 178, 140, 255))
    _fill_rect(buf, w, h, 405, 216, 420, 240, (214, 158, 124, 255))
    # Swatches
    _fill_rect(buf, w, h, 520, 90, 580, 140, (164, 172, 184, 255))
    _fill_rect(buf, w, h, 520, 160, 580, 210, (214, 158, 124, 255))
    _fill_rect(buf, w, h, 520, 230, 580, 280, (20, 38, 78, 255))
    path.write_bytes(_encode_png_rgba(w, h, buf))


def _generate_watch_material_ref(path: Path) -> None:
    w, h = 640, 480
    buf = _new_canvas(w, h, (18, 20, 26, 255))
    # Brushed titanium band
    for y in range(60, 175):
        v = 148 + ((y * 7) % 24)
        _fill_rect(buf, w, h, 60, y, 580, y + 1, (v, v + 4, v + 10, 255))
    # Rose-gold brushed finish band
    for y in range(200, 305):
        v = 198 + ((y * 5) % 22)
        _fill_rect(buf, w, h, 60, y, 580, y + 1, (v, int(v * 0.74), int(v * 0.58), 255))
    # Midnight blue dial swatch
    _fill_gradient_v(buf, w, h, 330, 430, (32, 58, 114, 255), (14, 26, 54, 255))
    _fill_rect(buf, w, h, 0, 330, 60, 430, (18, 20, 26, 255))
    _fill_rect(buf, w, h, 580, 330, w, 430, (18, 20, 26, 255))
    path.write_bytes(_encode_png_rgba(w, h, buf))


def _generate_serum_ref(path: Path) -> None:
    w, h = 640, 480
    buf = _new_canvas(w, h, (16, 22, 22, 255))
    _fill_gradient_v(buf, w, h, 345, h, (30, 38, 38, 255), (16, 22, 22, 255))
    # Architectural stone plinth
    _fill_rect(buf, w, h, 185, 345, 455, 376, (44, 48, 50, 255))
    # Emerald glass bottle body + golden serum interior
    _fill_rect(buf, w, h, 245, 195, 395, 345, (34, 112, 86, 255))
    _fill_rect(buf, w, h, 258, 214, 382, 332, (214, 168, 56, 255))
    _fill_rect(buf, w, h, 264, 204, 276, 336, (238, 250, 242, 255))
    # Brushed silver ribbed collar + white dropper bulb + glass pipette
    _fill_rect(buf, w, h, 286, 158, 354, 195, (206, 212, 218, 255))
    _fill_rect(buf, w, h, 298, 96, 342, 158, (236, 238, 240, 255))
    _fill_circle(buf, w, h, 320, 96, 22, (236, 238, 240, 255))
    # Minimalist white front label
    _fill_rect(buf, w, h, 272, 240, 368, 305, (240, 242, 238, 255))
    _fill_rect(buf, w, h, 284, 260, 356, 266, (34, 112, 86, 255))
    _fill_rect(buf, w, h, 294, 276, 346, 280, (92, 98, 96, 255))
    # Swatches
    _fill_rect(buf, w, h, 520, 90, 580, 140, (34, 112, 86, 255))
    _fill_rect(buf, w, h, 520, 160, 580, 210, (214, 168, 56, 255))
    _fill_rect(buf, w, h, 520, 230, 580, 280, (236, 238, 240, 255))
    path.write_bytes(_encode_png_rgba(w, h, buf))


def _generate_lens_mood_ref(path: Path) -> None:
    w, h = 640, 480
    buf = _new_canvas(w, h, (12, 14, 18, 255))
    _fill_gradient_v(buf, w, h, 310, h, (24, 26, 34, 255), (10, 12, 16, 255))
    # Subtle warm amber optical flare halo
    _fill_circle(buf, w, h, 320, 220, 140, (48, 32, 18, 255))
    _fill_circle(buf, w, h, 320, 220, 95, (28, 34, 48, 255))
    # Cinema lens barrel silhouette
    _fill_rect(buf, w, h, 235, 140, 405, 325, (32, 34, 40, 255))
    _fill_rect(buf, w, h, 232, 180, 408, 225, (48, 52, 60, 255))
    _fill_rect(buf, w, h, 236, 245, 404, 278, (220, 134, 38, 255))
    _fill_circle(buf, w, h, 320, 155, 62, (46, 86, 132, 255))
    _fill_circle(buf, w, h, 320, 155, 38, (214, 142, 64, 255))
    path.write_bytes(_encode_png_rgba(w, h, buf))


def _generate_espresso_mood_ref(path: Path) -> None:
    w, h = 640, 480
    buf = _new_canvas(w, h, (20, 17, 15, 255))
    _fill_gradient_v(buf, w, h, 330, h, (44, 34, 28, 255), (18, 14, 12, 255))
    # Warm tungsten studio backlight halo
    _fill_circle(buf, w, h, 320, 225, 145, (72, 46, 24, 255))
    # Brushed steel espresso body + drip tray + walnut portafilter
    _fill_rect(buf, w, h, 220, 110, 420, 340, (176, 180, 186, 255))
    _fill_rect(buf, w, h, 232, 122, 250, 328, (228, 232, 236, 255))
    _fill_rect(buf, w, h, 265, 195, 375, 240, (66, 70, 76, 255))
    _fill_rect(buf, w, h, 305, 240, 445, 260, (112, 66, 36, 255))
    _fill_rect(buf, w, h, 220, 315, 420, 345, (42, 44, 48, 255))
    path.write_bytes(_encode_png_rgba(w, h, buf))


def _generate_keyboard_ref(path: Path) -> None:
    w, h = 640, 480
    buf = _new_canvas(w, h, (16, 18, 24, 255))
    _fill_gradient_v(buf, w, h, 330, h, (28, 32, 42, 255), (14, 16, 22, 255))
    # CNC dark-graphite aluminum chassis
    _fill_rect(buf, w, h, 100, 170, 500, 325, (44, 48, 56, 255))
    _fill_rect(buf, w, h, 108, 178, 492, 317, (28, 30, 36, 255))
    # Keycap grid with amber ESC & Enter accents
    for row in range(5):
        for col in range(13):
            kx = 118 + col * 28
            ky = 188 + row * 24
            color = (72, 76, 86, 255)
            if (row == 0 and col == 0) or (row == 2 and col == 12):
                color = (224, 140, 36, 255)
            _fill_rect(buf, w, h, kx, ky, kx + 23, ky + 19, color)
    # Brass weight bar accent below chassis
    _fill_rect(buf, w, h, 150, 325, 450, 336, (212, 174, 84, 255))
    # Swatches
    _fill_rect(buf, w, h, 535, 110, 595, 160, (44, 48, 56, 255))
    _fill_rect(buf, w, h, 535, 180, 595, 230, (224, 140, 36, 255))
    _fill_rect(buf, w, h, 535, 250, 595, 300, (212, 174, 84, 255))
    path.write_bytes(_encode_png_rgba(w, h, buf))


def _generate_lamp_ref(path: Path) -> None:
    w, h = 640, 480
    buf = _new_canvas(w, h, (16, 18, 22, 255))
    _fill_gradient_v(buf, w, h, 355, h, (34, 36, 42, 255), (16, 18, 22, 255))
    # Warm pool of light on desk
    _fill_circle(buf, w, h, 360, 370, 95, (84, 68, 42, 255))
    # Weighted matte-black circular base
    _fill_rect(buf, w, h, 185, 345, 305, 368, (28, 30, 34, 255))
    # Lower stem & brushed brass hinge joint
    _fill_rect(buf, w, h, 238, 175, 252, 345, (34, 36, 42, 255))
    _fill_circle(buf, w, h, 245, 175, 14, (214, 176, 86, 255))
    # Cantilever upper arm & cylindrical shade
    _fill_rect(buf, w, h, 245, 168, 375, 182, (34, 36, 42, 255))
    _fill_circle(buf, w, h, 375, 175, 12, (214, 176, 86, 255))
    _fill_rect(buf, w, h, 345, 185, 405, 238, (30, 32, 38, 255))
    _fill_rect(buf, w, h, 350, 234, 400, 244, (248, 212, 142, 255))
    # Swatches
    _fill_rect(buf, w, h, 520, 90, 580, 140, (30, 32, 38, 255))
    _fill_rect(buf, w, h, 520, 160, 580, 210, (214, 176, 86, 255))
    _fill_rect(buf, w, h, 520, 230, 580, 280, (248, 212, 142, 255))
    path.write_bytes(_encode_png_rgba(w, h, buf))


def _append_box_obj(
    lines: list[str],
    name: str,
    mtl: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    vert_offset: int,
) -> int:
    """Append an axis-aligned box sub-object to an OBJ file and return new vertex offset."""
    lines.append(f"o {name}")
    lines.append(f"usemtl {mtl}")
    verts = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    ]
    for vx, vy, vz in verts:
        lines.append(f"v {round(vx, 5)} {round(vy, 5)} {round(vz, 5)}")
    b = vert_offset + 1
    faces = [
        (b + 0, b + 3, b + 2, b + 1),
        (b + 4, b + 5, b + 6, b + 7),
        (b + 0, b + 1, b + 5, b + 4),
        (b + 1, b + 2, b + 6, b + 5),
        (b + 2, b + 3, b + 7, b + 6),
        (b + 3, b + 0, b + 4, b + 7),
    ]
    for f0, f1, f2, f3 in faces:
        lines.append(f"f {f0} {f1} {f2} {f3}")
    return vert_offset + 8


def _generate_cinema_lens_obj(asset_dir: Path) -> None:
    asset_dir.mkdir(parents=True, exist_ok=True)
    (asset_dir / "cinema_lens.mtl").write_text(
        "\n".join(
            [
                "newmtl Anodized_Barrel",
                "Kd 0.08 0.09 0.11",
                "Ks 0.55 0.55 0.58",
                "Ns 180.0",
                "",
                "newmtl Knurled_Focus_Grip",
                "Kd 0.14 0.15 0.18",
                "Ks 0.30 0.30 0.32",
                "Ns 90.0",
                "",
                "newmtl Amber_Aperture_Ring",
                "Kd 0.78 0.44 0.12",
                "Ks 0.70 0.55 0.30",
                "Ns 220.0",
                "",
                "newmtl Coated_Optical_Hood",
                "Kd 0.12 0.24 0.42",
                "Ks 0.85 0.85 0.90",
                "Ns 300.0",
                "",
            ]
        ),
        encoding="utf-8",
    )
    obj_lines = ["mtllib cinema_lens.mtl"]
    v_off = 0
    v_off = _append_cylinder_obj(
        obj_lines, "Lens_Mount_Barrel", "Anodized_Barrel", 0.038, 0.0, 0.036, 32, v_off
    )
    v_off = _append_cylinder_obj(
        obj_lines, "Lens_Focus_Ring", "Knurled_Focus_Grip", 0.043, 0.038, 0.082, 32, v_off
    )
    v_off = _append_cylinder_obj(
        obj_lines, "Lens_Aperture_Ring", "Amber_Aperture_Ring", 0.042, 0.084, 0.106, 32, v_off
    )
    _append_cylinder_obj(
        obj_lines, "Lens_Front_Element_Hood", "Coated_Optical_Hood", 0.046, 0.108, 0.142, 32, v_off
    )
    (asset_dir / "cinema_lens.obj").write_text("\n".join(obj_lines) + "\n", encoding="utf-8")


def _generate_espresso_machine_obj(asset_dir: Path) -> None:
    asset_dir.mkdir(parents=True, exist_ok=True)
    (asset_dir / "espresso_machine.mtl").write_text(
        "\n".join(
            [
                "newmtl Brushed_Steel_Body",
                "Kd 0.68 0.70 0.73",
                "Ks 0.85 0.85 0.88",
                "Ns 240.0",
                "",
                "newmtl Chrome_Group_Head",
                "Kd 0.78 0.80 0.82",
                "Ks 0.95 0.95 0.95",
                "Ns 320.0",
                "",
                "newmtl Walnut_Portafilter",
                "Kd 0.36 0.20 0.10",
                "Ks 0.35 0.25 0.18",
                "Ns 90.0",
                "",
                "newmtl Matte_Drip_Tray",
                "Kd 0.12 0.13 0.15",
                "Ks 0.30 0.30 0.30",
                "Ns 80.0",
                "",
            ]
        ),
        encoding="utf-8",
    )
    obj_lines = ["mtllib espresso_machine.mtl"]
    v_off = 0
    v_off = _append_box_obj(
        obj_lines, "Espresso_Main_Body", "Brushed_Steel_Body", -0.11, 0.11, -0.02, 0.14, 0.04, 0.34, v_off
    )
    v_off = _append_box_obj(
        obj_lines, "Espresso_Drip_Tray", "Matte_Drip_Tray", -0.115, 0.115, -0.13, 0.14, 0.0, 0.04, v_off
    )
    v_off = _append_box_obj(
        obj_lines, "Espresso_Group_Head", "Chrome_Group_Head", -0.045, 0.045, -0.095, -0.02, 0.20, 0.27, v_off
    )
    _append_box_obj(
        obj_lines, "Espresso_Portafilter", "Walnut_Portafilter", -0.032, 0.032, -0.17, -0.035, 0.155, 0.195, v_off
    )
    (asset_dir / "espresso_machine.obj").write_text("\n".join(obj_lines) + "\n", encoding="utf-8")


def _append_cylinder_obj(
    lines: list[str],
    name: str,
    mtl: str,
    radius: float,
    z0: float,
    z1: float,
    segments: int,
    vert_offset: int,
) -> int:
    """Append a closed cylinder sub-object to an OBJ file and return new vertex offset."""
    lines.append(f"o {name}")
    lines.append(f"usemtl {mtl}")
    for z in (z0, z1):
        for i in range(segments):
            theta = 2.0 * math.pi * i / segments
            x = round(radius * math.cos(theta), 5)
            y = round(radius * math.sin(theta), 5)
            lines.append(f"v {x} {y} {round(z, 5)}")
    bottom_center = vert_offset + 2 * segments + 1
    top_center = bottom_center + 1
    lines.append(f"v 0.0 0.0 {round(z0, 5)}")
    lines.append(f"v 0.0 0.0 {round(z1, 5)}")

    for i in range(segments):
        nxt = (i + 1) % segments
        b0 = vert_offset + 1 + i
        b1 = vert_offset + 1 + nxt
        t0 = vert_offset + 1 + segments + i
        t1 = vert_offset + 1 + segments + nxt
        lines.append(f"f {b0} {b1} {t1} {t0}")
        lines.append(f"f {bottom_center} {b1} {b0}")
        lines.append(f"f {top_center} {t0} {t1}")

    return vert_offset + 2 * segments + 2


def _generate_smart_speaker_obj(asset_dir: Path) -> None:
    asset_dir.mkdir(parents=True, exist_ok=True)
    mtl_path = asset_dir / "smart_speaker.mtl"
    mtl_path.write_text(
        "\n".join(
            [
                "newmtl Matte_Chassis",
                "Kd 0.14 0.15 0.18",
                "Ks 0.35 0.35 0.35",
                "Ns 120.0",
                "",
                "newmtl Acoustic_Grille",
                "Kd 0.24 0.27 0.32",
                "Ks 0.12 0.12 0.12",
                "Ns 40.0",
                "",
                "newmtl Cyan_LED_Ring",
                "Kd 0.18 0.78 0.96",
                "Ke 0.25 0.85 1.00",
                "Ks 0.60 0.60 0.60",
                "Ns 200.0",
                "",
            ]
        ),
        encoding="utf-8",
    )

    obj_lines = ["mtllib smart_speaker.mtl"]
    v_off = 0
    v_off = _append_cylinder_obj(
        obj_lines, "Speaker_Base_Chassis", "Matte_Chassis", 0.08, 0.0, 0.05, 24, v_off
    )
    v_off = _append_cylinder_obj(
        obj_lines, "Speaker_Acoustic_Grille", "Acoustic_Grille", 0.078, 0.052, 0.20, 24, v_off
    )
    _append_cylinder_obj(
        obj_lines, "Speaker_Glow_Ring", "Cyan_LED_Ring", 0.079, 0.202, 0.225, 24, v_off
    )
    (asset_dir / "smart_speaker.obj").write_text("\n".join(obj_lines) + "\n", encoding="utf-8")


def generate_all_seed_cases(cases_dir: Path | None = None) -> list[Path]:
    """Create the 3 starter commercial benchmark cases with real references and OBJ assets."""
    root = (cases_dir or CASES_DIR).resolve()
    root.mkdir(parents=True, exist_ok=True)

    # Track A: Procedural from Reference Image
    c1 = root / "case_01_perfume_bottle_procedural"
    c1.mkdir(parents=True, exist_ok=True)
    _generate_perfume_ref(c1 / "ref_perfume_sheet.png")
    (c1 / "case.json").write_text(
        json.dumps(
            {
                "case_id": "case_01_perfume_bottle_procedural",
                "title": "Luxury Amber Perfume Bottle Commercial Pre-vis",
                "track": "procedural_from_ref",
                "product_name": "amber_atelier_flacon",
                "product_category": "fragrance_bottle",
                "prompt": (
                    "Create a 10-second (240 frames @ 24fps, 1280x720) luxury commercial 3D pre-vis "
                    "for an amber glass perfume bottle matching the attached reference sheet: dark studio "
                    "cyclorama, beveled glass bottle body with amber core and front dark-gold label plaque, "
                    "brushed gold atomizer neck, and magnetic brushed gold cap. Frames 1-100: low hero "
                    "3/4 studio orbit. Frames 101-240: smooth camera push-in while the brushed gold cap "
                    "lifts straight upward smoothly above the atomizer neck. Ensure real-world meter scale "
                    "(~0.16m tall), Principled BSDF materials, and clean Cycles + I2V readiness."
                ),
                "reference_images": [
                    {
                        "path": "ref_perfume_sheet.png",
                        "role": "product_hero",
                        "notes": "Match amber glass silhouette, black/gold front plaque, brushed gold cap, and color swatches.",
                    }
                ],
                "expected_checks": {
                    "min_readiness_score": 0.8,
                    "require_cycles_ready": True,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Track C: Incremental Edit Locality
    c2 = root / "case_02_earbuds_case_edit"
    c2.mkdir(parents=True, exist_ok=True)
    _generate_earbuds_ref(c2 / "ref_earbuds_sheet.png")
    (c2 / "case.json").write_text(
        json.dumps(
            {
                "case_id": "case_02_earbuds_case_edit",
                "title": "Wireless Earbuds Charging Case Commercial + Targeted Edit",
                "track": "incremental_edit",
                "product_name": "studio_earbuds_pro",
                "product_category": "audio_wearable",
                "prompt": (
                    "Create an 8-second (192 frames @ 24fps, 1280x720) commercial 3D pre-vis "
                    "for matte slate wireless earbuds and charging case matching the attached reference: "
                    "hinged charging case (~0.07m wide), silver rim trim, and two white earbuds with "
                    "warm copper accent rings. Frames 1-80: smooth 3/4 orbit around closed case; frames "
                    "81-192: upper lid rotates open smoothly and both earbuds rise upward cleanly. "
                    "Ensure Cycles + I2V readiness."
                ),
                "edit_prompt": (
                    "Keep the charging case geometry and animation intact, use patch_job_script to "
                    "(1) add a warm gold rim light accent in setup_stage_and_lighting and "
                    "(2) increase the earbuds' final vertical lift height by 40% in animate_scene. "
                    "Re-verify with Critic and render final MP4."
                ),
                "reference_images": [
                    {
                        "path": "ref_earbuds_sheet.png",
                        "role": "product_hero",
                        "notes": "Match matte slate case proportions, white buds, and copper ring accents.",
                    }
                ],
                "expected_checks": {
                    "require_cycles_ready": True,
                    "max_diff_ratio": 0.45,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Track B: Asset-Conditioned Commercial
    c3 = root / "case_03_speaker_asset_commercial"
    c3.mkdir(parents=True, exist_ok=True)
    _generate_studio_mood_ref(c3 / "ref_studio_mood.png")
    _generate_smart_speaker_obj(c3 / "assets")
    (c3 / "case.json").write_text(
        json.dumps(
            {
                "case_id": "case_03_speaker_asset_commercial",
                "title": "Smart Speaker Imported Multi-Part Asset Commercial",
                "track": "asset_conditioned",
                "product_name": "cylinder_smart_speaker",
                "product_category": "smart_home_audio",
                "asset_source": "assets/smart_speaker.obj",
                "prompt": (
                    "Inspect and import the multi-part smart speaker OBJ asset and produce an 8-second "
                    "(192 frames @ 24fps, 1280x720) commercial product reveal matching the attached studio "
                    "lighting mood reference: deep slate studio backdrop, subtle cyan rim light glow, "
                    "smooth camera hero orbit (frames 1-96), followed by an exploded assembly separation "
                    "(frames 97-192) lifting Speaker_Acoustic_Grille and Speaker_Glow_Ring cleanly above "
                    "Speaker_Base_Chassis."
                ),
                "reference_images": [
                    {
                        "path": "ref_studio_mood.png",
                        "role": "lighting_mood",
                        "notes": "Match dark moody studio backdrop and cool cyan top halo rim light accent.",
                    }
                ],
                "expected_checks": {
                    "require_cycles_ready": True,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Track A (Case 4): Luxury Mechanical Chronograph Watch (multi-reference conditioning)
    c4 = root / "case_04_chronograph_watch_procedural"
    c4.mkdir(parents=True, exist_ok=True)
    _generate_watch_hero_ref(c4 / "ref_watch_hero.png")
    _generate_watch_material_ref(c4 / "ref_watch_material.png")
    (c4 / "case.json").write_text(
        json.dumps(
            {
                "case_id": "case_04_chronograph_watch_procedural",
                "title": "Luxury Titanium Chronograph Watch Multi-Ref Commercial",
                "track": "procedural_from_ref",
                "product_name": "atelier_chrono_titanium",
                "product_category": "luxury_watch",
                "prompt": (
                    "Create a 10-second (240 frames @ 24fps, 1280x720) luxury commercial 3D pre-vis "
                    "for a mechanical titanium chronograph watch mounted on a sleek obsidian stand "
                    "(~0.10m total height, ~0.045m case diameter) matching the attached hero and "
                    "material finish references: brushed titanium case, rose-gold beveled bezel and "
                    "crown, deep midnight-blue sunburst dial with three recessed subdials, sapphire "
                    "crystal cover, and dark matte leather strap. Frames 1-100: macro low-angle sweep "
                    "across the rose-gold bezel and dial. Frames 101-240: smooth hero turntable orbit "
                    "while the chronograph hands sweep continuously. Ensure Cycles + I2V readiness."
                ),
                "reference_images": [
                    {
                        "path": "ref_watch_hero.png",
                        "role": "product_hero",
                        "notes": "Match circular titanium case, rose-gold bezel, midnight-blue dial, subdials, and obsidian display stand.",
                    },
                    {
                        "path": "ref_watch_material.png",
                        "role": "material_finish",
                        "notes": "Match fine brushed titanium grain, warm rose-gold satin finish, and deep midnight-blue metallic dial tone.",
                    },
                ],
                "expected_checks": {
                    "min_readiness_score": 0.8,
                    "require_cycles_ready": True,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Track A (Case 5): Glass Skincare Serum Dropper Bottle
    c5 = root / "case_05_skincare_serum_dropper"
    c5.mkdir(parents=True, exist_ok=True)
    _generate_serum_ref(c5 / "ref_serum_sheet.png")
    (c5 / "case.json").write_text(
        json.dumps(
            {
                "case_id": "case_05_skincare_serum_dropper",
                "title": "Emerald Glass Skincare Serum Dropper Reveal",
                "track": "procedural_from_ref",
                "product_name": "botanical_emerald_serum",
                "product_category": "cosmetics_skincare",
                "prompt": (
                    "Create a 9-second (216 frames @ 24fps, 1280x720) clean commercial 3D pre-vis "
                    "for an emerald glass skincare serum dropper bottle (~0.13m tall) resting on an "
                    "architectural dark-stone plinth matching the attached reference: emerald-tinted "
                    "cylindrical glass bottle with luminous golden serum core, minimalist white front "
                    "label, brushed silver ribbed collar, satin white dropper bulb, and clear glass "
                    "pipette. Frames 1-90: smooth 3/4 studio orbit. Frames 91-216: dropper cap "
                    "rotates and lifts vertically (+Z) to reveal the suspended glass pipette cleanly. "
                    "Ensure Cycles + I2V readiness."
                ),
                "reference_images": [
                    {
                        "path": "ref_serum_sheet.png",
                        "role": "product_hero",
                        "notes": "Match emerald glass bottle, golden serum interior, white label, silver collar, and white rubber bulb.",
                    }
                ],
                "expected_checks": {
                    "min_readiness_score": 0.8,
                    "require_cycles_ready": True,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Track B (Case 6): Cinema Prime Camera Lens Multi-Part OBJ Exploded View
    c6 = root / "case_06_camera_lens_asset_exploded"
    c6.mkdir(parents=True, exist_ok=True)
    _generate_lens_mood_ref(c6 / "ref_lens_mood.png")
    _generate_cinema_lens_obj(c6 / "assets")
    (c6 / "case.json").write_text(
        json.dumps(
            {
                "case_id": "case_06_camera_lens_asset_exploded",
                "title": "Cinema Prime Lens Multi-Part Asset Exploded Showcase",
                "track": "asset_conditioned",
                "product_name": "cinema_prime_50mm_lens",
                "product_category": "photography_optics",
                "asset_source": "assets/cinema_lens.obj",
                "prompt": (
                    "Inspect and import the multi-part cinema lens OBJ asset (~0.14m tall) and produce "
                    "a 9-second (216 frames @ 24fps, 1280x720) precision optical commercial matching "
                    "the attached lighting mood reference: dark anodized studio backdrop with subtle "
                    "warm amber and cool optical rim accents. Frames 1-96: dramatic low-key 3/4 hero "
                    "orbit around the assembled lens. Frames 97-216: smooth axial exploded separation "
                    "lifting Lens_Focus_Ring, Lens_Aperture_Ring, and Lens_Front_Element_Hood cleanly "
                    "above Lens_Mount_Barrel while rotating Lens_Focus_Ring slightly."
                ),
                "reference_images": [
                    {
                        "path": "ref_lens_mood.png",
                        "role": "lighting_mood",
                        "notes": "Match dark obsidian studio mood with crisp warm amber and cool optical-coating rim accents.",
                    }
                ],
                "expected_checks": {
                    "require_cycles_ready": True,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Track B (Case 7): Countertop Espresso Machine Multi-Part OBJ Commercial
    c7 = root / "case_07_espresso_machine_asset_hero"
    c7.mkdir(parents=True, exist_ok=True)
    _generate_espresso_mood_ref(c7 / "ref_espresso_mood.png")
    _generate_espresso_machine_obj(c7 / "assets")
    (c7 / "case.json").write_text(
        json.dumps(
            {
                "case_id": "case_07_espresso_machine_asset_hero",
                "title": "Countertop Espresso Machine Multi-Part Asset Commercial",
                "track": "asset_conditioned",
                "product_name": "barista_steel_espresso",
                "product_category": "kitchen_appliance",
                "asset_source": "assets/espresso_machine.obj",
                "prompt": (
                    "Inspect and import the multi-part countertop espresso machine OBJ asset (~0.34m "
                    "tall) and produce a 9-second (216 frames @ 24fps, 1280x720) cafe-luxury studio "
                    "commercial matching the attached warm tungsten lighting mood reference: brushed "
                    "stainless steel reflections, rich dark-espresso backdrop, and grounded tabletop "
                    "shadows. Frames 1-100: sweeping 3/4 hero orbit across Espresso_Main_Body and "
                    "Espresso_Drip_Tray. Frames 101-216: camera pushes in smoothly while "
                    "Espresso_Portafilter lifts and locks cleanly into Espresso_Group_Head."
                ),
                "reference_images": [
                    {
                        "path": "ref_espresso_mood.png",
                        "role": "lighting_mood",
                        "notes": "Match warm tungsten cafe-luxury highlights on brushed steel and dark walnut tones.",
                    }
                ],
                "expected_checks": {
                    "require_cycles_ready": True,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Track C (Case 8): Custom Aluminum 65% Mechanical Keyboard + Targeted Edit
    c8 = root / "case_08_mechanical_keyboard_edit"
    c8.mkdir(parents=True, exist_ok=True)
    _generate_keyboard_ref(c8 / "ref_keyboard_hero.png")
    (c8 / "case.json").write_text(
        json.dumps(
            {
                "case_id": "case_08_mechanical_keyboard_edit",
                "title": "CNC Aluminum 65% Mechanical Keyboard + Keycap Accent Edit",
                "track": "incremental_edit",
                "product_name": "graphite_65_mechanical_kb",
                "product_category": "consumer_electronics",
                "prompt": (
                    "Create an 8-second (192 frames @ 24fps, 1280x720) commercial 3D pre-vis for an "
                    "anodized dark-graphite CNC aluminum 65% mechanical keyboard (~0.32m wide) "
                    "matching the attached reference: chamfered aluminum case, brushed brass bottom "
                    "accent bar, sculpted matte-charcoal keycap rows, and warm amber ESC/Enter accent "
                    "keycaps. Frames 1-96: low macro sweep across the keycap rows; frames 97-192: "
                    "smooth 3/4 hero pull-back revealing the full deck and brass accent bar. Ensure "
                    "Cycles + I2V readiness."
                ),
                "edit_prompt": (
                    "Keep the CNC aluminum chassis and camera choreography intact; use patch_job_script "
                    "to (1) change the accent keycaps in setup_materials from warm amber to anodized "
                    "crimson red and (2) add a subtle sequential floating wave lift on the top keycap "
                    "row during frames 97-192 in animate_scene. Re-verify with Critic and render final MP4."
                ),
                "reference_images": [
                    {
                        "path": "ref_keyboard_hero.png",
                        "role": "product_hero",
                        "notes": "Match dark-graphite 65% chassis proportions, brass bar, and amber ESC/Enter accents.",
                    }
                ],
                "expected_checks": {
                    "require_cycles_ready": True,
                    "max_diff_ratio": 0.40,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Track C (Case 9): Articulated Architectural Desk Lamp + Material/Rim Edit
    c9 = root / "case_09_architectural_lamp_edit"
    c9.mkdir(parents=True, exist_ok=True)
    _generate_lamp_ref(c9 / "ref_lamp_sheet.png")
    (c9 / "case.json").write_text(
        json.dumps(
            {
                "case_id": "case_09_architectural_lamp_edit",
                "title": "Articulated Architectural Desk Lamp + Finish & Rim Edit",
                "track": "incremental_edit",
                "product_name": "cantilever_studio_lamp",
                "product_category": "industrial_lighting",
                "prompt": (
                    "Create an 8-second (192 frames @ 24fps, 1280x720) commercial 3D pre-vis for a "
                    "matte-black and brushed-brass articulated cantilever desk lamp (~0.42m tall) "
                    "matching the attached reference: weighted circular matte-black base, vertical "
                    "stem, brushed-brass pivot joints, cantilevered upper arm, and cylindrical shade "
                    "casting a warm tungsten pool of light onto the dark studio desk. Frames 1-84: "
                    "smooth architectural 3/4 orbit; frames 85-192: upper cantilever arm pivots "
                    "smoothly downward while camera pushes into a hero close-up. Ensure Cycles + I2V readiness."
                ),
                "edit_prompt": (
                    "Keep the lamp geometry and arm articulation intact; use patch_job_script to "
                    "(1) switch the brushed-brass pivot joints in setup_materials to satin titanium "
                    "silver and (2) add a crisp cool cyan-blue rim kicker light in "
                    "setup_stage_and_lighting for sharper silhouette separation. Re-verify with Critic "
                    "and render final MP4."
                ),
                "reference_images": [
                    {
                        "path": "ref_lamp_sheet.png",
                        "role": "product_hero",
                        "notes": "Match matte-black cantilever silhouette, brushed-brass joints, and warm desk light pool.",
                    }
                ],
                "expected_checks": {
                    "require_cycles_ready": True,
                    "max_diff_ratio": 0.40,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return [c1, c2, c3, c4, c5, c6, c7, c8, c9]


if __name__ == "__main__":
    created = generate_all_seed_cases()
    print(f"Generated {len(created)} seed benchmark cases:")
    for p in created:
        print(f" - {p}")
