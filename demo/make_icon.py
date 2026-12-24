#!/usr/bin/env python3
"""產生小站圖示（深色底、雙色聲波對話框）。"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent / "stance-demo.ico"
S = 1024


def rounded_mask(size: int, margin: int, radius: int) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (margin, margin, size - margin, size - margin), radius=radius, fill=255
    )
    return mask


def main() -> None:
    base = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    mask = rounded_mask(S, 72, 232)

    plate = Image.new("RGBA", (S, S), (24, 37, 41, 255))
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((40, 170, 620, 750), fill=(18, 135, 102, 205))
    gd.ellipse((430, 300, 1010, 880), fill=(48, 102, 228, 220))
    glow = glow.filter(ImageFilter.GaussianBlur(92))
    plate = Image.alpha_composite(plate, glow)
    base.paste(plate, (0, 0), mask)

    draw = ImageDraw.Draw(base)
    # 對話框
    bubble_box = (208, 222, 816, 728)
    draw.rounded_rectangle(bubble_box, radius=140, fill=(255, 249, 236, 255))
    draw.polygon([(306, 688), (300, 842), (476, 704)], fill=(255, 249, 236, 255))

    # 聲波：左綠、中墨、右藍
    bars = [
        (342, 408, 392, 592, (18, 122, 91, 255)),
        (420, 334, 470, 666, (18, 122, 91, 255)),
        (498, 386, 548, 614, (24, 37, 41, 255)),
        (576, 314, 626, 686, (45, 94, 216, 255)),
        (654, 392, 704, 608, (45, 94, 216, 255)),
    ]
    for x0, y0, x1, y1, color in bars:
        draw.rounded_rectangle((x0, y0, x1, y1), radius=25, fill=color)

    sizes = [16, 24, 32, 48, 64, 128, 256]
    base.resize((256, 256), Image.Resampling.LANCZOS).save(
        OUT, format="ICO", sizes=[(size, size) for size in sizes]
    )
    print(f"已產生 {OUT}")


if __name__ == "__main__":
    main()
