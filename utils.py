import json
from PIL import Image, ImageDraw, ImageFont
import os
import re

# Basic blacklist: extend as needed
BLACKLIST = [
    "porn", "rape", "child", "kill", "terror", "hitler", "bomb"
]

def is_prompt_allowed(prompt: str) -> bool:
    if not prompt:
        return False
    low = prompt.lower()
    for bad in BLACKLIST:
        if bad in low:
            return False
    return True

def sanitize_filename(name: str) -> str:
    if not name:
        return "image"
    # remove illegal filesystem chars
    name = re.sub(r"[^\w\-_. ]", "_", name)
    name = name.strip()
    if not name:
        return "image"
    return name

def _get_text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont):
    """
    Return (width, height) of text using whichever method is available
    across Pillow versions.
    """
    # Prefer textbbox (more accurate)
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        return (w, h)
    except Exception:
        pass

    # Older Pillow versions had textsize
    try:
        return draw.textsize(text, font=font)
    except Exception:
        pass

    # Fallback to font.getsize (may be deprecated on some versions)
    try:
        return font.getsize(text)
    except Exception:
        # absolute fallback
        return (len(text) * 6, 12)

def add_watermark(image: Image.Image, text: str = "AI-generated", opacity: int = 200) -> Image.Image:
    # image -> RGBA
    base = image.convert("RGBA")
    width, height = base.size

    watermark = Image.new("RGBA", base.size, (0,0,0,0))
    draw = ImageDraw.Draw(watermark)

    # choose font (fallback to default)
    try:
        font_size = max(14, width // 40)
        font = ImageFont.truetype("arial.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    text_w, text_h = _get_text_size(draw, text, font)
    padding = 10
    x = width - text_w - padding
    y = height - text_h - padding

    # semi-transparent text
    draw.text((x, y), text, fill=(255,255,255,opacity), font=font)

    combined = Image.alpha_composite(base, watermark)
    return combined.convert("RGB")

def save_metadata(json_path: str, metadata: dict):
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
