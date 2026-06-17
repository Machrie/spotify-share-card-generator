"""Spotify Share Card Generator — FastAPI Backend"""

import base64
import io
import os
import re
import time
from pathlib import Path

import httpx
from colorthief import ColorThief
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image, ImageChops, ImageDraw, ImageFont
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="Spotify Share Card Generator")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CANVAS_W, CANVAS_H = 1080, 1920  # 9:16 story ratio
FONTS_DIR = Path(__file__).parent / "fonts"
FONT_BOLD = FONTS_DIR / "Pretendard-Bold.otf"
FONT_REGULAR = FONTS_DIR / "Pretendard-Regular.otf"
FONT_JP_BOLD = FONTS_DIR / "PretendardJP-Bold.otf"
FONT_JP_REGULAR = FONTS_DIR / "PretendardJP-Regular.otf"

SPOTIFY_GREEN = (30, 215, 96)

SPOTIFY_CLIENT_ID = os.environ.get("SPOTIFY_CLIENT_ID", "")
SPOTIFY_CLIENT_SECRET = os.environ.get("SPOTIFY_CLIENT_SECRET", "")
_token_cache: dict = {"token": None, "expires_at": 0.0}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    url: str
    color: str | None = None  # Optional hex color e.g. "#1e90ff"


class PaletteRequest(BaseModel):
    url: str


# ---------------------------------------------------------------------------
# Spotify Web API
# ---------------------------------------------------------------------------
async def _get_spotify_token() -> str:
    """Get or refresh access token via Client Credentials flow."""
    now = time.time()
    if _token_cache["token"] and _token_cache["expires_at"] > now + 60:
        return _token_cache["token"]

    if not SPOTIFY_CLIENT_ID or not SPOTIFY_CLIENT_SECRET:
        raise ValueError(
            "SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET env vars must be set"
        )

    auth = base64.b64encode(
        f"{SPOTIFY_CLIENT_ID}:{SPOTIFY_CLIENT_SECRET}".encode()
    ).decode()

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            "https://accounts.spotify.com/api/token",
            headers={"Authorization": f"Basic {auth}"},
            data={"grant_type": "client_credentials"},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

    _token_cache["token"] = data["access_token"]
    _token_cache["expires_at"] = now + data["expires_in"]
    return data["access_token"]


async def fetch_track_metadata(track_id: str) -> dict:
    """Fetch track info from Spotify Web API."""
    token = await _get_spotify_token()
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"https://api.spotify.com/v1/tracks/{track_id}",
            headers={"Authorization": f"Bearer {token}"},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()

    title = data["name"]
    artists = ", ".join(a["name"] for a in data["artists"])
    images = data["album"]["images"]
    cover_url = images[0]["url"] if images else ""

    return {"title": title, "artist": artists, "cover_url": cover_url}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def extract_track_id(url: str) -> str:
    """Parse track ID from Spotify URL or URI."""
    m = re.search(r"open\.spotify\.com/track/([A-Za-z0-9]+)", url)
    if m:
        return m.group(1)
    m = re.search(r"spotify:track:([A-Za-z0-9]+)", url)
    if m:
        return m.group(1)
    raise ValueError("Invalid Spotify track URL/URI")


async def download_image(url: str) -> bytes:
    """Download image bytes from URL."""
    async with httpx.AsyncClient(follow_redirects=True) as client:
        resp = await client.get(url, timeout=15)
        resp.raise_for_status()
        return resp.content


def extract_dominant_color(image_bytes: bytes) -> tuple[int, int, int]:
    """Extract dominant color from image."""
    ct = ColorThief(io.BytesIO(image_bytes))
    return ct.get_color(quality=5)


def extract_palette(image_bytes: bytes, count: int = 8) -> list[tuple[int, int, int]]:
    """Extract a color palette from the cover image."""
    ct = ColorThief(io.BytesIO(image_bytes))
    return ct.get_palette(color_count=count, quality=5)


def _has_japanese(text: str) -> bool:
    """Check if text contains Japanese-specific characters."""
    for ch in text:
        cp = ord(ch)
        if (0x3040 <= cp <= 0x309F or    # Hiragana
            0x30A0 <= cp <= 0x30FF or     # Katakana
            0x4E00 <= cp <= 0x9FFF):      # CJK Unified Ideographs
            return True
    return False


def _get_font(text: str, size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    """Select font per text field — JP variant for Japanese, Pretendard otherwise."""
    is_jp = _has_japanese(text)
    if bold:
        path = FONT_JP_BOLD if is_jp and FONT_JP_BOLD.exists() else FONT_BOLD
    else:
        path = FONT_JP_REGULAR if is_jp and FONT_JP_REGULAR.exists() else FONT_REGULAR
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


def _parse_hex_color(hex_str: str) -> tuple[int, int, int]:
    """Parse '#rrggbb' to (r, g, b) tuple."""
    hex_str = hex_str.lstrip("#")
    if len(hex_str) != 6:
        raise ValueError(f"Invalid hex color: #{hex_str}")
    return (int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16))


def make_rounded_image(img: Image.Image, radius: int) -> Image.Image:
    """Apply rounded corners to an image."""
    mask = Image.new("L", img.size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle([(0, 0), img.size], radius=radius, fill=255)
    result = img.copy()
    result.putalpha(mask)
    return result


def _wrap_text(
    text: str, font, max_width: int, draw: ImageDraw.ImageDraw
) -> list[str]:
    """Word-wrap text to fit within max_width."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        test = f"{current} {word}".strip()
        w = draw.textbbox((0, 0), test, font=font)[2]
        if w <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [text]


def _render_spotify_icon(size: int) -> Image.Image:
    """Render a clean Spotify icon using 4x supersampled arcs + rotation."""
    scale = 4
    s = size * scale
    cx, cy = s // 2, s // 2
    r = s // 2 - scale

    # Green circle
    base = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(base).ellipse(
        [(cx - r, cy - r), (cx + r, cy + r)], fill=SPOTIFY_GREEN
    )

    # Three arcs on a separate layer
    arcs = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(arcs)
    lw = int(3.5 * scale)

    for r_ratio, y_off in [(0.62, 0.10), (0.45, 0.10), (0.28, 0.10)]:
        ar = int(r * r_ratio)
        acy = cy + int(r * y_off)
        d.arc(
            [cx - ar, acy - ar, cx + ar, acy + ar],
            start=205, end=335,
            fill=(0, 0, 0), width=lw,
        )

    # Rotate arcs for the characteristic Spotify tilt
    arcs = arcs.rotate(15, center=(cx, cy), resample=Image.BICUBIC)

    # Clip arcs to circle
    circle_mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(circle_mask).ellipse(
        [(cx - r, cy - r), (cx + r, cy + r)], fill=255
    )
    arcs.putalpha(ImageChops.multiply(arcs.split()[3], circle_mask))

    result = Image.alpha_composite(base, arcs)
    return result.resize((size, size), Image.LANCZOS)


# ---------------------------------------------------------------------------
# Card Rendering
# ---------------------------------------------------------------------------
def render_card(
    track_name: str,
    artist_name: str,
    cover_bytes: bytes,
    bg_color: tuple[int, int, int],
) -> bytes:
    """Render a 1080×1920 card matching the official Spotify share card design."""
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H))
    draw = ImageDraw.Draw(canvas)

    # -- Background: subtle gradient from dominant color --
    for y in range(CANVAS_H):
        ratio = y / CANVAS_H
        factor = 1.0 - ratio * 0.25
        r = min(255, max(0, int(bg_color[0] * factor)))
        g = min(255, max(0, int(bg_color[1] * factor)))
        b = min(255, max(0, int(bg_color[2] * factor)))
        draw.line([(0, y), (CANVAS_W, y)], fill=(r, g, b))

    # -- Fonts (per-field, auto-selecting JP variant when needed) --
    font_title = _get_font(track_name, 48, bold=True)
    font_artist = _get_font(artist_name, 32, bold=False)
    font_spotify = _get_font("Spotify", 26, bold=True)

    # -- Card geometry --
    card_margin_x = 80
    card_w = CANVAS_W - card_margin_x * 2
    card_x = card_margin_x
    inner_pad = 36
    cover_size = card_w - inner_pad * 2

    # Measure text
    title_lines = _wrap_text(track_name, font_title, cover_size, draw)
    line_h = draw.textbbox((0, 0), "Ay가", font=font_title)[3]
    title_h = line_h * len(title_lines) + 4 * max(0, len(title_lines) - 1)
    artist_h = draw.textbbox((0, 0), artist_name, font=font_artist)[3]

    icon_size = 36
    card_h = (
        inner_pad + cover_size + 28 + title_h + 10 + artist_h
        + 32 + icon_size + inner_pad
    )
    card_y = (CANVAS_H - card_h) // 2 - 30

    # -- Dark card --
    draw.rounded_rectangle(
        [(card_x, card_y), (card_x + card_w, card_y + card_h)],
        radius=24, fill=(24, 24, 24),
    )

    # -- Cover art --
    cover = Image.open(io.BytesIO(cover_bytes)).convert("RGBA")
    cover = cover.resize((cover_size, cover_size), Image.LANCZOS)
    cover = make_rounded_image(cover, 16)
    cx = card_x + inner_pad
    cy = card_y + inner_pad
    canvas.paste(cover, (cx, cy), cover)

    # -- Track title (left-aligned) --
    tx = card_x + inner_pad
    ty = cy + cover_size + 28
    for line in title_lines:
        draw.text((tx, ty), line, font=font_title, fill=(255, 255, 255))
        ty += line_h + 4

    # -- Artist name --
    ty += 6
    draw.text((tx, ty), artist_name, font=font_artist, fill=(179, 179, 179))

    # -- Spotify icon + text --
    sy = card_y + card_h - inner_pad - icon_size
    icon = _render_spotify_icon(icon_size)
    canvas.paste(icon, (tx, sy), icon)
    draw.text(
        (tx + icon_size + 10, sy + 4),
        "Spotify",
        font=font_spotify, fill=(255, 255, 255),
    )

    # -- Export --
    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    buf.seek(0)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/palette")
async def get_palette(req: PaletteRequest):
    """Return track metadata + selectable color palette from cover art."""
    try:
        track_id = extract_track_id(req.url)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid Spotify track URL")

    try:
        metadata = await fetch_track_metadata(track_id)
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"Spotify API error: {e}")

    if not metadata["cover_url"]:
        raise HTTPException(status_code=502, detail="No cover image found")

    try:
        cover_bytes = await download_image(metadata["cover_url"])
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="Failed to download cover image")

    palette = extract_palette(cover_bytes, count=8)

    return {
        "title": metadata["title"],
        "artist": metadata["artist"],
        "cover_url": metadata["cover_url"],
        "colors": [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in palette],
    }


@app.post("/generate")
async def generate_card(req: GenerateRequest):
    """Generate a Spotify share card image from a track URL."""
    try:
        track_id = extract_track_id(req.url)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid Spotify track URL")

    try:
        metadata = await fetch_track_metadata(track_id)
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"Spotify API error: {e}")

    if not metadata["cover_url"]:
        raise HTTPException(status_code=502, detail="No cover image found")

    try:
        cover_bytes = await download_image(metadata["cover_url"])
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="Failed to download cover image")

    # Use specified color or extract dominant from cover
    if req.color:
        try:
            bg_color = _parse_hex_color(req.color)
        except ValueError:
            raise HTTPException(
                status_code=400, detail="Invalid color format. Use #rrggbb"
            )
    else:
        bg_color = extract_dominant_color(cover_bytes)

    png_bytes = render_card(
        track_name=metadata["title"],
        artist_name=metadata["artist"],
        cover_bytes=cover_bytes,
        bg_color=bg_color,
    )

    return StreamingResponse(
        io.BytesIO(png_bytes),
        media_type="image/png",
        headers={"Content-Disposition": "inline; filename=spotify_card.png"},
    )
