"""
Browser UI for remove_bg. Local-only by default; pass --public to expose
a *.gradio.live URL with an auto-generated password (user `admin`,
password printed to stdout once at startup).

  uv run python server.py                  # localhost only (default)
  uv run python server.py --port 8080      # custom port
  uv run python server.py --public         # public *.gradio.live URL with random auth

Loads BiRefNet at startup; loads GroundingDINO + SAM lazily on first prompt.
"""

from __future__ import annotations

import argparse
import os
import secrets

import gradio as gr
from PIL import Image

import remove_bg as rbg


def main() -> int:
    ap = argparse.ArgumentParser(description=(
        __doc__ or "").strip().splitlines()[0])
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("REMOVEBG_PORT", "7860")))
    ap.add_argument("--public", action="store_true",
                    help="Expose a *.gradio.live URL with an auto-generated password.")
    args = ap.parse_args()

    auth: tuple[str, str] | None = None
    if args.public:
        password = secrets.token_urlsafe(8)
        auth = ("admin", password)
        print(f"server: auth admin / {password}")

    device = rbg.pick_device()
    print(f"server: device={device}")
    auto_model = rbg.load_auto(device=device)
    cache: dict[str, rbg.TextModels | None] = {"text": None}

    def process(image: Image.Image, prompt: str) -> Image.Image:
        if image is None:
            raise gr.Error("Upload an image first.")
        prompt = (prompt or "").strip()
        if prompt:
            if cache["text"] is None:
                cache["text"] = rbg.load_text(device=device)
            try:
                m = rbg.text_mask(image, [prompt], cache["text"])
            except ValueError as e:
                raise gr.Error(str(e))
        else:
            m = rbg.auto_mask(image, auto_model)
        out = image.convert("RGBA")
        out.putalpha(m)
        return out

    gr.Interface(
        fn=process,
        inputs=[
            gr.Image(type="pil", label="Image"),
            gr.Textbox(label="Prompt (optional)", placeholder="empty = auto"),
        ],
        outputs=gr.Image(type="pil", format="png", label="Output"),
        title="remove_bg",
    ).launch(share=args.public, server_port=args.port, auth=auth)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
