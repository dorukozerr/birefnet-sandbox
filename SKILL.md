# Hosting & usage

Three surfaces, same model: **CLI**, **Python module**, **HTTP server**. Pick whichever composes best with your tool.

## CLI

```sh
uv run python remove_bg.py photo.jpg                          # auto, writes photo.png next to input
uv run python remove_bg.py *.jpg -o out/                      # batch into out/, model loads once
uv run python remove_bg.py photo.jpg -o out.png               # explicit output
cat in.jpg | uv run python remove_bg.py - > out.png           # stdin → stdout PNG
uv run python remove_bg.py p.jpg --prompt "the cat"           # only "the cat" stays
uv run python remove_bg.py p.jpg --prompt cat --prompt dog    # multiple subjects (union)
uv run python remove_bg.py p.jpg --auto-model briaai/RMBG-2.0 # different auto model (gated)
uv run python remove_bg.py p.jpg --auto-size 512              # smaller input → less RAM, lower quality
uv run python remove_bg.py p.jpg --box-threshold 0.25         # widen text-mode detector
```

Exits 0 on success, 1 if any input failed (others still processed).

## Python

```py
from PIL import Image
from remove_bg import cutout, mask, auto_mask, text_mask, load_auto, load_text

img = Image.open("photo.jpg").convert("RGB")

# one-shot
cutout(img, prompt="earth").save("out.png")

# batch — load once, mask many
m = load_auto()
for p in paths:
    auto_mask(Image.open(p).convert("RGB"), m)

# text mode, batch
tm = load_text()
for p in paths:
    text_mask(Image.open(p).convert("RGB"), ["car"], tm)
```

Public surface: `pick_device`, `load_auto`, `load_text`, `auto_mask`, `text_mask`, `mask`, `cutout`, `TextModels`.

## Browser (Gradio)

```sh
uv run python server.py                                              # localhost only (default)
uv run python server.py --port 8080                                  # custom port
uv run python server.py --public                                     # public *.gradio.live URL, random auth
```

`--public` is the only way to expose a public URL, and it always generates an auth pair (user `admin`, random password printed to stdout once at startup) — there is no public-without-auth path. The auto model is loaded at startup; text models load on the first prompted request, so first prompted call adds ~10–30 s.

## Calling the server from code

```py
from gradio_client import Client
# Username is "admin"; copy the password from the server's stdout at startup.
c = Client("https://xxx.gradio.live", auth=("admin", "<password from server stdout>"))
c.predict("photo.jpg", "", api_name="/predict")     # auto
c.predict("photo.jpg", "earth", api_name="/predict") # prompted
```

If the caller is on the same machine, skip HTTP — just `import remove_bg`.

## Auth & sharing options

`server.py` defaults are deliberately strict:

- Default is local-only. Bind to a port, no tunnel, no auth.
- `--public` opts in to Gradio's tunnel (`*.gradio.live`, ~72 h) and forces basic auth with a random password regenerated each restart. There is no flag combination that produces a public URL without auth.
- For long-lived public deploys, prefer your own reverse proxy + cert over the share tunnel.

## Performance levers

| Lever                                    | Effect                                                 |
| ---------------------------------------- | ------------------------------------------------------ |
| `--auto-size 512`                        | ~4× faster, ~halves RAM, softer edges                  |
| `--auto-model ZhengPeng7/BiRefNet_HR`    | 2048² input — sharper on hi-res, ~4× slower            |
| Switch detector to `grounding-dino-base` | better recall in text mode, ~2× slower                 |
| Switch SAM to `facebook/sam-vit-base`    | ~3× faster text mode, slightly looser masks            |
| `device='cpu'` even with GPU             | fallback for tiny inputs where transfer dwarfs compute |

## Troubleshooting

- **"no regions matched":** lower `--box-threshold`/`--text-threshold`, or rephrase the prompt.
- **First run is slow:** weight download (~900 MB / ~1.5 GB). Cached after.
- **Gradio share URL won't open:** Gradio's tunnel is occasionally rate-limited; drop `--public` to fall back to localhost and reverse-proxy yourself.
