"""
Background removal — auto (BiRefNet) or text-prompted (GroundingDINO + SAM).

Two modes, picked from the args:
  no  --prompt  →  BiRefNet finds the subject automatically.
  with --prompt →  GroundingDINO locates the prompt's region, SAM masks it.

CLI:
  uv run python remove_bg.py photo.jpg                  # auto, writes photo.png
  uv run python remove_bg.py photo.jpg --prompt earth   # text mode
  uv run python remove_bg.py *.jpg -o out/              # batch (model loads once)
  cat in.jpg | uv run python remove_bg.py - > out.png   # stdin → stdout PNG

Library:
  from remove_bg import cutout
  cutout(image, prompt="earth").save("out.png")

First run downloads ~900 MB (auto) or ~1.5 GB (text) into ~/.cache/huggingface.
Auto-selects CUDA > MPS > CPU.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, NamedTuple

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForImageSegmentation,
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SamModel,
    SamProcessor,
)


_AUTO_SIZES = {
    "ZhengPeng7/BiRefNet": 1024,
    "ZhengPeng7/BiRefNet_HR": 2048,
    "ZhengPeng7/BiRefNet-matting": 1024,
    "ZhengPeng7/BiRefNet-portrait": 1024,
    "ZhengPeng7/BiRefNet-DIS5K": 1024,
    "briaai/RMBG-2.0": 1024,
}

DEFAULT_AUTO = "ZhengPeng7/BiRefNet"
DEFAULT_DETECTOR = "IDEA-Research/grounding-dino-tiny"
DEFAULT_SEGMENTER = "facebook/sam-vit-large"


class TextModels(NamedTuple):
    # `Any` because GroundingDINO's processor type isn't cleanly exposed by
    # transformers (AutoProcessor is a factory; the concrete class varies).
    det_proc: Any
    det_model: torch.nn.Module
    sam_proc: SamProcessor
    sam_model: SamModel


# ---- public API ---------------------------------------------------------

def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_auto(model_id: str = DEFAULT_AUTO, device: torch.device | None = None) -> torch.nn.Module:
    device = device or pick_device()
    torch.set_float32_matmul_precision("high")
    model = AutoModelForImageSegmentation.from_pretrained(
        model_id, trust_remote_code=True)
    # fp32: some variants ship as fp16; MPS handles that poorly.
    return model.float().to(device).eval()


def load_text(
    detector: str = DEFAULT_DETECTOR,
    segmenter: str = DEFAULT_SEGMENTER,
    device: torch.device | None = None,
) -> TextModels:
    device = device or pick_device()
    det_proc = AutoProcessor.from_pretrained(detector)
    det_model = (
        AutoModelForZeroShotObjectDetection.from_pretrained(detector)
        .float().to(device).eval()
    )
    sam_proc = SamProcessor.from_pretrained(segmenter)
    sam_model = SamModel.from_pretrained(segmenter).float().to(
        device).eval()  # pyright: ignore[reportArgumentType]
    return TextModels(det_proc, det_model, sam_proc, sam_model)


def auto_mask(
    image: Image.Image,
    model: str | torch.nn.Module = DEFAULT_AUTO,
    *,
    size: int | None = None,
    device: torch.device | None = None,
) -> Image.Image:
    """Foreground alpha mask via BiRefNet. `model` is a repo id or a loaded module."""
    if isinstance(model, str):
        size = size or _AUTO_SIZES.get(model, 1024)
        device = device or pick_device()
        model = load_auto(model, device)
    else:
        size = size or 1024
        device = device or next(model.parameters()).device

    pre = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    # Compose's return type is loose; the pipeline ends in Normalize so this is a Tensor.
    # pyright: ignore[reportAttributeAccessIssue]
    tensor = pre(image).unsqueeze(0).to(device)
    with torch.no_grad():
        preds = model(tensor)[-1].sigmoid().cpu()
    return transforms.ToPILImage()(preds[0].squeeze()).resize(image.size)


def text_mask(
    image: Image.Image,
    prompts: str | list[str],
    models: TextModels | None = None,
    *,
    detector: str = DEFAULT_DETECTOR,
    segmenter: str = DEFAULT_SEGMENTER,
    box_thr: float = 0.4,
    text_thr: float = 0.3,
    device: torch.device | None = None,
) -> Image.Image:
    """Foreground alpha mask via GroundingDINO + SAM. `models` is a TextModels or None."""
    if isinstance(prompts, str):
        prompts = [prompts]
    text = _normalize_prompts(prompts)
    W, H = image.size

    if models is None:
        device = device or pick_device()
        models = load_text(detector, segmenter, device)
    device = device or next(models.det_model.parameters()).device

    det_inputs = models.det_proc(
        images=image, text=text, return_tensors="pt").to(device)
    with torch.no_grad():
        det_outputs = models.det_model(**det_inputs)
    det_results = models.det_proc.post_process_grounded_object_detection(
        det_outputs, det_inputs.input_ids,
        threshold=box_thr, text_threshold=text_thr,
        target_sizes=[(H, W)],
    )[0]
    boxes = det_results["boxes"].cpu()
    if boxes.numel() == 0:
        raise ValueError(
            f"no regions matched {text!r} at box>={box_thr}, text>={text_thr}"
        )

    sam_inputs = models.sam_proc(
        image,
        input_boxes=[[b.tolist() for b in boxes]],
        return_tensors="pt",
    )
    # MPS lacks float64; downcast doubles before moving.
    for k, v in list(sam_inputs.items()):
        if torch.is_tensor(v) and v.dtype == torch.float64:
            sam_inputs[k] = v.float()
    sam_inputs = sam_inputs.to(device)

    with torch.no_grad():
        sam_outputs = models.sam_model(**sam_inputs, multimask_output=False)
    sam_masks = models.sam_proc.image_processor.post_process_masks(
        sam_outputs.pred_masks.cpu(),
        sam_inputs["original_sizes"].cpu(),
        sam_inputs["reshaped_input_sizes"].cpu(),
    )[0]
    combined = sam_masks[:, 0].any(dim=0).numpy().astype(np.uint8) * 255
    return Image.fromarray(combined)


def mask(image: Image.Image, prompt: str | list[str] | None = None, **opts) -> Image.Image:
    """Single entry point. Picks auto vs text by prompt presence."""
    if prompt:
        return text_mask(image, prompt, **opts)
    return auto_mask(image, **opts)


def cutout(image: Image.Image, prompt: str | list[str] | None = None, **opts) -> Image.Image:
    """RGBA image with the background made transparent."""
    m = mask(image, prompt, **opts)
    out = image.convert("RGBA")
    out.putalpha(m)
    return out


def _normalize_prompts(prompts: list[str]) -> str:
    cleaned = [p.strip().lower().rstrip(".") for p in prompts if p.strip()]
    if not cleaned:
        raise ValueError("at least one prompt required")
    return ". ".join(cleaned) + "."


# ---- CLI ----------------------------------------------------------------

def _read_image(path: str | Path) -> Image.Image:
    if str(path) == "-":
        return Image.open(sys.stdin.buffer).convert("RGB")
    return Image.open(path).convert("RGB")


def _write_image(image: Image.Image, dest: str | Path) -> None:
    if str(dest) == "-":
        image.save(sys.stdout.buffer, format="PNG")
        return
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    image.save(dest, format="PNG")


def _resolve_outputs(inputs: list[Path], output: Path | None) -> list[Path | str]:
    if output is not None and str(output) == "-":
        if len(inputs) != 1:
            raise SystemExit(
                "remove_bg: stdout output requires exactly one input")
        return ["-"]
    if output is None:
        if len(inputs) == 1 and str(inputs[0]) == "-":
            return ["-"]
        return [p.with_suffix(".png") for p in inputs]
    if len(inputs) > 1 or output.is_dir():
        output.mkdir(parents=True, exist_ok=True)
        return [output / f"{p.stem}.png" for p in inputs]
    return [output.with_suffix(".png")]


def main() -> int:
    ap = argparse.ArgumentParser(description=(
        __doc__ or "").strip().splitlines()[0])
    ap.add_argument("inputs", nargs="+", type=Path,
                    help="Image files. Use '-' for stdin.")
    ap.add_argument("-o", "--output", type=Path, default=None,
                    help="Output PNG, directory (batch), or '-' for stdout.")
    ap.add_argument("--prompt", action="append", default=[],
                    help="Subject phrase. Without it, runs auto. Repeatable.")
    ap.add_argument("--auto-model", default=DEFAULT_AUTO)
    ap.add_argument("--auto-size", type=int, default=None)
    ap.add_argument("--detector", default=DEFAULT_DETECTOR)
    ap.add_argument("--segmenter", default=DEFAULT_SEGMENTER)
    ap.add_argument("--box-threshold", type=float, default=0.4)
    ap.add_argument("--text-threshold", type=float, default=0.3)
    args = ap.parse_args()

    outputs = _resolve_outputs(args.inputs, args.output)
    device = pick_device()
    print(f"remove_bg: device={device}", file=sys.stderr)

    if args.prompt:
        text_models = load_text(args.detector, args.segmenter, device)
        auto_model = None
        size = None
    else:
        size = args.auto_size or _AUTO_SIZES.get(args.auto_model, 1024)
        auto_model = load_auto(args.auto_model, device)
        text_models = None

    rc = 0
    for src, dst in zip(args.inputs, outputs):
        try:
            img = _read_image(src)
            if args.prompt:
                assert text_models is not None
                m = text_mask(img, args.prompt, text_models,
                              box_thr=args.box_threshold,
                              text_thr=args.text_threshold)
            else:
                assert auto_model is not None
                m = auto_mask(img, auto_model, size=size)
            out = img.convert("RGBA")
            out.putalpha(m)
            _write_image(out, dst)
            if str(dst) != "-":
                print(f"remove_bg: {src} -> {dst}", file=sys.stderr)
        except Exception as e:
            print(f"remove_bg: {src}: {e}", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
