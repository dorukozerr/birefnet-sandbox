"""
NOTE: This is fully AI generated, I did not verified anything pls be nice.

---

Tests for everything documented in README.md and SKILL.md.

Assumes CWD == project root (where remove_bg.py, server.py, example_inputs/,
and outputs/ live, plus a populated .venv). Run from there:

  uv run pytest tests.py -v          # full suite (downloads ~2.4 GB on first run)
  uv run pytest tests.py -v -k cli   # filter by name

What's verified per documented surface:

  CLI:    auto (default + explicit -o), batch into a directory, default
          output next to input, stdin→stdout pipe, bad-path nonzero exit;
          text mode (single + multi prompt).
  Python: pick_device / load_auto / auto_mask / cutout / mask routing
          and _normalize_prompts; text_mask + load_text.

Result verification: outputs are RGBA, same size as input, alpha non-trivial
(some foreground present). Heavy paths use --auto-size 256 for speed.
"""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path.cwd()
INPUTS = ROOT / "example_inputs"
OUTPUTS = ROOT / "outputs"
SAMPLE = INPUTS / "0.jpg"


# ---- session setup ------------------------------------------------------

@pytest.fixture(scope="session", autouse=True)
def _project_layout():
    """Sanity-check layout."""
    assert (ROOT / "remove_bg.py").exists(), \
        f"remove_bg.py not found in {ROOT} — run tests from the project root"
    assert (ROOT / "server.py").exists(), "server.py not found"
    assert INPUTS.is_dir() and any(INPUTS.iterdir()), \
        f"{INPUTS} missing or empty"
    OUTPUTS.mkdir(exist_ok=True)
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def rbg(_project_layout):
    import remove_bg
    return remove_bg


@pytest.fixture(scope="session")
def device(rbg):
    return rbg.pick_device()


@pytest.fixture(scope="session")
def auto_model(rbg, device):
    return rbg.load_auto(device=device)


@pytest.fixture(scope="session")
def text_models(rbg, device):
    return rbg.load_text(device=device)


# ---- helpers ------------------------------------------------------------

def _assert_valid_cutout(out_path: Path, src_path: Path) -> None:
    assert out_path.exists(), f"{out_path} not produced"
    out = Image.open(out_path)
    src = Image.open(src_path)
    assert out.mode == "RGBA", f"expected RGBA, got {out.mode}"
    assert out.size == src.size, f"size mismatch: out={out.size} src={src.size}"
    alpha = np.array(out.split()[-1])
    assert alpha.max() > 100, "alpha is near-zero everywhere — model produced no foreground"


def _run_cli(*args: str, input_bytes: bytes | None = None, timeout: int = 600):
    return subprocess.run(
        ["uv", "run", "python", "remove_bg.py", *args],
        input=input_bytes, capture_output=True, cwd=ROOT, timeout=timeout,
    )


# ---- Python module tests (in-process; model loaded once) ----------------

def test_pick_device_returns_torch_device(rbg):
    import torch
    d = rbg.pick_device()
    assert isinstance(d, torch.device)
    assert d.type in {"cuda", "mps", "cpu"}


def test_load_auto_returns_module(auto_model):
    import torch
    assert isinstance(auto_model, torch.nn.Module)


def test_auto_mask_shape_and_mode(rbg, auto_model):
    img = Image.open(SAMPLE).convert("RGB")
    m = rbg.auto_mask(img, auto_model, size=256)
    assert m.size == img.size
    assert m.mode == "L"
    assert np.array(m).max() > 50, "mask is empty"


def test_cutout_returns_rgba(rbg, auto_model):
    img = Image.open(SAMPLE).convert("RGB")
    out = rbg.cutout(img, model=auto_model, size=256)
    assert out.mode == "RGBA"
    assert out.size == img.size


def test_mask_routes_auto_when_no_prompt(rbg, auto_model):
    img = Image.open(SAMPLE).convert("RGB")
    m = rbg.mask(img, prompt=None, model=auto_model, size=256)
    assert m.mode == "L" and m.size == img.size


def test_normalize_prompts(rbg):
    assert rbg._normalize_prompts(["Cat", "Dog."]) == "cat. dog."
    with pytest.raises(ValueError):
        rbg._normalize_prompts([])
    with pytest.raises(ValueError):
        rbg._normalize_prompts(["", "  "])


def test_text_mask_raises_on_no_match(rbg, text_models):
    img = Image.open(SAMPLE).convert("RGB")
    with pytest.raises(ValueError):
        rbg.text_mask(
            img, ["xyzzy_nonexistent_subject"], text_models,
            box_thr=0.99, text_thr=0.99,
        )


def test_text_mask_basic(rbg, text_models):
    img = Image.open(SAMPLE).convert("RGB")
    m = None
    try:
        m = rbg.text_mask(
            img, ["object"], text_models,
            box_thr=0.15, text_thr=0.15,
        )
    except ValueError as e:
        pytest.skip(f"no detections in sample with generic prompt: {e}")
    assert m is not None
    assert m.size == img.size and m.mode == "L"


# ---- CLI tests (subprocess — each spawns its own uv env) ---------------

def test_cli_auto_explicit_output():
    out = OUTPUTS / "test_cli_auto.png"
    out.unlink(missing_ok=True)
    r = _run_cli(str(SAMPLE), "-o", str(out), "--auto-size", "256")
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    _assert_valid_cutout(out, SAMPLE)


def test_cli_batch_into_dir():
    a = INPUTS / "0.jpg"
    b = INPUTS / "1.jpg"
    if not b.exists():
        pytest.skip(f"need {b} for batch test")
    out_a = OUTPUTS / "0.png"
    out_b = OUTPUTS / "1.png"
    out_a.unlink(missing_ok=True)
    out_b.unlink(missing_ok=True)
    r = _run_cli(str(a), str(b), "-o", str(OUTPUTS), "--auto-size", "256")
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    _assert_valid_cutout(out_a, a)
    _assert_valid_cutout(out_b, b)


def test_cli_default_output_next_to_input(tmp_path):
    src = tmp_path / "img.jpg"
    Image.open(SAMPLE).save(src, "JPEG")
    expected = src.with_suffix(".png")
    r = _run_cli(str(src), "--auto-size", "256")
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    _assert_valid_cutout(expected, src)


def test_cli_stdin_stdout():
    img_bytes = SAMPLE.read_bytes()
    r = _run_cli("-", "--auto-size", "256", input_bytes=img_bytes)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    out = Image.open(io.BytesIO(r.stdout))
    src = Image.open(SAMPLE)
    assert out.mode == "RGBA"
    assert out.size == src.size
    alpha = np.array(out.split()[-1])
    assert alpha.max() > 100


def test_cli_bad_path_nonzero_exit():
    r = _run_cli("does/not/exist.jpg", "--auto-size", "256")
    assert r.returncode != 0
    assert b"does/not/exist.jpg" in r.stderr


def test_cli_text_mode_single_prompt():
    out = OUTPUTS / "test_cli_text_single.png"
    out.unlink(missing_ok=True)
    r = _run_cli(
        str(SAMPLE), "-o", str(out),
        "--prompt", "object",
        "--box-threshold", "0.15", "--text-threshold", "0.15",
    )
    if r.returncode != 0 and b"no regions matched" in r.stderr:
        pytest.skip("no detections in sample with generic prompt")
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    _assert_valid_cutout(out, SAMPLE)


def test_cli_text_mode_multiple_prompts():
    out = OUTPUTS / "test_cli_text_multi.png"
    out.unlink(missing_ok=True)
    r = _run_cli(
        str(SAMPLE), "-o", str(out),
        "--prompt", "object", "--prompt", "thing",
        "--box-threshold", "0.15", "--text-threshold", "0.15",
    )
    if r.returncode != 0 and b"no regions matched" in r.stderr:
        pytest.skip("no detections")
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    _assert_valid_cutout(out, SAMPLE)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "--tb=short", *sys.argv[1:]]))
