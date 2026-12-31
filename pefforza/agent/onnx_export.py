"""ONNX export and PyTorch-free inference for the ``neural`` tier.

Exporting a Stable-Baselines3 PPO checkpoint (``.zip``) extracts its feature
extractor, policy MLP head, and action projection into a standalone ``.onnx``
graph mapping ``board`` ``(batch, 6, 7)`` float32 observations to raw column
``logits`` ``(batch, 7)``.

:func:`onnx_agent` runs that graph through ``onnxruntime`` without importing
PyTorch or Stable-Baselines3, avoiding the ~1-2 s framework start-up cost.
Passing a ``.onnx`` path to ``--model`` with ``--difficulty neural`` selects
this backend automatically.

Usage::

    python -m pefforza.agent.onnx_export --out pefforza/agent/models/notebook_model.onnx
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np

from pefforza.agent.evaluate import Agent
from pefforza.constants import COLS, DEFAULT_MODEL_PATH, ROWS
from pefforza.rules import Board, swap_perspective

logger = logging.getLogger(__name__)

DEFAULT_OPSET = 17
INPUT_NAME = "board"
OUTPUT_NAME = "logits"


def build_policy_logits_module(model: Any) -> Any:
    """Wrap an SB3 actor-critic ``model`` in a pure ``torch.nn.Module``.

    Input: float32 board tensor of shape ``(batch, ROWS, COLS)`` from the
    mover's perspective (``0=empty, 1=self, 2=opponent``).
    Output: float32 action logits of shape ``(batch, COLS)``.
    """
    import torch
    from torch import nn

    policy = model.policy
    policy.set_training_mode(False)

    class _PolicyLogits(nn.Module):
        def __init__(self, sb3_policy: Any) -> None:
            super().__init__()
            self.features_extractor = sb3_policy.features_extractor
            self.policy_net = sb3_policy.mlp_extractor.policy_net
            self.action_net = sb3_policy.action_net

        def forward(self, board: torch.Tensor) -> torch.Tensor:
            features = self.features_extractor(board)
            latent_pi = self.policy_net(features)
            return self.action_net(latent_pi)

    module = _PolicyLogits(policy)
    module.eval()
    return module


def export_onnx(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    out_path: Path | str | None = None,
    *,
    opset_version: int = DEFAULT_OPSET,
) -> Path:
    """Export an SB3 PPO checkpoint to an ONNX policy-logits graph."""
    import torch
    from stable_baselines3 import PPO

    src = Path(model_path)
    dst = Path(out_path) if out_path is not None else src.with_suffix(".onnx")
    dst.parent.mkdir(parents=True, exist_ok=True)

    model = PPO.load(str(src), device="cpu")
    module = build_policy_logits_module(model)
    dummy = torch.zeros((1, ROWS, COLS), dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "input_names": [INPUT_NAME],
        "output_names": [OUTPUT_NAME],
        "dynamic_axes": {INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
        "opset_version": opset_version,
    }
    try:
        torch.onnx.export(module, (dummy,), str(dst), dynamo=False, **export_kwargs)
    except TypeError:  # older PyTorch without the `dynamo` keyword
        torch.onnx.export(module, (dummy,), str(dst), **export_kwargs)
    logger.info("Exported ONNX policy to %s (opset %d)", dst, opset_version)
    return dst


def onnx_agent(model_path: Path | str, *, session: Any | None = None) -> Agent:
    """Wrap an exported ``.onnx`` policy for PyTorch-free deterministic play.

    Masks illegal columns out of the predicted logits, matching
    :func:`pefforza.agent.evaluate.model_agent` on deterministic play.
    """
    if session is None:
        import onnxruntime as ort

        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def select(board: Board, my_id: int, valid: list[int]) -> int:
        obs = board if my_id == 1 else swap_perspective(board)
        batch = np.ascontiguousarray(obs, dtype=np.float32)[None, :, :]
        from pefforza.agent.difficulty import ModelUnavailableError

        try:
            (output,) = session.run(None, {input_name: batch})
            logits = np.asarray(output)
        except Exception as exc:
            raise ModelUnavailableError(f"ONNX inference failed: {exc}") from exc
        if logits.shape != (1, COLS) or logits.dtype.kind != "f" or not np.isfinite(logits).all():
            raise ModelUnavailableError(
                f"ONNX policy must return (1, {COLS}) finite floating-point logits"
            )
        return max(valid, key=lambda c: float(logits[0, c]))

    return select


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export a Pefforza SB3 PPO checkpoint to ONNX for PyTorch-free inference."
    )
    p.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Source SB3 checkpoint (.zip; default: {DEFAULT_MODEL_PATH}).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Destination .onnx file (default: next to --model with .onnx suffix).",
    )
    p.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_OPSET,
        help=f"ONNX opset version (default: {DEFAULT_OPSET}).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args(argv)
    out = export_onnx(args.model, args.out, opset_version=args.opset)
    print(f"Exported ONNX model to {out}")
    return 0


__all__ = [
    "DEFAULT_OPSET",
    "INPUT_NAME",
    "OUTPUT_NAME",
    "build_policy_logits_module",
    "export_onnx",
    "onnx_agent",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
