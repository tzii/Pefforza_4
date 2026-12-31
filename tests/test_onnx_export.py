"""Tests for ONNX export and PyTorch-free neural inference."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pefforza.agent.difficulty import ModelUnavailableError, build_opponent
from pefforza.agent.onnx_export import (
    INPUT_NAME,
    build_policy_logits_module,
    export_onnx,
    main,
    onnx_agent,
)
from pefforza.agent.train import make_model
from pefforza.constants import COLS, ROWS
from pefforza.rules import empty_board, swap_perspective

TINY = {"channels": 8, "blocks": 1, "features_dim": 32}


class _FakeSession:
    """Minimal onnxruntime.InferenceSession stand-in for headless tests."""

    def __init__(self, logits_fn) -> None:
        self.logits_fn = logits_fn
        self.seen_inputs: list[np.ndarray] = []

    def get_inputs(self):
        return [SimpleNamespace(name=INPUT_NAME)]

    def run(self, _outputs, feed):
        arr = feed[INPUT_NAME]
        self.seen_inputs.append(arr.copy())
        return [np.asarray([self.logits_fn(arr[0])], dtype=np.float32)]


def test_policy_logits_module_matches_sb3_distribution_logits():
    model = make_model(seed=0, **TINY)
    module = build_policy_logits_module(model)

    rng = np.random.default_rng(7)
    boards = rng.integers(0, 3, size=(5, ROWS, COLS), dtype=np.int8)
    obs_tensor = torch.as_tensor(boards, dtype=torch.float32)

    with torch.no_grad():
        dist = model.policy.get_distribution(obs_tensor).distribution
        actual = module(obs_tensor)
    torch.testing.assert_close(torch.softmax(actual, dim=-1), dist.probs, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.log_softmax(actual, dim=-1), dist.logits, atol=1e-5, rtol=1e-5)


def test_onnx_agent_swaps_perspective_and_masks_illegal_columns():
    session = _FakeSession(lambda _obs: [0.1, 9.0, 2.0, 5.0, 0.2, 0.3, 0.4])
    agent = onnx_agent("unused.onnx", session=session)

    board = empty_board()
    board[ROWS - 1, 3] = 2  # player 2 stone

    # Column 1 has highest logit (9.0) -> chosen when legal.
    assert agent(board, 1, [0, 1, 2, 3, 4, 5, 6]) == 1
    np.testing.assert_array_equal(session.seen_inputs[-1][0], board.astype(np.float32))

    # When column 1 is full, next-best legal column (3, logit 5.0) is picked.
    # Also verify player 2's observation is perspective-swapped.
    assert agent(board, 2, [0, 2, 3, 4, 5, 6]) == 3
    np.testing.assert_array_equal(
        session.seen_inputs[-1][0], swap_perspective(board).astype(np.float32)
    )


@pytest.mark.parametrize(
    "output",
    [
        [],
        [np.zeros(2)],
        [np.zeros(COLS)],
        [np.zeros((2, COLS))],
        [np.zeros((1, COLS + 1))],
        [np.zeros((1, COLS), dtype=np.int32)],
        [np.full((1, COLS), np.nan)],
        [np.full((1, COLS), np.inf)],
        [np.ones((1, COLS))] * 2,
    ],
)
def test_invalid_onnx_is_never_graded(tmp_path, monkeypatch, output):
    from pefforza.agent.evaluate import main as evaluate

    model = tmp_path / "model.onnx"
    model.touch()
    session = _FakeSession(None)
    session.run = lambda *_: output
    monkeypatch.setitem(
        __import__("sys").modules,
        "onnxruntime",
        SimpleNamespace(InferenceSession=lambda *a, **k: session),
    )
    with pytest.raises(ModelUnavailableError, match="ONNX"):
        build_opponent("neural", model_path=model, strict=True)(empty_board(), 1, [2, 4])
    assert evaluate(["--model", str(model), "--difficulty", "neural", "--oracle"]) == 2
    changes = []
    casual = build_opponent("neural", model_path=model, on_fallback=changes.append)
    for _ in range(2):
        assert casual(empty_board(), 1, list(range(COLS))) == 3
    assert changes == ["medium"]


def test_real_onnx_export_parity(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    model = make_model(seed=0, **TINY)
    checkpoint = tmp_path / "tiny.zip"
    model.save(str(checkpoint))
    session = ort.InferenceSession(str(export_onnx(checkpoint)), providers=["CPUExecutionProvider"])
    boards = np.random.default_rng(42).integers(0, 3, size=(4, ROWS, COLS)).astype(np.float32)
    expected = build_policy_logits_module(model)(torch.from_numpy(boards)).detach().numpy()
    (actual,) = session.run(None, {INPUT_NAME: boards})
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-6)
    assert onnx_agent("unused", session=session)(boards[0], 1, [1, 4]) == max(
        [1, 4], key=lambda c: expected[0, c]
    )


def test_onnx_agent_loads_via_onnxruntime(monkeypatch):

    # Exercise the lazy onnxruntime import path with a stubbed module.
    created: list[tuple[str, list[str]]] = []

    class _StubOrt:
        @staticmethod
        def InferenceSession(path, providers):
            created.append((path, providers))
            return _FakeSession(lambda _obs: [0, 0, 0, 10, 0, 0, 0])

    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", _StubOrt)
    agent = onnx_agent(Path("policy.onnx"))
    assert agent(empty_board(), 1, list(range(COLS))) == 3
    assert created == [("policy.onnx", ["CPUExecutionProvider"])]


def test_build_opponent_routes_onnx_paths_and_respects_strict(tmp_path, monkeypatch):
    missing = tmp_path / "missing.onnx"
    with pytest.raises(ModelUnavailableError):
        build_opponent("neural", model_path=missing, strict=True)
    # Non-strict falls back to heuristic cleanly.
    fallback = build_opponent("neural", model_path=missing, strict=False)
    assert fallback(empty_board(), 1, list(range(COLS))) == 3

    onnx_file = tmp_path / "policy.onnx"
    onnx_file.write_bytes(b"fake-onnx")

    # Failure to load ONNX (e.g. onnxruntime missing or corrupt file) obeys strict.
    import pefforza.agent.onnx_export as onnx_mod

    def fail_load(_path):
        raise RuntimeError("ort unavailable")

    monkeypatch.setattr(onnx_mod, "onnx_agent", fail_load)
    with pytest.raises(ModelUnavailableError, match="ONNX"):
        build_opponent("neural", model_path=onnx_file, strict=True)
    assert build_opponent("neural", model_path=onnx_file, strict=False)(
        empty_board(), 1, list(range(COLS))
    ) in range(COLS)

    # Successful ONNX load returns the ONNX agent directly.
    monkeypatch.setattr(onnx_mod, "onnx_agent", lambda _path: lambda _b, _id, _v: 5)
    agent = build_opponent("neural", model_path=onnx_file, strict=True)
    assert agent(empty_board(), 1, list(range(COLS))) == 5


def test_export_onnx_and_cli(tmp_path, monkeypatch, capsys):
    model = make_model(seed=0, **TINY)
    ckpt = tmp_path / "tiny.zip"
    model.save(str(ckpt))

    calls: list[dict[str, object]] = []

    def fake_export(module, args, f, **kwargs):
        # Verify the wrapped module actually runs on the dummy input tensor.
        out = module(*args)
        assert out.shape == (1, COLS)
        calls.append({"path": f, "kwargs": kwargs})
        Path(f).write_bytes(b"ONNX")

    monkeypatch.setattr(torch.onnx, "export", fake_export)
    exported = export_onnx(ckpt, opset_version=17)
    assert exported == ckpt.with_suffix(".onnx")
    assert exported.is_file()
    assert calls[-1]["kwargs"]["opset_version"] == 17  # type: ignore[index]

    # Exercise fallback when older PyTorch rejects `dynamo=False`.
    def legacy_export(module, args, f, **kwargs):
        if "dynamo" in kwargs:
            raise TypeError("unexpected keyword argument 'dynamo'")
        Path(f).write_bytes(b"ONNX-LEGACY")

    monkeypatch.setattr(torch.onnx, "export", legacy_export)
    cli_out = tmp_path / "out.onnx"
    assert main(["--model", str(ckpt), "--out", str(cli_out), "--opset", "16"]) == 0
    assert cli_out.read_bytes() == b"ONNX-LEGACY"
    assert "Exported ONNX model" in capsys.readouterr().out
