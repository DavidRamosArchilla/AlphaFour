"""Deployment tests: Kaggle agent board logic vs the Rust engine, numpy/ONNX parity, legal moves."""

import importlib.util
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from alphafour import _engine
from alphafour.models import build_model, resolve

ROOT = Path(__file__).resolve().parents[1]


def _template_module():
    """Load the Kaggle template's pure-Python helpers without weights."""
    src = (ROOT / "python/alphafour/deploy/kaggle_az_template.py").read_text()
    src = src.replace('"""__ARCH_JSON__"""', '"""{}"""').replace('"""__SETTINGS_JSON__"""', '"""{}"""')
    src = src.split("try:  # load the network at import time")[0]
    mod = types.ModuleType("kt")
    exec(compile(src, "kaggle_template", "exec"), mod.__dict__)
    return mod


def random_boards(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        b = _engine.Board()
        for _ in range(int(rng.integers(0, 35))):
            c = int(rng.choice(b.legal_moves()))
            if b.is_winning_move(c):
                break
            b.play(c)
        if not b.is_terminal():
            out.append(b)
    return out


def test_template_bitboard_matches_engine():
    kt = _template_module()
    for b in random_boards(400):
        pos, mask = b.pos, b.mask
        assert bool(kt.possible(mask) & kt.wincells(pos, mask)) == b.can_win_next()
        if not b.can_win_next():
            assert sorted(kt.cols_of(kt.non_losing(pos, mask))) == sorted(b.non_losing_moves())
        assert kt.mirror(pos + mask) == b.mirror().key()
        planes = kt.encode([(pos, mask)])
        ref = _engine.encode_planes(np.array([[pos, mask]], dtype=np.int64))
        np.testing.assert_array_equal(planes, ref)


def test_board_from_observation():
    kt = _template_module()
    b = _engine.Board("4453")  # X: 4, 5 ; O: 4, 3  (1-based columns)
    grid = [0] * 42
    for r in range(6):
        for c in range(7):
            v = b.cell(r, c)  # +1 side to move (first player here), -1 opponent
            if v:
                grid[(5 - r) * 7 + c] = 1 if v == 1 else 2
    obs = types.SimpleNamespace(board=grid, mark=1)
    pos, mask = kt.board_from_obs(obs)
    assert (pos, mask) == (b.pos, b.mask)


def test_numpy_and_onnx_parity(tmp_path):
    pytest.importorskip("onnxruntime")
    from alphafour.export import export_numpy, export_onnx

    for name in ["resnet_xs", "transformer_xs", "hybrid_s"]:
        m = build_model(name).eval()
        for p in m.parameters():
            if p.abs().sum() == 0:
                torch.nn.init.normal_(p, std=0.05)
        assert export_onnx(m, tmp_path / f"{name}.onnx") < 1e-4
        assert export_numpy(m, resolve(name), tmp_path / f"{name}.npz") < 1e-4


def test_kaggle_agent_plays_legal_moves(tmp_path):
    from alphafour.deploy.build_kaggle import build_az, load_agent
    from alphafour.rundir import atomic_torch_save

    m = build_model("resnet_xs").eval()
    mp = tmp_path / "m.pt"
    atomic_torch_save({"version": 0, "state_dict": m.state_dict(), "meta": {"model": resolve("resnet_xs")}}, mp)
    out = build_az(str(mp), str(tmp_path / "agent.py"), move_seconds=0.05)
    agent = load_agent(str(out))
    cfg = types.SimpleNamespace(actTimeout=2)
    for b in random_boards(20, seed=3):
        grid = [0] * 42
        me = 1 if b.side_to_move_is_first() else 2
        for r in range(6):
            for c in range(7):
                v = b.cell(r, c)
                if v:
                    grid[(5 - r) * 7 + c] = me if v == 1 else 3 - me
        col = agent.agent(types.SimpleNamespace(board=grid, mark=me, remainingOverageTime=60), cfg)
        assert b.can_play(col)
        if b.can_win_next():
            assert b.is_winning_move(col)
