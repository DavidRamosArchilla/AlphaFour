"""Python-side tests: record layouts, encoding parity with Rust, replay buffer, models, trainer."""

import numpy as np
import pytest
import torch

from alphafour import _engine
from alphafour import bitboard as bb
from alphafour.encoding import encode
from alphafour.models import PRESETS, build_model
from alphafour.records import SAMPLE_DTYPE, as_games, as_samples, check_layout

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def random_boards(n, seed=0, max_ply=30):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        b = _engine.Board()
        for _ in range(int(rng.integers(0, max_ply))):
            c = int(rng.choice(b.legal_moves()))
            if b.is_winning_move(c):
                break
            b.play(c)
        out.append((b.pos, b.mask))
    return np.array(out, dtype=np.int64)


def test_record_layout():
    check_layout()


def test_encode_matches_rust():
    boards = random_boards(500)
    ref = _engine.encode_planes(boards)
    got = encode(torch.from_numpy(boards).to(DEV)).cpu().numpy()
    np.testing.assert_array_equal(ref, got)


def test_canonical_matches_rust():
    boards = random_boards(300, seed=1)
    cpos, cmask, key, mir = bb.canonical(boards[:, 0], boards[:, 1])
    for i, (p, m) in enumerate(boards):
        b = _engine.Board.from_parts(int(p), int(m))
        cb, mirrored = b.canonical()
        assert int(key[i]) == b.canonical_key()
        assert bool(mir[i]) == mirrored
        assert int(cpos[i]) == cb.pos and int(cmask[i]) == cb.mask


def test_selfplay_records_and_outcome_signs():
    eng = _engine.SelfPlayEngine({"full_visits": 32, "fast_visits": 8}, games_per_group=64, n_groups=2, n_threads=2, seed=3)
    out = [np.zeros((64, 2), np.int64) for _ in range(2)]
    res = [None, None]
    for _ in range(300):
        for g in range(2):
            n = eng.step(g, res[g], 0, out[g])
            res[g] = _engine.fake_eval(out[g][:n])
    s_raw, g_raw = eng.drain()
    s, g = as_samples(s_raw), as_games(g_raw)
    assert len(s) > 0 and len(g) > 0
    games = {int(x["game_seq"]): x for x in g}
    for x in s[:500]:
        gm = games.get(int(x["game_seq"]))
        if gm is None:
            continue
        expect = gm["result"] if x["ply"] % 2 == 0 else -gm["result"]
        assert x["outcome"] == expect


@pytest.mark.parametrize("name", list(PRESETS))
def test_models_forward(name):
    if name.endswith("_l") or name.endswith("_xl"):
        pytest.skip("large")
    m = build_model(name)
    x = encode(torch.from_numpy(random_boards(8)))
    out = m(x)
    assert out["policy"].shape == (8, 7) and out["wdl"].shape == (8, 3) and out["ml"].shape == (8,)
    legal = x[:, 2].sum(1) > 0
    assert (out["policy"][~legal] < -1e3).all()


def test_transformer_sdpa_matches_manual():
    m = build_model("transformer_xs").eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05)
    x = encode(torch.from_numpy(random_boards(16, seed=5)))
    with torch.no_grad():
        a = m(x)["wdl"]
        m.set_sdpa(False)
        b = m(x)["wdl"]
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_replay_and_trainer_overfit():
    from alphafour.config import load_config
    from alphafour.replay import ReplayBuffer
    from alphafour.train import Trainer

    cfg = load_config(None, {"train": {"compile": False, "warmup_steps": 0, "lr": 3e-3}})
    eng = _engine.SelfPlayEngine({"full_visits": 32, "fast_visits": 8, "p_full": 1.0}, games_per_group=32, n_groups=2, n_threads=2, seed=4)
    out = [np.zeros((32, 2), np.int64) for _ in range(2)]
    res = [None, None]
    for _ in range(200):
        for g in range(2):
            n = eng.step(g, res[g], 0, out[g])
            res[g] = _engine.fake_eval(out[g][:n])
    s_raw, _ = eng.drain()
    s = as_samples(s_raw)
    rb = ReplayBuffer(10000, DEV, dedup=True)
    used = rb.add(s)
    assert used > 0 and 0 < rb.size <= used
    rb2 = ReplayBuffer(10000, DEV, dedup=False)
    rb2.add(s)
    assert rb2.size == used
    batch = rb.sample(64)
    assert torch.allclose(batch["pi"].sum(1), torch.ones(64, device=batch["pi"].device), atol=1e-2)
    tr = Trainer(build_model("resnet_xs"), cfg.train, DEV)
    fixed = rb.sample(64)
    first = None
    for _ in range(150):
        parts = tr.train_step(fixed)
        if first is None:
            first = float(parts["loss"])
    assert float(parts["loss"]) < first
