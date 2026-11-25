# ============================================================================================
# AlphaFour "perfect" agent: exact play from an opening book + a native solver process, with the
# AlphaZero agent above as tie-breaker and fallback. Appended to the AlphaZero agent by
# `python -m alphafour.deploy.build_kaggle perfect ...`.
# ============================================================================================
import hashlib
import os
import subprocess
import tempfile

BIN_B64 = "__BIN_B64__"
BOOK_B64 = "__BOOK_B64__"

_az_agent = agent  # noqa: F821  (defined above)
_PROC = None
_BOOK = None


def _popcount(x):
    return bin(x).count("1")


def _load_book():
    global _BOOK
    if _BOOK is None:
        if not BOOK_B64:
            _BOOK = False
        else:
            raw = zlib.decompress(base64.b64decode(BOOK_B64))
            max_ply = int.from_bytes(raw[8:12], "little")
            n = int.from_bytes(raw[12:20], "little")
            keys = np.frombuffer(raw, dtype="<u8", count=n, offset=20)
            scores = np.frombuffer(raw, dtype=np.int8, count=n, offset=20 + 8 * n)
            _BOOK = (keys, scores, max_ply, raw)
    return _BOOK


def _book_score(pos, mask):
    bk = _load_book()
    if not bk or _popcount(mask) > bk[2]:
        return None
    k = pos + mask
    ck = min(k, mirror(k))
    i = int(np.searchsorted(bk[0], np.uint64(ck)))
    if i < len(bk[0]) and int(bk[0][i]) == ck:
        return int(bk[1][i])
    return None


def _proc():
    global _PROC
    if _PROC is None and BIN_B64:
        try:
            data = zlib.decompress(base64.b64decode(BIN_B64))
            d = tempfile.gettempdir()
            path = os.path.join(d, "af-kaggle-" + hashlib.md5(data).hexdigest()[:10])
            if not os.path.exists(path):
                with open(path + ".tmp", "wb") as f:
                    f.write(data)
                os.chmod(path + ".tmp", 0o755)
                os.replace(path + ".tmp", path)
            args = [path]
            bk = _load_book()
            if bk:
                bp = os.path.join(d, "af-book-" + hashlib.md5(bk[3]).hexdigest()[:10] + ".af4b")
                if not os.path.exists(bp):
                    with open(bp, "wb") as f:
                        f.write(bk[3])
                args.append(bp)
            _PROC = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        except Exception:
            _PROC = False
    return _PROC


def _native(pos, mask, budget_ms):
    p = _proc()
    if not p:
        return None
    try:
        p.stdin.write(f"{pos} {mask} {int(budget_ms)}\n")
        p.stdin.flush()
        parts = [int(x) for x in p.stdout.readline().split()]
        return parts[:7], bool(parts[7])
    except Exception:
        return None


def _values(pos, mask, budget_ms):
    """Weak values (+1/0/-1) of each column for the side to move; None = unknown/illegal."""
    vals = [None] * 7
    legal = [c for c in range(7) if not mask & TOPMASK[c]]
    wc = wincells(pos, mask) & possible(mask)
    for c in legal:
        if wc & COLMASK[c]:
            vals[c] = 1
            continue
        np_, nm = pos ^ mask, mask | (mask + (1 << (c * H1)))
        if _popcount(nm) == 42:
            vals[c] = 0
            continue
        s = _book_score(np_, nm)
        if s is not None:
            vals[c] = -(1 if s > 0 else -1 if s < 0 else 0)
    if all(vals[c] is not None for c in legal):
        return vals, legal, True
    nv = _native(pos, mask, budget_ms)
    if nv is not None:
        nat, _ = nv
        for c in legal:
            if vals[c] is None and nat[c] > -8:
                vals[c] = nat[c]
    return vals, legal, all(vals[c] is not None for c in legal)


def _prior_pick(pos, mask, cands):
    pol, _ = evaluate([(pos, mask)])[0]  # noqa: F821
    return max(cands, key=lambda c: pol[c])


def agent(observation, configuration):  # noqa: F811
    t0 = time.time()
    pos, mask = board_from_obs(observation)  # noqa: F821
    act = float(getattr(configuration, "actTimeout", 2) or 2)
    over = float(getattr(observation, "remainingOverageTime", 0) or 0)
    budget = max(0.3, act - 0.6) + min(max(0.0, over - 8.0) * 0.5, 20.0)
    vals, legal, complete = _values(pos, mask, 1000 * budget)
    known = {c: vals[c] for c in legal if vals[c] is not None}
    if complete:
        best = max(known.values())
        cands = [c for c in legal if vals[c] == best]
        if best < 0:
            return int(_az_agent(observation, configuration))  # lost: maximise practical chances
        return int(cands[0] if len(cands) == 1 else _prior_pick(pos, mask, cands))
    wins = [c for c, v in known.items() if v == 1]
    if wins:
        return int(_prior_pick(pos, mask, wins))
    col = int(_az_agent(observation, configuration))
    if known.get(col) == -1:
        safe = [c for c, v in known.items() if v >= 0] or [c for c in legal if c not in known]
        if safe:
            col = int(_prior_pick(pos, mask, safe))
    return col
