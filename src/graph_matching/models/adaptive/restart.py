import numpy as np


def route(a, b, p):
    n = len(a)
    if n < 64 or n > 256:
        return 0
    deg = a.sum(1)
    total = int(deg.sum())
    if total != int(b.sum()):
        return 0
    d = total / n
    e = int(np.count_nonzero(a != b[p][:, p]) // 2)
    if 4 <= d <= 6 and deg.min() == deg.max() and e > 0.225 * total:
        # Short cycles individualize a sparse graph unless they are pervasive.
        x = a.astype("f")
        common = x @ x
        tri = (common * x).sum() / 6
        np.fill_diagonal(common, 0)
        squares = (common * (common - 1)).sum() / 8
        if 0 < tri + squares < 0.85 * n:
            return 1
    density = d / (n - 1)
    if 0.22 <= density <= 0.78 and e > 0.44 * total * (1.0 - density):
        return 2
    return 0


def sparse(a, b, p, init=False):
    from .cycles import apply, complete, decode, err, load, roots

    a, b = np.ascontiguousarray(a, "f"), np.ascontiguousarray(b, "f")
    w = load("cycle7341_1100.pt")
    if init:
        w = np.tile(
            np.array([1.0, 0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], "f"), (18, 1)
        )
    extended = np.concatenate([w[:12], np.tile(w[9:14], (3, 1)), w[12:]])
    n = len(a)
    best = p
    be = err(a, b, p)
    m = int(a.sum() // 2)
    bank = roots(a, b, p)
    top = max(600, min(1056, int(148000 / n)))
    count = 0
    for group in [bank[:96], bank[96:320], bank[320:top]]:
        keep = []
        for val, s, t in group:
            u, v, out = apply(a, b, s, t, w, 8)
            count += 1
            conc = float(np.square(out).sum()) / len(u)
            keep.append((conc, s, t))
        for conc, s, t in sorted(keep, key=lambda item: -item[0])[
            : min(36, max(16, len(keep) // 6))
        ]:
            q = decode(a, b, s, t, extended)
            ee = err(a, b, q)
            if 0.42 * m < ee < 0.82 * m:
                q, ee = complete(a, b, q, w)
            if ee < be:
                best, be = q, ee
                if be <= 0.42 * m:
                    break
        if be <= 0.42 * m:
            break
    return best, be, count


def refine(a, b, p, init=False):
    code = route(a, b, p)
    if not code:
        return p, 0, 0
    if code == 1:
        q, e, c = sparse(a, b, p, init)
    else:
        from .rooted import infer

        q, e, c = infer(a, b, p, path="init" if init else "seed7401_600.pt", cap=48)
    if not np.array_equal(np.sort(q), np.arange(len(a))):
        raise ArithmeticError("Not a permutation")
    if not np.array_equal(q, p):
        if np.count_nonzero(a != b[q][:, q]) >= np.count_nonzero(a != b[p][:, p]):
            raise ArithmeticError("No improvement")
    return q, code, c
