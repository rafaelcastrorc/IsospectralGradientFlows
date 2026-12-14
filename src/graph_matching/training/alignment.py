"""Training and continuation for the structure-only neural baselines."""

import numpy as np
import torch as t
from torch.nn import functional as F

from graph_matching.models.alignment import (
    backbone,
    ds,
    inputs,
    load,
    pair,
    sim,
    tags,
    types,
)


def train_network(name, groups, dest, *, source, device, steps, learning_rate, seed):
    """Fit to source graphs. Supervision comes from fresh random relabelings."""
    k = backbone(name)
    models = load(name, source, device) if source else None
    rng = np.random.default_rng(20261214 + seed)
    t.manual_seed(501 + seed)
    history = []
    allg = []
    for group in groups:
        raw = t.tensor(np.stack(group), device=device, dtype=t.float)
        a, x = inputs(raw)
        allg.append(
            [raw, a, x, x.new_zeros((*x.shape[:2], 3)), x.new_zeros((*x.shape[:2], 3))]
        )
    wt = np.array([len(z[0]) for z in allg])
    wt = wt / wt.sum()

    for link in range(10 if k == "chfgnn" else 1):
        net = models[link].train() if models else types[k]().to(device)
        opt = t.optim.Adam(
            net.parameters(),
            lr=learning_rate,
            weight_decay=0.0005 if k == "tgae" else 0,
        )

        for it in range(steps):
            z = allg[rng.choice(len(wt), p=wt)]
            ii = t.randint(len(z[0]), (16,), device=device)
            raw, a, x, tag, tag_b = [v[ii] for v in z]
            if k == "tgae":
                h = net(a, x)
                y = raw + t.eye(a.size(1), device=device)
                frac = y.mean((1, 2), True).clamp(0.001, 0.999)
                loss = F.binary_cross_entropy_with_logits(
                    h @ h.mT, y, pos_weight=(1 - frac) / frac
                )
            else:
                b, y, q, p = pair(a, x)
                if k == "chfgnn":
                    tag2 = tag_b.gather(1, q[..., None].expand_as(tag))
                    s = sim(net(a, x, tag), net(b, y, tag2))
                else:
                    s = net(a, x, b, y)
                if k == "pcagm":
                    loss = -ds(s).clamp_min(1e-20).log().gather(2, p[..., None]).mean()
                else:
                    loss = 0.5 * (F.cross_entropy(s.mT, p) + F.cross_entropy(s, q))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            history.append((link, it + 1, loss.item()))
        if not t.isfinite(loss):
            raise FloatingPointError(k)
        t.save(
            net.state_dict(),
            dest / (f"link_{link + 1}.pt" if k == "chfgnn" else "best.pt"),
        )
        if k == "chfgnn":
            with t.no_grad():
                for z in allg:

                    def embed(h):
                        return t.cat(
                            [
                                net(*batch)
                                for batch in zip(
                                    z[1].split(64), z[2].split(64), h.split(64)
                                )
                            ]
                        )

                    z[-2], z[-1] = tags(sim(embed(z[-2]), embed(z[-1])), z[1], z[1])
    return history


def _train_specialists(source, dest, pairs, *, steps, learning_rate, seed, device):
    """Fine-tune all five third paths, keeping the parent, decoder and repair rules frozen."""
    from graph_matching.data.alignment import adjacency
    from graph_matching.models.adaptive import AdaptiveProximalCoset
    from graph_matching.models.adaptive.trajectory import frames_for, normalize

    model = AdaptiveProximalCoset(source / "best.pt", device=device)
    rng = np.random.default_rng(seed)
    history = []
    if not pairs:
        raise ValueError("Provide at least one training pair")
    for i, proposal in enumerate(model.proposals.specialists):
        specialist = proposal.specialist.train().requires_grad_(True)
        optimizer = t.optim.AdamW(
            specialist.parameters(), lr=learning_rate, weight_decay=1e-5
        )
        for step in range(steps):
            pair = pairs[rng.integers(len(pairs))]
            a, b = adjacency(pair["A_raw"]), adjacency(pair["B_raw"])
            if a.shape != b.shape:
                raise ValueError("Training graphs must have equal sizes")
            p = np.asarray(pair["P"])
            if (
                p.shape != a.shape
                or not np.array_equal(p, np.eye(len(a))[p.argmax(1)])
                or not np.all(p.sum(0) == 1)
            ):
                raise ValueError("P must be a permutation matrix")
            target = t.tensor(p.argmax(1), device=device)
            frame = frames_for([dict(A=normalize(a), B=normalize(b))], device)
            path = specialist(frame)
            scores = t.stack(path)[:, 0, t.arange(len(a), device=device), target]
            importance = t.arange(1, len(path) + 1, device=device, dtype=scores.dtype)
            loss = (
                -(scores.clamp_min(1e-12).log().mean(1) * importance).sum()
                / importance.sum()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            t.nn.utils.clip_grad_norm_(
                specialist.parameters(), 5.0, error_if_nonfinite=True
            )
            optimizer.step()
            history.append((i, step + 1, float(loss.detach())))
        record = model.state[f"outputs/specialist_{i}/best.pt"]
        record["model"] = specialist.cpu().state_dict()
        record["step"] += steps
    t.save(model.state, dest / "best.pt")
    return history


def checkpoint_folder(root, dataset, name, round_number=1):
    """Both settings use one frozen adaptive model. Other encoders have separate fits."""
    from pathlib import Path

    from graph_matching.data.datasets import FrozenDataset
    from graph_matching.models.adaptive import NAME

    key = FrozenDataset.REFERENCE if name == NAME else FrozenDataset(dataset)
    return Path(root) / key / backbone(name) / f"round_{round_number}"


def check_checkpoint(folder, name):
    import hashlib
    import json
    from pathlib import Path

    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    key = backbone(name)
    files = {f"link_{j + 1}.pt" for j in range(10)} if key == "chfgnn" else {"best.pt"}
    if meta["model"] != key or set(meta["sha256"]) != files:
        raise ValueError(f"Wrong checkpoint for {name}")
    for filename, expected in meta["sha256"].items():
        if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed checkpoint {folder / filename}")
    return folder


def train_alignment(
    name,
    training_cases,
    output,
    *,
    source=None,
    device="cpu",
    steps=100,
    learning_rate=1e-4,
    seed=0,
):
    """Train on an explicit training split. A source folder continues a previous fit.

    Steps are per link for Chained FGNN and per seed for the adaptive specialist.
    The structural encoders train on fresh relabelings of training source graphs.
    The adaptive specialist uses the supplied observed targets and planted permutations.
    """
    import hashlib
    import json
    import tempfile
    from collections import defaultdict
    from pathlib import Path

    from graph_matching.data.alignment import adjacency
    from graph_matching.models.adaptive import NAME

    key = backbone(name)
    if key != NAME and key not in types:
        raise ValueError(f"No trainable alignment model {name}")
    if steps < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Invalid training schedule")
    if source is not None:
        source = check_checkpoint(source, name)
    if key == NAME and source is None:
        raise ValueError("The specialist needs a pretrained adaptive checkpoint.")
    pairs = list(training_cases)
    if not pairs:
        raise ValueError("Empty training split")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a fresh output folder to preserve {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=output.parent, suffix=".partial") as tmp,
        t.random.fork_rng(),
    ):
        dest = Path(tmp) / "round"
        dest.mkdir()
        kw = dict(steps=steps, learning_rate=learning_rate, seed=seed, device=device)
        if key == NAME:
            history = _train_specialists(source, dest, pairs, **kw)
        else:
            groups = defaultdict(list)
            for row in pairs:
                a = adjacency(row["A_raw"])
                groups[len(a)].append(a)
            history = train_network(
                name, list(groups.values()), dest, source=source, **kw
            )
        kw["device"] = str(device)
        sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        meta = dict(
            model=key,
            training=kw,
            examples=len(pairs),
            parent=sha(source / "manifest.json") if source else None,
            sha256={f.name: sha(f) for f in dest.glob("*.pt")},
        )
        (dest / "manifest.json").write_text(json.dumps(meta, indent=2))
        (dest / "loss.csv").write_text(
            "component,step,loss\n"
            + "".join(f"{k},{j},{loss}\n" for k, j, loss in history)
        )
        check_checkpoint(dest, name)
        dest.rename(output)
    return output
