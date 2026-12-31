"""Recover which nm000113 epochs followed the same cue. The release has no trial order (documentation/phase2/datasets.md).

One cue has four repetitions, one every 2.8 to 3.2 s, and an epoch is 3.105 s long. So most consecutive epochs share raw
samples, and the others have a short gap between them.

    uv run python -m src.preprocessing.cue_groups     # writes results/phase2/bcic_cue_groups.csv and the checks
"""

from pathlib import Path

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/nm000113"
SPLITS = ("train", "validation", "test")
T = 795


def read_epochs(subject):
    """Raw microvolts (400, 64, 795), a table with run, official_split, word and step (EDF resolution), channel names."""
    X, rows = [], []
    for run, split in enumerate(SPLITS):
        base = RAW / f"sub-{subject:02d}/eeg/sub-{subject:02d}_task-imaginedSpeech_run-{run:02d}"
        raw = mne.io.read_raw_edf(f"{base}_eeg.edf", preload=True, verbose="error")
        ev = pd.read_csv(f"{base}_events.tsv", sep="\t", encoding="utf-8-sig")
        d = raw.get_data() * 1e6
        step = np.diff(np.unique(d[0])).min()
        X.append(np.stack([d[:, o : o + T] for o in ev["sample"]]))
        rows += [dict(run=run, official_split=split, word=w, step=step) for w in ev.trial_type]
    return np.concatenate(X), pd.DataFrame(rows), raw.ch_names


def exact_matches(X, step):
    """For each epoch j, the best place (i, lag) where all 64 channels of its first sample occur in another epoch.

    Returns a table: j, i, lag, err (largest channel difference in EDF steps), and next_uv, the largest channel
    difference in microvolts of the best place in any third epoch.
    """
    A = X.transpose(0, 2, 1)
    rows = []
    for j in range(len(A)):
        c = np.abs(A[:, :, 0] - A[j, 0, 0])
        c[j] = np.inf
        near = np.argwhere(c < 60)
        if len(near) == 0:  # nothing within 60 uV on the first channel
            rows.append((j, -1, 0, np.inf, np.inf, np.nan))
            continue
        d = np.abs(A[near[:, 0], near[:, 1]] - A[j, 0]).max(1)
        k = np.argsort(d)
        i, lag = near[k[0]]
        other = d[k][near[k, 0] != i]
        overlap = np.abs(A[i, lag:] - A[j, : T - lag]).max()
        rows.append((j, i, lag, d[k[0]], overlap / (step[i] + step[j]), other[0] if len(other) else np.nan))
    return pd.DataFrame(rows, columns=["j", "i", "lag", "head_uv", "err", "next_uv"])


EDGE = 4  # samples in the mean at each edge of a gap: about one period of the 60 Hz mains
GAP = 25  # samples; 3.2 s, the longest period in the protocol, minus the 3.105 s epoch
STRONG = 1000  # squared Mahalanobis distance; results/phase2/bcic_cue_groups_validation.csv has true and false distances
REPS = 4  # repetitions after one cue


def edge_distance(X, i, stop, j):
    """Squared Mahalanobis distance between the raw level of the 64 channels before ``stop`` in epochs i and at the
    start of epochs j. The covariance is that of changes across half the longest gap inside all epochs."""
    c = np.cumsum(np.pad(X, ((0, 0), (0, 0), (1, 0))), -1)
    mean = (c[..., EDGE:] - c[..., :-EDGE]) / EDGE
    step = EDGE + GAP // 2
    D = (mean[..., step:] - mean[..., :-step])[..., ::16].transpose(0, 2, 1).reshape(-1, X.shape[1])
    D = D[(np.abs(D) < 8 * np.median(np.abs(D), 0)).all(1)]
    P = np.linalg.inv(np.cov(D.T) + 0.05 * np.eye(X.shape[1]))
    d = mean[i, :, np.asarray(stop) - EDGE][:, None] - mean[j, :, 0][None]
    return np.einsum("ijk,kl,ijl->ij", d, P, d)


def assemble(n, exact, d, word):
    """Join epochs into chains of at most four of one word: exact links first, then the smallest edge distance first.

    d: (n, n) edge distance from the end of i to the start of j. Returns {i: j} and, for each inferred link, the smallest
    distance of any other partner that the exact links allow for i or j.
    """
    after, chain = dict(exact), {e: [e] for e in range(n)}

    def join(i, j):
        whole = chain[i] + chain[j]
        for e in whole:
            chain[e] = whole

    for i, j in exact:
        join(i, j)
    size = np.array([len(chain[e]) for e in range(n)])
    first = np.array([chain[e][0] for e in range(n)])
    allowed = (word[:, None] == word[None]) & (size[:, None] + size[None] <= REPS) & (first[:, None] != first[None])
    allowed[list(after)] = False
    allowed[:, list(after.values())] = False
    d = np.where(allowed, d, np.inf)
    runner_up = {}
    for k in np.argsort(d, axis=None)[: allowed.sum()]:
        i, j = divmod(int(k), n)
        if chain[i][-1] == i and chain[j][0] == j and chain[i] is not chain[j] and len(chain[i] + chain[j]) <= REPS:
            others = np.concatenate([np.delete(d[i], j), np.delete(d[:, j], i)])
            runner_up[i, j] = others.min()
            after[i] = j
            join(i, j)
    return after, runner_up, chain, d


def link(n, exact, d0, word):
    """Two passes: accept the inferred links that have a clear winner, then assemble again among what remains.

    Returns after, runner_up (first pass for the clear links, second pass for the others), chain, distances, clear links.
    """
    after, runner_up, _, d = assemble(n, exact, d0, word)
    clear = [(i, j) for (i, j), second in runner_up.items() if d[i, j] < STRONG and second >= 2 * d[i, j]]
    after, rest, chain, d = assemble(n, exact + clear, d0, word)
    return after, rest | {k: runner_up[k] for k in clear}, chain, d, clear


def groups(n, chain, d, runner_up, clear, word):
    """Safe cue group number of each epoch. Every partner that could replace a doubtful link joins the same group."""
    parent = {id(chain[e]): id(chain[e]) for e in range(n)}

    def root(e):
        r = id(chain[e])
        while parent[r] != r:
            r = parent[r]
        return r

    for i, j in runner_up.keys() - set(clear):
        limit = max(2 * d[i, j], 2 * STRONG)
        for e in (*np.flatnonzero(d[i] <= limit), *np.flatnonzero(d[:, j] <= limit)):
            parent[root(e)] = root(i)
    for w in np.unique(word):  # the missing part of an unfinished chain is in another unfinished chain of the word
        open_ = [e for e in range(n) if word[e] == w and len(chain[e]) < REPS]
        for e in open_:
            parent[root(e)] = root(open_[0])
    names = {}
    return np.array([names.setdefault(root(e), len(names)) for e in range(n)])


def solve(X, t):
    """One row for each epoch: chain, position, how it is linked to the epoch before it, and the safe cue group."""
    n, word = len(X), t.word.to_numpy()
    m = exact_matches(X, t.step.to_numpy())
    m = m[m.err <= 1.01]
    exact = list(zip(m.i.tolist(), m.j.tolist()))
    everyone = np.arange(n)
    d0 = edge_distance(X, everyone, np.full(n, T), everyone)
    after, runner_up, chain, d, clear = link(n, exact, d0, word)
    group = groups(n, chain, d, runner_up, clear, word)
    lag = {j: g for j, g in zip(m.j, m.lag)}
    before = {j: i for i, j in after.items()}
    number, rows = {}, []
    for e in range(n):
        i = before.get(e)
        inferred = i is not None and e not in lag
        rows.append(
            dict(epoch=e, run=t.run[e], official_split=t.official_split[e], word=word[e],
                 chain=number.setdefault(id(chain[e]), len(number)), position=chain[e].index(e),
                 chain_length=len(chain[e]), previous_epoch=i, evidence="first" if i is None else
                 "inferred" if inferred else "exact", shared_samples=0 if e not in lag else T - lag[e],
                 edge_distance=round(d0[i, e], 1) if inferred else np.nan,
                 runner_up=round(runner_up[i, e], 1) if inferred else np.nan,
                 confidence="" if i is None else "certain" if not inferred else
                 "high" if (i, e) in clear else "low", cue_group=group[e])
        )  # fmt: skip
    out = pd.DataFrame(rows).astype({"previous_epoch": "Int64"})
    out["merged"] = out.groupby("cue_group").chain.transform("nunique") > 1
    # rep: place in the chain; in a merged group, chains follow each other, so rep does not repeat
    out["rep"] = out.sort_values(["cue_group", "chain", "position"]).groupby("cue_group").cumcount()
    return out, m


def validate(X, t, m, found, seed=0):
    """Hide all exact links: cut the first epoch of each 1 to 25 samples before the second one starts. Solve again."""
    rng = np.random.default_rng(seed)
    n, word = len(X), t.word.to_numpy()
    stop = np.full(n, T)
    stop[m.i] = m.lag - rng.integers(1, GAP + 1, len(m))
    everyone = np.arange(n)
    d0 = edge_distance(X, everyone, stop, everyone)
    after, runner_up, chain, d, clear = link(n, [], d0, word)
    group = groups(n, chain, d, runner_up, clear, word)
    truth = dict(zip(m.i, m.j))
    blind = assemble(n, [], d0, np.zeros(n, int))[0]
    strong = [(i, j) for i, j in blind.items() if d0[i, j] < STRONG]
    true = d0[m.i, m.j]
    other = d0[word[:, None] != word[None]]
    same_chain = {(a, b) for c in found.groupby("chain").epoch for a in c[1] for b in c[1] if a < b}
    return dict(
        exact_links=len(m), links_across_official_splits=int((t.run.to_numpy()[m.i] != t.run.to_numpy()[m.j]).sum()),
        exact_links_same_word=int((word[m.i] == word[m.j]).sum()), nearest_other_match_uv=m.next_uv.min(),
        hidden_links=len(m), hidden_recovered=int(sum(after.get(i) == j for i, j in zip(m.i, m.j))),
        hidden_clear=sum(i in truth for i, _ in clear),
        hidden_clear_correct=sum(truth.get(i) == j for i, j in clear if i in truth),
        hidden_epochs_merged=int((pd.Series(group).map(pd.Series(group).value_counts()) > REPS).sum()),
        hidden_pairs_split_by_group=int((group[m.i] != group[m.j]).sum()),
        chain_pairs_split_by_group=int(sum(group[a] != group[b] for a, b in same_chain)),
        blind_strong_links=len(strong), blind_same_word=int(sum(word[i] == word[j] for i, j in strong)),
        true_distance_median=np.median(true), true_distance_q99=np.quantile(true, 0.99),
        other_word_distance_min=other.min(), other_word_distance_q001=np.quantile(other, 0.001),
    )  # fmt: skip


OUT = ROOT / "results/phase2/bcic_cue_groups.csv"


def cue_groups(subject):
    """The saved table of one participant, with cue_group as a name that is unique in the data set."""
    if not OUT.exists():
        raise FileNotFoundError(f"{OUT}: run `uv run python -m src.preprocessing.cue_groups`")
    g = pd.read_csv(OUT)
    g = g[g.subject == subject].reset_index(drop=True)
    return g.assign(cue_group=[f"bcic-{subject:02d}-g{x:02d}" for x in g.cue_group])


def _one(subject):
    X, t, _ = read_epochs(subject)
    found, m = solve(X, t)
    found.insert(0, "subject", subject)
    m.insert(0, "subject", subject)
    return found, dict(subject=subject, **validate(X, t, m, found)), m


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4) as pool:
        found, checks, matches = zip(*pool.map(_one, range(1, 16)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(found).to_csv(OUT, index=False)
    v = pd.DataFrame(checks).round(1)
    v.to_csv(OUT.with_name("bcic_cue_groups_validation.csv"), index=False)
    f = pd.concat(found)
    print(v.T.to_string())
    print("epochs in chains of 4:", (f.chain_length == 4).mean(), "in merged groups:", f.merged.mean())
    print(f.confidence.value_counts().to_dict())
    print(f.groupby("subject").agg(merged=("merged", "sum"), largest=("cue_group", lambda g: g.value_counts().max()),
                                   groups=("cue_group", "nunique"), open=("chain_length", lambda c: (c < 4).sum())))  # fmt: skip
