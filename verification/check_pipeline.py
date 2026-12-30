"""Independent checks of filters, splits, leakage, shuffling, metrics and fast layers. Never uses the inner condition for
a classifier: only `pronounced` and synthetic data. uv run python verification/check_pipeline.py"""
import sys, json, copy, shutil, tempfile, itertools, warnings
from pathlib import Path
R = Path("/Users/arjun/Documents/mitthink"); sys.path.insert(0, str(R))
import numpy as np, pandas as pd, torch
from scipy import signal
from src.preprocessing.loader import CausalFilter, TWINS, load_trials, DERIVED, MONTAGES
from src.training.splits import *
from src.training import run, deep, permute
from src.models import classical, networks
from src.evaluation import metrics
torch.set_num_threads(2); rng = np.random.default_rng(1)
def say(name, ok, note=""): print(("ok   " if ok else "FAIL ") + name, note, flush=True)

# 2 causal
x = np.cumsum(rng.normal(size=(2, 1024 * 40)), 1) + 2e4; x2 = x.copy(); t0 = 1024 * 20; x2[:, t0:] = rng.normal(size=(2, 1024 * 20)) * 1e5
a, b = (CausalFilter(1024, 2).process(v) for v in (x, x2)); k = t0 // 8
say("causal output before t unchanged when the input after t changes", np.array_equal(a[:, :k], b[:, :k]) and not np.allclose(a[:, k:k + 8], b[:, k:k + 8]))
f = CausalFilter(1024, 2); c = np.concatenate([f.process(x[:, i:j]) for i, j in itertools.pairwise(np.r_[0, np.sort(rng.integers(1, x.shape[1], 50)), x.shape[1]])], 1)
say("causal in random chunks equals one pass", np.allclose(a, c, atol=1e-7))

# 3 splits
allmeta = pd.read_csv(DERIVED / "model/trials.csv"); K = ["subject", "session", "run"]; n = 0; bad = 0
for cond in ("inner", "pronounced"):
    for flag in (False, True):
        m = allmeta[allmeta.condition == cond]; m = (m[~m.emg_flag_authors] if flag else m).reset_index(drop=True)
        for split in ("within", "loso", "twin"):
            fo = make_folds(m, "within" if split == "within" else "loso")
            if split == "twin": fo = drop_twins(fo, m, TWINS)
            tested = np.concatenate([q["test"] for q in fo]); want = m.index if split != "twin" else m.index[m.subject.isin([4, 5, 6, 9])]
            bad += sorted(tested) != sorted(want); n += len(fo)
            for q in fo:
                tr, va, te = (m.iloc[q[p]] for p in ("train", "val", "test")); s = set(te.subject); T = lambda d, c: set(map(tuple, d[c].to_numpy()))
                bad += bool(set(tr.trial_id) & set(va.trial_id) | set(tr.trial_id) & set(te.trial_id) | set(va.trial_id) & set(te.trial_id)) or len(s) != 1
                if split == "within":
                    bad += len(T(te, K[:2])) != 1 or bool((T(tr, K[:2]) | T(va, K[:2])) & T(te, K[:2])) or bool(T(tr, K) & T(va, K)) or set(tr.subject) | set(va.subject) != s or len(T(va, K)) != 1
                    bad += len(tr) + len(va) + len(te) != (m.subject == min(s)).sum()
                else:
                    bad += bool((set(tr.subject) & set(va.subject)) | (s & (set(tr.subject) | set(va.subject)))) or len(set(tr.subject)) + len(set(va.subject)) != (8 if split == "twin" else 9)
                    if split == "twin": bad += TWINS[min(s)] in set(tr.subject) | set(va.subject)
                bad += set(tr.label) != {0, 1, 2, 3} or set(va.label) != {0, 1, 2, 3}
                g = inner_groups(m, np.r_[q["train"], q["val"]], "within" if split == "within" else "loso"); gm = m.iloc[np.r_[q["train"], q["val"]]].assign(g=g)
                bad += (gm.groupby(K if split == "within" else "subject").g.nunique() != 1).any()
say(f"{n} folds: nothing shared, all trials tested once, 4 words in every part", bad == 0, f"{bad} faults")
say("montages are nested channel subsets, rows untouched", all(set(MONTAGES[i]) < set(MONTAGES[2 * i]) for i in (8, 16, 32, 64)))

# defeat check_folds
m = allmeta[allmeta.condition == "pronounced"].reset_index(drop=True)
def attempt(name, folds, meta, split, twins=None):
    try: check_folds(folds, meta, split, twins); print("PASSED THE CHECK:", name)
    except ValueError as e: print("caught:", name, "->", e)
fo = make_folds(m, "loso"); g = copy.deepcopy(fo[:8]) + [{"fold": "two", "train": fo[8]["train"][m.subject[fo[8]["train"]] != 10], "val": fo[8]["val"][m.subject[fo[8]["val"]] != 10], "test": np.r_[fo[8]["test"], fo[9]["test"]]}]
attempt("loso fold that tests two participants", g, m, "loso")
g = copy.deepcopy(fo); g[1]["fold"] = g[0]["fold"]; attempt("two folds with the same name (resume logic keys on it)", g, m, "loso")
m2 = m.copy(); src = m2.index[m2.subject == 1][:20]; dst = m2.index[m2.subject == 2][:20]; m2.loc[dst, "label"] = m2.loc[src, "label"].to_numpy(); attempt("copied data under another trial_id", make_folds(m2, "loso"), m2, "loso")
m3 = m.copy(); m3["subject"] = np.where(m3.index % 2, m3.subject, m3.subject % 10 + 1); m3["trial_id"] = m.trial_id; attempt("subject column disagrees with trial_id", make_folds(m3, "loso"), m3, "loso")
g = make_folds(m, "within"); r = g[0]["train"][:1]; g[0]["train"] = np.r_[g[0]["train"][1:], g[0]["test"][:1] - len(m)]; attempt("negative index pointing at a test trial", g, m, "within")
g = make_folds(m, "within"); g[0]["train"] = g[0]["train"][:5]; attempt("most training rows missing", g, m, "within")
attempt("twins present, twins argument given", [q for q in fo if q["fold"][-2:] in ("04", "05", "06", "09")], m, "loso", TWINS)

# 3b nothing fitted sees the test rows: replace them and compare what was learned
X, meta, info = load_trials("model", "pronounced", [1, 2, 3, 4, 5], picks=MONTAGES[8]); y = meta["label"].to_numpy()
for split in ("within", "loso"):
    q = make_folds(meta, split)[0]; X2, meta2 = X.copy(), meta.copy(); X2[q["test"]] = rng.normal(size=X2[q["test"]].shape) * 1e4
    meta2.loc[q["test"], "label"] = 0
    for name in ("bandpower_lr", "eegnet", "eegtcnet"):
        for sh in ([], ["--shuffled"]):
            a_ = run.parse(["--model", name, "--split", split, "--condition", "pronounced", "--device", "cpu", *sh]); old = deep.SETTINGS[split]
            deep.SETTINGS[split] = old | {"max_epochs": 3, "patience": 3}; got = []
            for XX, MM in ((X, meta), (X2, meta2)):
                made = []; run.bandpower_lr = lambda *v: made.append(classical.bandpower_lr(*v)) or made[-1]
                with tempfile.TemporaryDirectory() as d:
                    pr, h, rec = run.fit_one(a_, XX, MM, 128.0, q, 0, 0, Path(d) / "c.pt")
                    if name != "bandpower_lr": s = torch.load(Path(d) / "c.pt", weights_only=False); got.append([*(v.double().numpy().ravel() for v in s["state_dict"].values()), s["mean"].ravel(), s["std"].ravel(), h.iloc[:, 2:].to_numpy().ravel()])
                    else: be = made[-1]["clf"].best_estimator_; got.append([be["lr"].coef_, be["lr"].intercept_, be["scale"].mean_, be["scale"].scale_, made[-1]["clf"].cv_results_["mean_test_score"]])
            deep.SETTINGS[split] = old
            say(f"{split} {name} {sh}: learned state identical with test rows destroyed", all(np.array_equal(i, j) for i, j in zip(*got)))

# alpha = 1/C
from sklearn.linear_model import LogisticRegression
import inspect
F = classical.log_bandpower(X, 128.0); F = (F - F.mean(0)) / F.std(0)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for C in (1e-3, 1e-1):
        l1, l2 = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit(F, y), LogisticRegression(alpha=1 / C, max_iter=5000, tol=1e-8).fit(F, y)
        say(f"alpha=1/C equals C={C}", np.allclose(l1.coef_, l2.coef_, atol=1e-5))

# 4 shuffle
se = np.r_[q["train"], q["val"]]; s = shuffle_labels(y, meta, se, np.random.default_rng(0))
cnt = lambda v: pd.crosstab([meta.subject[se], meta.session[se]], v[se])
say("shuffle keeps test labels and per-session counts", np.array_equal(s[q["test"]], y[q["test"]]) and np.array_equal(cnt(s), cnt(y)), f"changed {np.mean(s[se] != y[se]):.2f}")

# 5 metrics
def own(pred):
    f = []
    for (su, fo_, se_), g in pred.groupby(["subject", "fold", "seed"]):
        cm = np.zeros((4, 4)); np.add.at(cm, (g.y_true.to_numpy(), g.y_pred.to_numpy()), 1); rec = np.diag(cm) / cm.sum(1)
        f1 = np.nan_to_num(2 * np.diag(cm) / (cm.sum(0) + cm.sum(1))); f.append((su, rec.mean(), f1.mean(), np.trace(cm) / cm.sum()))
    return pd.DataFrame(f, columns=["s", "b", "f", "a"]).groupby("s").mean()
def exact(d):  # signed-rank, one-sided, all sign patterns, zeros dropped, mid-ranks
    d = np.round(d, 12); d = d[d != 0]; r = pd.Series(abs(d)).rank().to_numpy(); w = r[d > 0].sum()
    return np.mean([(r * np.array(z)).sum() >= w - 1e-9 for z in itertools.product((0, 1), repeat=len(d))])
def own_holm(p): 
    o = sorted(range(len(p)), key=lambda i: p[i]); out = [0] * len(p); m_ = 0
    for k_, i in enumerate(o): m_ = max(m_, min(1, (len(p) - k_) * p[i])); out[i] = m_
    return out
with tempfile.TemporaryDirectory() as d:
    d = Path(d); (d / "results/predictions").mkdir(parents=True); (d / "results/permutations").mkdir()
    for p in (R / "results/predictions").glob("*__pronounced__*.csv"):
        if len(pd.read_csv(p)) and pd.read_csv(p).groupby("seed").trial_id.nunique().nunique() == 1: shutil.copy(p, d / "results/predictions")
    base = allmeta[allmeta.condition == "pronounced"]
    for i, (mo, sp) in enumerate(itertools.product(metrics.MODELS, metrics.SPLITS)):
        rows = []
        for sd in range(3):
            p = rng.dirichlet(np.ones(4), len(base)); lab = base.label.to_numpy(); p[np.arange(len(base)), lab] += .15 * i * rng.random(len(base)); p /= p.sum(1, keepdims=True)
            rows.append(base[["trial_id", "subject", "session"]].assign(fold=base.subject.astype(str) + ("_" + base.session.astype(str) if sp == "within" else ""), seed=sd, y_true=lab, y_pred=p.argmax(1), p0=p[:, 0], p1=p[:, 1], p2=p[:, 2], p3=p[:, 3]))
        for w in ("action", "late_action"): pd.concat(rows).to_csv(d / f"results/predictions/{mo}__{sp}__inner__{w}__eeg.csv", index=False)
    name = "bandpower_lr__within__inner__action__eeg"; null = pd.DataFrame([(i, s, v) for i in range(200) for s, v in zip(range(1, 11), rng.normal(.25, .05, 10))], columns=["permutation", "subject", "bacc"]); null.to_csv(d / f"results/permutations/{name}.csv", index=False)
    tables, stats = metrics.main(d); S = tables["summary"].set_index("run_id"); worst = 0; pw = []
    for rid, r_ in S.iterrows():
        o = own(pd.read_csv(d / f"results/predictions/{rid}.csv")); worst = max(worst, abs(o.b.mean() - r_["mean"]), abs(o.f.mean() - r_.macro_f1), abs(o.a.mean() - r_.accuracy))
        bs = np.percentile([o.b.to_numpy()[rng.integers(0, 10, 10)].mean() for _ in range(20000)], [2.5, 97.5]); worst_ci = max(abs(bs - [r_.ci_low, r_.ci_high])); pw.append((rid, r_.p_above_chance, exact(o.b.to_numpy() - .25), worst_ci))
    say("balanced accuracy, macro F1, accuracy equal own code", worst < 1e-9, f"max difference {worst:.1e}")
    say("bootstrap interval within Monte Carlo error", max(q_[3] for q_ in pw) < .002, f"max {max(q_[3] for q_ in pw):.4f}")
    say("Wilcoxon against full enumeration", max(abs(q_[1] - q_[2]) for q_ in pw) < 1e-6, f"max difference {max(abs(q_[1]-q_[2]) for q_ in pw):.4f}")
    P = stats["primary_tests"]; ks = list(P); say("Holm", np.allclose(own_holm([P[k_]["p"] for k_ in ks]), [P[k_]["p_holm"] for k_ in ks]))
    o = own(pd.read_csv(d / f"results/predictions/{name}.csv")).b; got = tables["per_subject"].query("run_id==@name").set_index("subject").permutation_p
    say("permutation p = (1+k)/(1+n)", all(np.isclose(got[s_], (1 + (null[null.subject == s_].bacc >= o[s_]).sum()) / 201) for s_ in range(1, 11)))
    print(S.loc[[i for i in S.index if "pronounced" in i], ["mean", "ci_low", "ci_high", "n_above_chance", "p_above_chance"]].round(3).to_string())
nullt = np.round(rng.binomial(60, .25, (3000, 10)) / 60 - .25, 12)
from scipy.stats import wilcoxon
dif = [(metrics.signed_rank_p(v, "greater"), exact(v)) for v in nullt[:150]]; dif = np.array(dif); print("Wilcoxon with ties and zeros, code vs enumeration: max |difference| %.4f, disagree at 0.05: %d of 150" % (abs(dif[:, 0] - dif[:, 1]).max(), ((dif[:, 0] < .05) != (dif[:, 1] < .05)).sum()))

# 6 fast layers and checkpoints
for name in networks.NETWORKS:
    for ch, nt in ((128, 320), (128, 256), (8, 320)):
        torch.manual_seed(5); s0 = networks.build(name, ch, nt, fast=False).double().eval(); f0 = networks.build(name, ch, nt).double().eval(); f0.load_state_dict(s0.state_dict())
        xx = torch.randn(6, ch, nt, dtype=torch.float64); xs, xf = xx.clone().requires_grad_(), xx.clone().requires_grad_(); (s0(xs) ** 2).sum().backward(); (f0(xf) ** 2).sum().backward()
        d_ = max([abs(xs.grad - xf.grad).max().item()] + [abs(p.grad - q_.grad).max().item() for p, q_ in zip(s0.parameters(), f0.parameters())]); say(f"{name} {ch}x{nt} forward and gradients equal Braindecode", d_ < 1e-9 and torch.allclose(s0(xx), f0(xx), atol=1e-10, rtol=0), f"{d_:.1e}")
for rid in ("eegnet__loso__pronounced__action__eeg", "eegnet__within__pronounced__action__eeg", "eegtcnet__loso__pronounced__action__eeg"):
    pth = R / f"results/predictions/{rid}.csv"
    if not pth.exists(): print("no predictions yet:", rid); continue
    pr = pd.read_csv(pth); diff = agree = tot = 0
    for fold in sorted(pr.fold.unique())[:3]:
        ck = R / "checkpoints" / rid / f"{fold}_seed-0.pt"
        if not ck.exists(): print("no checkpoint", ck.name); continue
        sv = torch.load(ck, weights_only=False, map_location="cpu"); g = pr[(pr.fold == fold) & (pr.seed == 0)]; XX, me, _ = load_trials("model", "pronounced", [int(fold[4:6])]); idx = pd.Index(me.trial_id).get_indexer(g.trial_id)
        net = networks.build(rid.split("__")[0], 128, 320, fast=False).eval(); net.load_state_dict(sv["state_dict"])
        with torch.no_grad(): pp = net(torch.from_numpy((XX[idx] - np.asarray(sv["mean"])) / np.asarray(sv["std"])).float()).softmax(1).numpy()
        diff = max(diff, abs(pp - g[["p0", "p1", "p2", "p3"]].to_numpy()).max()); agree += (pp.argmax(1) == g.y_pred).sum(); tot += len(g)
    say(f"{rid}: checkpoint in untouched Braindecode on CPU reproduces saved predictions", diff < 1e-3, f"max probability difference {diff:.1e}, {agree}/{tot} same class")
