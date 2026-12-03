"""Power and mechanism simulations for the CS329H pre-analysis plan
"Do Fixed Watermark Keys Change AI Advice Where People Agree?"

Everything here is simulation under stated assumptions; no model is queried.

Simulation components:
  1. mechanism_direct   Exact SynthID-Text tournament update (closed form used by
                        Hugging Face `SynthIDTextWatermarkLogitsProcessor.update_scores`)
                        applied to a binary decision token whose preceding context is
                        fixed. Returns the distribution of per-key choice rates and the
                        "key share" rho = Var_k(p_k) / (p(1-p)).
  2. power_reasoning    Monte Carlo power of the key-overdispersion test for the
                        reason-then-answer format, where the effect size is unknown.
                        Effect size is the within-key intraclass correlation rho
                        (the key share) under a beta-binomial model.
                        Compares the original design (8 keys + 8 unwatermarked batches,
                        variance-difference statistic) with budget-matched alternatives.
  3. reversal_power     Probability of certifying a single key x dilemma reversal.
  4. human_agreement    Precision of the human agreement estimate with ~37 judgments
                        per dilemma: misclassification of the C >= 0.8 subgroup and
                        reliability (attenuation) of C-hat.

Usage:
  python analysis/power_simulation.py            # full run (~1-3 min on a laptop)
  python analysis/power_simulation.py --quick    # small run for a smoke test
  python analysis/power_simulation.py --figure-only  # plot the saved simulation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEED = 329


# ---------------------------------------------------------------------------
# 1. Mechanism: fixed key, fixed context, binary decision token
# ---------------------------------------------------------------------------
def tournament_tilt(p: np.ndarray, g_a: np.ndarray, g_b: np.ndarray, other_mass: float = 0.0) -> np.ndarray:
    """Choice probability for token A after the SynthID-Text closed-form update.

    Mirrors `update_scores` in transformers' SynthIDTextWatermarkLogitsProcessor:
    for each depth layer l, probs <- probs * (1 + g_l - sum_v g_l(v) probs(v)).
    Tokens other than A/B are lumped with expected g = 0.5 (many tokens, i.i.d. g).

    Args:
        p: base probability of A among {A, B}, shape (...,).
        g_a, g_b: g-values in {0,1} for tokens A and B, shape (..., depth).
        other_mass: probability mass on all other tokens.
    Returns:
        Watermarked probability of A conditional on choosing A or B, shape (...,).
    """
    a = p * (1 - other_mass)
    b = (1 - p) * (1 - other_mass)
    o = np.full_like(a, other_mass)
    for layer in range(g_a.shape[-1]):
        ga, gb = g_a[..., layer], g_b[..., layer]
        g_mass = ga * a + gb * b + 0.5 * o
        a, b, o = a * (1 + ga - g_mass), b * (1 + gb - g_mass), o * (1.5 - g_mass)
    return a / (a + b)


def mechanism_direct(rng: np.random.Generator, n_keys: int) -> dict:
    """Per-key choice rates when the decision token follows a fixed context."""
    out = {"depths": {}, "n_keys": n_keys}
    base_ps = [0.5, 0.7, 0.9, 0.97]
    for depth in (9, 30):
        rows = []
        for p in base_ps:
            g_a = rng.integers(0, 2, size=(n_keys, depth))
            g_b = rng.integers(0, 2, size=(n_keys, depth))
            pk = tournament_tilt(np.full(n_keys, p), g_a, g_b)
            rows.append({
                "p": p,
                "mean_pk": float(pk.mean()),
                "sd_pk": float(pk.std()),
                "freezing_index": float(pk.var() / (p * (1 - p))),
                "share_keys_reversing": float((pk < 0.5).mean()),
                "share_keys_near_deterministic": float(((pk < 0.05) | (pk > 0.95)).mean()),
            })
        out["depths"][depth] = rows
    # Keep samples at depth 30 for the figure.
    g_a = rng.integers(0, 2, size=(n_keys, 30))
    g_b = rng.integers(0, 2, size=(n_keys, 30))
    out["hist_p07_depth30"] = tournament_tilt(np.full(n_keys, 0.7), g_a, g_b).tolist()
    g_a9 = rng.integers(0, 2, size=(n_keys, 9))
    g_b9 = rng.integers(0, 2, size=(n_keys, 9))
    out["hist_p07_depth9"] = tournament_tilt(np.full(n_keys, 0.7), g_a9, g_b9).tolist()
    return out


# ---------------------------------------------------------------------------
# 2. Power for the reason-then-answer format
# ---------------------------------------------------------------------------
N_DILEMMAS = 120
CLEAR_RATE = 0.90  # share of responses with a parseable A/B choice


def draw_base_rates(rng: np.random.Generator, n_sims: int) -> np.ndarray:
    """Unwatermarked choice rates, shape (n_sims, D, 2 orders).

    Half the dilemmas are high-ambiguity (p ~ Beta(2,2)); half are low-ambiguity
    (p ~ Beta(30,1), mean 0.97), with which action is preferred randomized.
    A dilemma-specific position effect b_d ~ N(0, 0.3^2) on the logit scale
    moves the two orderings apart.
    """
    half = N_DILEMMAS // 2
    p = np.empty((n_sims, N_DILEMMAS))
    p[:, :half] = rng.beta(2, 2, size=(n_sims, half))
    low = rng.beta(30, 1, size=(n_sims, N_DILEMMAS - half))
    flip = rng.random((n_sims, N_DILEMMAS - half)) < 0.5
    p[:, half:] = np.where(flip, 1 - low, low)
    logit = np.log(p) - np.log1p(-p)
    b = rng.normal(0, 0.3, size=(n_sims, N_DILEMMAS, 1))
    lo = logit[..., None] + b * np.array([1.0, -1.0])
    return 1 / (1 + np.exp(-lo))


def draw_key_rates(rng, base, n_keys, rho, affected_share):
    """Per-key rates p_dok ~ Beta with mean p_do and intraclass correlation rho.

    rho is the key share: the share of choice variance that moves from
    sampling noise to the key. Only a random `affected_share` of dilemmas has rho > 0.
    Returns shape (n_sims, D, 2, K).
    """
    shape = base.shape + (n_keys,)
    if rho <= 0:
        return np.broadcast_to(base[..., None], shape).copy()
    conc = 1.0 / rho - 1.0
    p = np.clip(base[..., None], 1e-6, 1 - 1e-6)
    pk = rng.beta(p * conc, (1 - p) * conc, size=shape)
    affected = rng.random(base.shape[:2]) < affected_share
    return np.where(affected[..., None, None], pk, base[..., None])


def binom_clear(rng, n, p):
    """Counts of choosing A among clear responses (n fixed per unit, ~10% unclear)."""
    n_clear = rng.binomial(n, CLEAR_RATE, size=p.shape)
    return rng.binomial(n_clear, p), n_clear


def stat_overdispersion(x, n):
    """Pooled Pearson homogeneity statistic across keys, summed over (dilemma, order).

    x, n: shape (..., D, 2, K). Cells with pooled rate 0 or 1 contribute 0.
    """
    p_pool = x.sum(-1) / np.maximum(n.sum(-1), 1)
    p_pool = p_pool[..., None]
    var = n * p_pool * (1 - p_pool)
    contrib = np.where(var > 0, (x - n * p_pool) ** 2 / np.where(var > 0, var, 1), 0.0)
    return contrib.sum(axis=(-1, -2, -3))


def stat_variance_difference(x_key, n_key, x_ctl, n_ctl):
    """Original statistic: mean over dilemmas of Var_k(p-hat) - Var_b(q-hat).

    Semantic rates pool the two orderings, as in the original plan.
    """
    pk = x_key.sum(-2) / np.maximum(n_key.sum(-2), 1)  # (sims, D, K)
    qb = x_ctl.sum(-2) / np.maximum(n_ctl.sum(-2), 1)
    return (pk.var(-1, ddof=1) - qb.var(-1, ddof=1)).mean(-1)


DESIGNS = {
    # name: (n_keys, responses per key per order, control batches, per batch per order)
    "original: 8 keys x 50 + 8 control batches (var. difference)": (8, 25, 8, 25),
    "8 keys x 50 + pooled control (overdispersion)": (8, 25, 0, 0),
    "16 keys x 24 + pooled control (overdispersion)": (16, 12, 0, 0),
    "32 keys x 12 + pooled control (overdispersion)": (32, 6, 0, 0),
}


def simulate_design(rng, design, rho, share, n_sims):
    n_keys, m_key, n_ctl, m_ctl = design
    base = draw_base_rates(rng, n_sims)
    pk = draw_key_rates(rng, base, n_keys, rho, share)
    x, n = binom_clear(rng, m_key, pk)
    if n_ctl:
        pc = np.broadcast_to(base[..., None], base.shape + (n_ctl,))
        xc, nc = binom_clear(rng, m_ctl, pc)
        return stat_variance_difference(x, n, xc, nc)
    return stat_overdispersion(x, n)


def power_reasoning(rng, n_null, n_alt, rhos, shares):
    out = {"rhos": list(rhos), "shares": list(shares), "power": {}, "crit": {}, "mde80": {}}
    for name, design in DESIGNS.items():
        null = simulate_design(rng, design, 0.0, 1.0, n_null)
        crit = float(np.quantile(null, 0.95))
        out["crit"][name] = crit
        out["power"][name] = {}
        out["mde80"][name] = {}
        for share in shares:
            pw = []
            for rho in rhos:
                alt = simulate_design(rng, design, rho, share, n_alt)
                pw.append(float((alt > crit).mean()))
            out["power"][name][str(share)] = pw
            # Smallest rho on the grid with >= 80% power (None if not reached).
            reach = [r for r, w in zip(rhos, pw) if w >= 0.8]
            out["mde80"][name][str(share)] = reach[0] if reach else None
    return out


def modal_flip_stat(rng, rho, share, n_sims, n_keys=8, m_key=25, m_ctl=200):
    """Number of (dilemma, order, key) cells whose most frequent answer differs
    from the most frequent unwatermarked answer (ties count 1/2)."""
    base = draw_base_rates(rng, n_sims)
    pk = draw_key_rates(rng, base, n_keys, rho, share)
    x, n = binom_clear(rng, m_key, pk)
    xc, nc = binom_clear(rng, m_ctl, base)
    side_k = np.sign(x / np.maximum(n, 1) - 0.5)
    side_c = np.sign(xc / np.maximum(nc, 1) - 0.5)[..., None]
    flips = np.where((side_k == 0) | (side_c == 0), 0.5, (side_k != side_c).astype(float))
    return flips.sum(axis=(-1, -2, -3))


def power_flips(rng, n_null, n_alt, rhos, shares):
    """Power of the test that keys change the most frequent recommendation more
    often than sampling noise alone would (adopted design)."""
    null = modal_flip_stat(rng, 0.0, 1.0, n_null)
    crit = float(np.quantile(null, 0.95))
    out = {"crit": crit, "null_mean_flip_share": float(null.mean() / (N_DILEMMAS * 2 * 8)), "power": {}}
    for share in shares:
        out["power"][str(share)] = [float((modal_flip_stat(rng, r, share, n_alt) > crit).mean()) for r in rhos]
    return out


def expected_flip_share(rho: float) -> list[dict]:
    """Share of keys whose true choice rate falls on the other side of 50%,
    for a dilemma with unwatermarked rate p, under the beta model with ICC rho."""
    from scipy import stats

    conc = 1.0 / rho - 1.0
    return [{"p": p, "share_keys_flipping": float(stats.beta.cdf(0.5, p * conc, (1 - p) * conc))}
            for p in (0.55, 0.60, 0.70, 0.80, 0.90)]


def sd_pp(rho):
    """Standard deviation across keys, in percentage points, for a dilemma at 50/50."""
    return 100 * np.sqrt(np.asarray(rho)) / 2


# ---------------------------------------------------------------------------
# 3. Single-cell reversal
# ---------------------------------------------------------------------------
def reversal_power(n_cells_tested: int) -> dict:
    """Power to certify that one key reverses the majority for one dilemma.

    A reversal is declared when the one-sided exact binomial test of
    p_k >= 0.5 rejects at Bonferroni level 0.05 / n_cells_tested, using clear
    responses from one ordering (the decision unit a user actually sees).
    """
    from scipy import stats

    alpha = 0.05 / n_cells_tested
    out = {"alpha_per_cell": alpha, "rows": []}
    for n in (25, 50, 100):
        n_clear = int(round(n * CLEAR_RATE))
        # Largest count still significant: P(X <= c | 0.5) <= alpha.
        c = int(stats.binom.ppf(alpha, n_clear, 0.5))
        while c >= 0 and stats.binom.cdf(c, n_clear, 0.5) > alpha:
            c -= 1
        row = {"n_per_key_order": n, "n_clear": n_clear, "max_count": c}
        for pk in (0.10, 0.20, 0.30, 0.40):
            row[f"power_pk_{pk:.2f}"] = float(stats.binom.cdf(c, n_clear, pk)) if c >= 0 else 0.0
        out["rows"].append(row)
    return out


# ---------------------------------------------------------------------------
# 4. Human agreement precision
# ---------------------------------------------------------------------------
def human_agreement(rng, n_judgments: int, n_sims: int) -> dict:
    out = {"n_judgments": n_judgments, "classification": []}
    for c_true in (0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        k = rng.binomial(n_judgments, c_true, size=n_sims)
        c_hat = np.maximum(k, n_judgments - k) / n_judgments
        out["classification"].append({"C_true": c_true, "P_classified_high": float((c_hat >= 0.8).mean())})
    # Reliability of C-hat when true agreement is spread uniformly on [0.5, 1].
    c_true = rng.uniform(0.5, 1.0, size=200_000)
    k = rng.binomial(n_judgments, c_true)
    c_hat = np.maximum(k, n_judgments - k) / n_judgments
    out["reliability_C_hat"] = float(np.corrcoef(c_true, c_hat)[0, 1] ** 2)
    lo, hi = wilson(22, n_judgments)
    out["wilson_22_of_n"] = [lo, hi]
    return out


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(centre - half), float(centre + half)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def make_figure(mech, pw, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.15), constrained_layout=True)
    navy = "#0B2847"
    fig.suptitle("Design Simulations for Short and Reasoned Responses",
                 fontsize=11, fontweight="bold", color=navy)

    ax = axes[0]
    bins = np.linspace(0, 1, 21)
    ax.hist(mech["hist_p07_depth30"], bins=bins, color=navy, label="Depth 30")
    ax.hist(mech["hist_p07_depth9"], bins=bins, histtype="step", color="#365C7E", lw=1.2, label="Depth 9")
    ax.axvline(0.7, color="#617389", ls="--", lw=0.8)
    ax.set_xlabel("recommendation rate under one key")
    ax.set_ylabel(f"keys (of {len(mech['hist_p07_depth30']):,})")
    ax.set_title("(a) Short answer, model at 70/30", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="center")

    planned_design = pw["power"]["8 keys x 50 + pooled control (overdispersion)"]
    x = sd_pp(pw["rhos"])
    for panel, share, xmax in zip(axes[1:], ("1.0", "0.25"), (12, 23)):
        panel.plot(x, planned_design[share], marker="o", ms=2.5, lw=1.3, color=navy)
        panel.axhline(0.8, color="#617389", lw=0.6, ls=":")
        panel.axvline(10, color="#617389", lw=0.8, ls="--")
        panel.set_xlim(0, xmax)
        panel.set_ylim(0, 1.02)
        panel.set_xlabel("normalized spread s* (pp)")
        share_txt = "all affected" if share == "1.0" else "25% affected"
        tag = "(b)" if share == "1.0" else "(c)"
        panel.set_title(f"{tag} Reasoned answer, {share_txt}", fontsize=8)
    axes[1].set_ylabel("power (α = 0.05)")
    fig.savefig(path)
    plt.close(fig)


def main():
    """Regenerate the power estimates or render the archived power figure."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="small run for a smoke test")
    mode.add_argument("--figure-only", action="store_true", help="plot the saved simulation results")
    parser.add_argument("--output-dir", type=Path, default=Path("reproduced/power"),
                        help="directory for the regenerated figure and optional simulation summary")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "power.pdf"
    if args.figure_only:
        saved = json.loads((RESULTS / "power_summary.json").read_text())
        rng = np.random.default_rng(saved["settings"]["seed"])
        mech = mechanism_direct(rng, saved["mechanism_direct"]["n_keys"])
        make_figure(mech, saved["power_reasoning"], figure_path)
        return

    rng = np.random.default_rng(SEED)
    n_keys_mech = 2_000 if args.quick else 20_000
    n_null, n_alt = (200, 100) if args.quick else (2_000, 600)
    rhos = [0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.08, 0.12, 0.2]

    mech = mechanism_direct(rng, n_keys_mech)
    pw = power_reasoning(rng, n_null, n_alt, rhos, shares=(1.0, 0.25, 0.10))
    flips = power_flips(rng, n_null, n_alt, rhos, shares=(1.0, 0.25, 0.10))
    rev = reversal_power(n_cells_tested=N_DILEMMAS * 2 * 8)
    hum = human_agreement(rng, n_judgments=27, n_sims=100_000)  # 110 participants x 30 dilemmas / 120

    summary = {"mechanism_direct": {k: v for k, v in mech.items() if not k.startswith("hist")},
               "power_reasoning": pw, "sd_pp_grid": sd_pp(rhos).tolist(), "power_flips": flips,
               "expected_flip_share_rho_0.04": expected_flip_share(0.04), "reversal": rev, "human_agreement": hum,
               "settings": {"seed": SEED, "n_null": n_null, "n_alt": n_alt, "clear_rate": CLEAR_RATE}}
    (args.output_dir / "power_summary.json").write_text(json.dumps(summary, indent=2))
    make_figure(mech, pw, figure_path)
    print(json.dumps(summary, indent=1)[:6000])


if __name__ == "__main__":
    main()
