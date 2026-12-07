"""Score an update's paired flips against a floor of content-free perturbations. NumPy only."""
from dataclasses import asdict, dataclass, field
from itertools import combinations, product

import numpy as np


def pooled_lift(joint, count, n, pairs):
    """Co-occurrence of losses under pairs of arms, relative to unrelated loss sets of the same sizes.

    joint[a, b] is the number of starts lost under both arms, count[a] under arm a, n the number
    of starts the baseline solves. 1 means unrelated; larger means the arms break the same starts.
    """
    expected = sum(count[a] * count[b] for a, b in pairs) / n if n else 0.0
    return float(sum(joint[a, b] for a, b in pairs) / expected) if expected else float("nan")


@dataclass
class FlipReport:
    starts: int
    baseline_solved: int
    baseline_failed: int
    update_losses: list
    update_fixes: list
    floor_losses: list
    floor_fixes: list
    loss_ratio: float
    loss_ratio_95: list
    fix_ratio: float
    fix_ratio_95: list
    excess_losses: float
    excess_losses_95: list
    net_change_update: list
    net_change_floor: list
    lift_update_floor: float
    lift_floor_floor: float
    lift_update_update: float
    location_ratio: float
    location_ratio_95: list
    losses_on_starts_no_floor_arm_breaks: list
    fragile_starts: int
    verdict: str
    notes: list = field(default_factory=list)
    agreement_update: list = field(default_factory=list)
    agreement_floor: list = field(default_factory=list)
    update_against_floor_range: list = field(default_factory=list)
    cautions: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    def __str__(self):
        def rng(values):
            return f"{min(values)} to {max(values)}" if len(set(values)) > 1 else f"{values[0]}"

        def spread(values):
            return f"{min(values):.2f} to {max(values):.2f}" if len(values) > 1 else f"{values[0]:.2f}"

        def interval(pair):
            return "n/a" if any(v != v for v in pair) else f"{pair[0]:.2f} to {pair[1]:.2f}"

        lines = [
            f"{self.starts} paired starts: baseline solves {self.baseline_solved}, fails {self.baseline_failed}",
            f"  update arm(s) : lose {rng(self.update_losses)} solved starts, fix {rng(self.update_fixes)} failed starts"
            f" (net {rng(self.net_change_update)})",
            f"  floor arm(s)  : lose {rng(self.floor_losses)} solved starts, fix {rng(self.floor_fixes)} failed starts"
            f" (net {rng(self.net_change_floor)})",
            f"  losses, update / floor : {self.loss_ratio:.2f}  (95% {interval(self.loss_ratio_95)})",
            f"  fixes,  update / floor : {self.fix_ratio:.2f}  (95% {interval(self.fix_ratio_95)})",
            f"  losses beyond the floor: {self.excess_losses:+.1f} per update arm  (95% {interval(self.excess_losses_95)})",
            f"  same starts? lift update-floor {self.lift_update_floor:.1f}, floor-floor {self.lift_floor_floor:.1f}"
            f", ratio {self.location_ratio:.2f} (95% {interval(self.location_ratio_95)})",
            f"  update losses on starts no floor arm breaks: {rng(self.losses_on_starts_no_floor_arm_breaks)}"
            f"  (fragile starts: {self.fragile_starts})",
            f"  agreement with the baseline beyond chance: update {spread(self.agreement_update)},"
            f" floor {spread(self.agreement_floor)}",
            f"  verdict: {self.verdict}",
        ]
        return "\n".join(lines + [f"  note: {n}" for n in self.notes] + [f"  caution: {c}" for c in self.cautions])


def flip_report(baseline, update, floor, draws=10000, seed=0):
    """Compare an update's per-start flips with content-free perturbations on the same starts.

    baseline: bool (n,) success of the unchanged policy on each start.
    update:   bool (n,) or (n, u) success of the updated policy, or of several updates.
    floor:    bool (n, m) success of m perturbed copies of the unchanged policy that carry none
              of the update's content (matched-size weight noise, scene nudges, ...). m >= 2.

    A loss is a start the baseline solves and an arm fails. A fix is the reverse. Starts are the
    unit of resampling. The verdict is conservative: flips are attributed to the update only when
    it loses more starts than the floor does, or loses them in different places.
    """
    ok = np.asarray(baseline, dtype=bool)
    upd = np.asarray(update, dtype=bool).reshape(len(ok), -1)
    flo = np.asarray(floor, dtype=bool).reshape(len(ok), -1)
    if flo.shape[1] < 2:
        raise ValueError("Need at least two floor arms to separate the update from perturbation in general")
    if not ok.any():
        raise ValueError("The baseline solves no start, so there is nothing to lose")
    n_starts, u, m = len(ok), upd.shape[1], flo.shape[1]
    arms = np.concatenate([upd, flo], axis=1)
    lost = (~arms & ok[:, None]).astype(float)
    fixed = (arms & ~ok[:, None]).astype(float)
    ui, fi = list(range(u)), list(range(u, u + m))
    pairs_uf, pairs_ff, pairs_uu = list(product(ui, fi)), list(combinations(fi, 2)), list(combinations(ui, 2))

    def statistics(w):
        n = float(w[ok].sum())
        count, fixes = w @ lost, w @ fixed
        joint = lost.T @ (lost * w[:, None])
        floor_mean, update_mean = count[fi].mean(), count[ui].mean()
        uf, ff = pooled_lift(joint, count, n, pairs_uf), pooled_lift(joint, count, n, pairs_ff)
        return {"loss_ratio": update_mean / floor_mean if floor_mean else float("nan"),
                "fix_ratio": fixes[ui].mean() / fixes[fi].mean() if fixes[fi].mean() else float("nan"),
                "excess": update_mean - floor_mean, "uf": uf, "ff": ff,
                "uu": pooled_lift(joint, count, n, pairs_uu) if pairs_uu else float("nan"),
                "location": uf / ff if ff and ff == ff else float("nan")}

    observed = statistics(np.ones(n_starts))
    rng = np.random.RandomState(seed)
    keys = ("loss_ratio", "fix_ratio", "excess", "location")
    samples = np.empty((draws, len(keys)))
    for b in range(draws):
        w = np.bincount(rng.randint(n_starts, size=n_starts), minlength=n_starts).astype(float)
        drawn = statistics(w)
        samples[b] = [drawn[key] for key in keys]

    def interval(key):
        column = samples[:, keys.index(key)]
        if np.isnan(column).all():
            return [float("nan"), float("nan")]
        return [float(v) for v in np.nanquantile(column, [0.025, 0.975])]

    losses, fixes = lost.sum(axis=0).astype(int), fixed.sum(axis=0).astype(int)
    fragile = lost[:, fi].any(axis=1)
    notes = []
    if losses[fi].min() < 10 or losses[ui].min() < 10:
        notes.append("an arm has fewer than 10 losses, so ratios and lifts are unstable")
    if m < 4:
        notes.append("with fewer than 4 floor arms the fragile set is undercounted")
    excess_low, excess_high = interval("excess")
    location_low, location_high = interval("location")
    more = excess_low > 0
    elsewhere = location_high == location_high and location_high < 0.5
    if more and elsewhere:
        verdict = "update-specific: more losses than the floor, on different starts"
    elif more:
        verdict = "larger than the floor, on the same fragile starts: the excess may reflect size, not content"
    elif elsewhere:
        verdict = "update-specific location: no more losses than the floor, but on different starts"
    elif excess_high < 0:
        verdict = "below the floor: the update loses fewer starts than content-free perturbations do"
    else:
        verdict = "indistinguishable from the floor: these flips do not need the update's content to explain them"
    def kappa(arm):
        # Cohen's kappa between an arm's outcomes and the baseline's on the same starts. 1 means the
        # start decides the outcome, 0 means identical starts agree no more than unrelated ones would.
        p, q = ok.mean(), arm.mean()
        chance = p * q + (1 - p) * (1 - q)
        return float(((ok == arm).mean() - chance) / (1 - chance)) if chance < 1 else float("nan")

    low, high = losses[fi].min(), losses[fi].max()
    placement = ["below" if losses[i] < low else "above" if losses[i] > high else "within" for i in ui]
    cautions = []
    if low and high / low > 2 or (not low and high):
        cautions.append(f"floor arms lose between {low} and {high} starts: the intervals resample starts with "
                        "the arms held fixed, so they understate what another floor draw would give")
    if more and "above" not in placement:
        cautions.append("the mean exceeds the floor's mean, but no update arm loses more than the worst floor arm")
    elif more and len(set(placement)) > 1:
        cautions.append("update arms fall on different sides of the floor's range")
    return FlipReport(
        agreement_update=[kappa(upd[:, i]) for i in range(u)], agreement_floor=[kappa(flo[:, j]) for j in range(m)],
        update_against_floor_range=placement, cautions=cautions,
        starts=n_starts, baseline_solved=int(ok.sum()), baseline_failed=int((~ok).sum()),
        update_losses=losses[ui].tolist(), update_fixes=fixes[ui].tolist(),
        floor_losses=losses[fi].tolist(), floor_fixes=fixes[fi].tolist(),
        loss_ratio=float(observed["loss_ratio"]), loss_ratio_95=interval("loss_ratio"),
        fix_ratio=float(observed["fix_ratio"]), fix_ratio_95=interval("fix_ratio"),
        excess_losses=float(observed["excess"]), excess_losses_95=[excess_low, excess_high],
        net_change_update=(fixes[ui] - losses[ui]).tolist(), net_change_floor=(fixes[fi] - losses[fi]).tolist(),
        lift_update_floor=observed["uf"], lift_floor_floor=observed["ff"], lift_update_update=observed["uu"],
        location_ratio=float(observed["location"]), location_ratio_95=[location_low, location_high],
        losses_on_starts_no_floor_arm_breaks=[int((lost[:, i] * ~fragile).sum()) for i in ui],
        fragile_starts=int(fragile.sum()), verdict=verdict, notes=notes)
