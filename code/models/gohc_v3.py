#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GoHC v3: factor-graph posterior with prior-centred constraints.

Design (deliberately small and testable):

  phi_C(c) = log R(c | support body) - log prior(c)
  log P(c) = log q_e(c) + sum_C w_C * E_{support~top-k}[phi_C(c)]
  y_hat    = argmax P(c)
  accept   = y_hat != base_pred and (optional calibrated risk gate)

w_C is *global* per constraint group, shrunk by support and optionally offset
by a relation-family effect (partial pooling). There is no hard replace gate,
no per-family pipeline, and no raw log R (which would favour the majority
class).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import product
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

EPS = 1e-9
Body = Tuple[int, ...]


def normalise(scores: Mapping[int, float], labels: Sequence[int]) -> Dict[int, float]:
    vals = {int(l): max(0.0, float((scores or {}).get(l, 0.0))) for l in labels}
    z = sum(vals.values())
    return {l: v / z for l, v in vals.items()} if z else {l: 0.0 for l in labels}


def top_k(dist: Mapping[int, float], k: int = 3) -> List[Tuple[int, float]]:
    return sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))[: max(1, int(k))]


def softmax(logits: Mapping[int, float]) -> Dict[int, float]:
    if not logits:
        return {}
    peak = max(logits.values())
    exps = {l: math.exp(min(50.0, v - peak)) for l, v in logits.items()}
    z = sum(exps.values()) or 1.0
    return {l: v / z for l, v in exps.items()}


@dataclass
class FactorTable:
    """R(c | body), train prior, support and purity.

    ``posterior`` is already smoothed. ``prior`` is P(c) over train targets.
    """

    posterior: Dict[Body, Dict[int, float]]
    prior: Dict[int, float]
    support: Dict[Body, int]
    purity: Dict[Body, float] = field(default_factory=dict)
    min_support: int = 5
    min_purity: float = 0.0

    def usable(self, body: Body) -> bool:
        return (self.support.get(body, 0) >= self.min_support
                and self.purity.get(body, 1.0) >= self.min_purity
                and body in self.posterior)

    def lift(self, body: Body, label: int) -> Optional[float]:
        """log R(label|body) - log prior(label): constraint-specific evidence."""
        if not self.usable(body):
            return None
        p = self.posterior[body].get(int(label), 0.0)
        q = self.prior.get(int(label), 0.0)
        return math.log((p + EPS) / (q + EPS))


@dataclass
class ConstraintWeights:
    """Global weight + family offset with empirical-Bayes shrinkage.

    w(body, family) = global * exp(offset[family]) * n/(n+k)
    """

    global_weight: float = 0.5
    family_offsets: Dict[str, float] = field(default_factory=dict)
    shrink_k: float = 10.0

    def weight(self, table: FactorTable, body: Body, family: Optional[str] = None) -> float:
        n = float(table.support.get(body, 0))
        shrink = n / (n + max(1e-6, self.shrink_k))
        offset = float(self.family_offsets.get(str(family), 0.0))
        return max(0.0, float(self.global_weight) * math.exp(offset) * shrink)


def expected_lift(target_label: int, support_dists: Sequence[Mapping[int, float]],
                  table: FactorTable, top_k_support: int = 3) -> Optional[float]:
    """E_{support labels ~ top-k} [log R(c|body) - log prior(c)]."""
    if not support_dists:
        return None
    choices = [top_k(q, top_k_support) for q in support_dists]
    if any(not c for c in choices):
        return None
    total = mass = 0.0
    for combo in product(*choices):
        body = tuple(int(label) for label, _ in combo)
        lift = table.lift(body, target_label)
        if lift is None:
            continue
        p = 1.0
        for _, prob in combo:
            p *= float(prob)
        total += p * lift
        mass += p
    return total / mass if mass > 0 else None


def posterior(base_q: Mapping[int, float],
              factor_scores: Iterable[Tuple[Mapping[int, float], float]],
              temperature: float = 1.0) -> Dict[int, float]:
    """log P(c) = log q(c)/T + sum_f w_f * phi_f(c)."""
    labels = sorted({int(l) for l in base_q})
    logits = {l: math.log(max(float(base_q.get(l, 0.0)), EPS)) / max(1e-3, temperature)
              for l in labels}
    for scores, weight in factor_scores:
        w = float(weight)
        if w == 0.0:
            continue
        for l in labels:
            logits[l] += w * float(scores.get(l, 0.0))
    return softmax(logits)


def decide(base_q: Mapping[int, float], post: Mapping[int, float],
           risk_alpha: Optional[float] = None) -> Dict[str, object]:
    """MAP decision; optional calibrated risk gate, not a base-margin gate."""
    if not post:
        return {"pred": None, "base_pred": None, "changed": False,
                "posterior": 0.0, "accepted": False}
    base_pred = max(base_q, key=lambda l: (base_q[l], -l))
    pred = max(post, key=lambda l: (post[l], -l))
    changed = pred != base_pred
    accepted = changed
    if risk_alpha is not None:
        accepted = accepted and (1.0 - float(post[pred])) <= float(risk_alpha)
    return {"pred": pred if accepted else base_pred,
            "base_pred": base_pred, "changed": changed,
            "accepted": accepted, "posterior": float(post[pred]),
            "base_posterior": float(base_q.get(base_pred, 0.0))}


def infer_edge(base_q: Mapping[int, float],
               support_dists: Sequence[Sequence[Mapping[int, float]]],
               table: FactorTable,
               weights: ConstraintWeights,
               family: Optional[str] = None,
               top_k_support: int = 3,
               risk_alpha: Optional[float] = None,
               temperature: float = 1.0) -> Dict[str, object]:
    """Run the v3 posterior for one target edge.

    ``support_dists`` is a list of closures; each closure is a list of support
    edge distributions (2 for a triangle, 3 for a 4-order path).
    """
    labels = sorted({int(l) for l in base_q})
    base = normalise(base_q, labels)
    factor_scores = {l: 0.0 for l in labels}
    used = []
    for closure in support_dists:
        # one weight per closure, based on the weakest support body; this is
        # deliberately conservative and avoids double-counting correlated paths
        body_support = []
        for dist in closure:
            body_support.extend(top_k(dist, top_k_support))
        if not body_support:
            continue
        # use the first support edge's top body only for the weight lookup;
        # the expected lift itself averages over all top-k combinations.
        body = tuple(int(l) for l, _ in top_k(closure[0], top_k_support)[:1])
        # a 2-edge triangle needs a 2-label body; build a placeholder body from
        # the top-1 labels of all support edges for weight/support lookup
        body = tuple(int(max(dist, key=lambda l: (dist[l], -l))) for dist in closure)
        # weight uses support of the *all-top1* body; expected_lift handles the rest
        w = weights.weight(table, body, family)
        if w <= 0:
            continue
        used.append(body)
        for c in labels:
            exp = expected_lift(c, closure, table, top_k_support)
            if exp is not None:
                factor_scores[c] += w * exp
    post = posterior(base, [(factor_scores, 1.0)], temperature=temperature)
    decision = decide(base, post, risk_alpha=risk_alpha)
    decision.update({"factor_scores": factor_scores, "used_bodies": used,
                     "posterior": post})
    return decision


# --------------------------------------------------------------------------- #
# small self-test: triangle father-child x father-child -> grandparent-child
# --------------------------------------------------------------------------- #
def _demo():
    table = FactorTable(
        posterior={
            (0, 0): {2: 0.90, 5: 0.06, 0: 0.02, 4: 0.02},
            (15, 15): {15: 0.95, 4: 0.03, 8: 0.02},
        },
        prior={2: 0.05, 5: 0.10, 0: 0.15, 4: 0.25, 15: 0.40},
        support={(0, 0): 45, (15, 15): 3555},
        purity={(0, 0): 0.90, (15, 15): 0.95},
        min_support=5,
    )
    weights = ConstraintWeights(global_weight=1.0, shrink_k=10.0)
    q_ac = {4: 0.45, 2: 0.30, 15: 0.15, 5: 0.10}
    q_ab = {0: 0.70, 4: 0.20, 15: 0.10}
    q_bc = {0: 0.60, 5: 0.30, 4: 0.10}
    out = infer_edge(q_ac, [[q_ab, q_bc]], table, weights, family="family")
    print("demo father/father ->", {k: out[k] for k in ("pred", "base_pred",
                                                         "changed", "posterior")})


if __name__ == "__main__":
    _demo()
