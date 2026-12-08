"""Phase 4: turn *computed* statistical observations into ranked, testable hypotheses.

Observation = what the data showed (numbers computed in Python).
Hypothesis  = a claim about the wider population that still has to be validated.
An optional LLM may reword the rationale but never supplies numbers.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable

import pandas as pd


@dataclass
class Hypothesis:
    key: str
    statement: str
    observation: str
    variables: list[str]
    test_type: str
    effect: float
    effect_name: str
    direction: str
    n: int
    p_adj: float
    testability: float
    novelty: float
    priority: float
    rationale: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _size_label(effect: float, name: str) -> str:
    e = abs(effect)
    cuts = (0.01, 0.06, 0.14) if name == "eta_squared" else (0.1, 0.3, 0.5)
    return "negligible" if e < cuts[0] else "small" if e < cuts[1] else "medium" if e < cuts[2] else "large"


def hypothesis_key(test_type: str, variables: list[str]) -> str:
    return f"{test_type}|" + "|".join(sorted(variables))


def generate_hypotheses(
    patterns: pd.DataFrame,
    df: pd.DataFrame,
    top_k: int = 10,
    focus: str | None = None,
    weights: dict[str, float] | None = None,
    llm: Callable[[str], str] | None = None,
) -> list[Hypothesis]:
    """Rank significant patterns by effect size x testability x novelty x learned strategy weight."""
    if patterns.empty:
        return []
    sig = patterns[patterns["significant"]]
    out: list[Hypothesis] = []
    for r in sig.itertuples():
        a, b = r.var_a, r.var_b
        miss = float(df[[a, b]].isna().any(axis=1).mean())
        testability = round(min(1.0, r.n / 300) * (1 - miss), 3)
        redundant = r.effect_name == "spearman_rho" and abs(r.effect) >= 0.95
        novelty = 0.2 if redundant else 1.0
        w = (weights or {}).get(r.test, 1.0)
        boost = 1.5 if focus and focus in (a, b) else 1.0
        priority = round(min(abs(r.effect), 1.0) * testability * novelty * w * boost, 4)
        d = f" ({r.direction})" if r.direction != "n/a" else ""
        obs = (f"In exploratory data (n={r.n}), {a} and {b} are associated{d}: {r.test}, "
               f"{r.effect_name}={r.effect:.3f}, BH-adjusted p={r.p_adj:.3g}.")
        stmt = (f"{a} and {b} are statistically associated in the wider population"
                f"{' with a ' + r.direction + ' monotonic trend' if r.direction != 'n/a' else ''}. "
                "(Association only; no causal claim.)")
        why = (f"Effect is {_size_label(r.effect, r.effect_name)}; testability {testability}"
               f"{'; near-perfect correlation suggests redundancy or a derived column' if redundant else ''}"
               f"{'; relates to the research target' if boost > 1 else ''}.")
        if llm:
            try:
                why += " LLM note: " + llm(
                    "Reword in two sentences why this hypothesis is worth testing. Use ONLY facts given, add no "
                    f"numbers.\nObservation: {obs}\nWhy: {why}").strip()
            except Exception:  # LLM is optional; never block the pipeline
                pass
        out.append(Hypothesis(hypothesis_key(r.test, [a, b]), stmt, obs, [a, b], r.test, float(r.effect),
                              r.effect_name, r.direction, int(r.n), float(r.p_adj), testability, novelty,
                              priority, why))
    return sorted(out, key=lambda h: h.priority, reverse=True)[:top_k]
