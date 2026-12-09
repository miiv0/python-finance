from dataclasses import dataclass, field, replace

import numpy as np

from levers import join_and
from scenarios import Lever, Method, ScenarioEngine, ScenarioResult, Tier, paired_gain
from settings import ARBITRATION_MARGIN_DAYS, HIGH_CONFIDENCE, MAX_EXTRA_BILL_DECLINES, MIN_BEHAVIOUR_GAIN, SLACK_GOAL_DAYS

ORDER = [Tier.Behaviour, Tier.Product, Tier.Liquidity, Tier.Income]


@dataclass(frozen=True)
class CandidateLog:
    round: int
    lever_id: str
    label: str
    tier: Tier
    method: Method
    median_gain: float
    score_gain: float
    p_positive: float
    accepted: bool
    reason: str


@dataclass
class PlanStep:
    lever: Lever
    score_before: float
    score_after: float
    median_paired_gain: float
    p_positive: float

    @property
    def delta(self):
        return self.score_after - self.score_before


@dataclass
class Plan:
    baseline: ScenarioResult
    final: ScenarioResult
    steps: list[PlanStep] = field(default_factory=list)
    log: list[CandidateLog] = field(default_factory=list)
    status: str = ""
    validation_block: str | None = None
    monthly_surplus: float = 0.0

    def block_recommendation(self, reason):
        self.validation_block = reason
        self.status = f"UNVALIDATED: {reason} {self.status}"

    @property
    def structural_gap(self):
        return self.monthly_surplus < 0

    @property
    def goal_met(self):
        return self.final.summary.lowest_true_slack >= SLACK_GOAL_DAYS

    @property
    def baseline_score(self):
        return self.baseline.summary.lowest_true_slack

    @property
    def final_score(self):
        return self.final.summary.lowest_true_slack

    def waterfall(self):
        parts = [f"{self.baseline_score:.1f} days baseline"]
        parts += [f"{'+' if s.delta >= 0 else ''}{s.delta:.1f} ({s.lever.label})" for s in self.steps]
        parts.append(f"{self.final_score:.1f} days")
        return " → ".join(parts)

    def member_sentence(self):
        if self.validation_block is not None:
            return "No validated recommendation is available. A specialist must review the forecast; scenario results are experimental only."
        b, f = self.baseline.summary, self.final.summary
        gap = -self.monthly_surplus
        if not self.steps:
            if self.baseline_score >= SLACK_GOAL_DAYS:
                return f"You keep about {b.lowest_true_slack:.1f} days of spending in hand even on your tightest day over the next 90 days — no change needed."
            if self.structural_gap:
                return (
                    f"Your usual spending runs about ${gap:,.0f} a month above your income, so moving dates alone cannot fix the tight days "
                    f"(about {b.lowest_true_slack:.1f} days of cushion now); a specialist can go through a budget and other options with you."
                )
            return f"None of the available changes meaningfully lifts your tightest day (about {b.lowest_true_slack:.1f} days of cushion); a specialist can review other options with you."
        what = join_and([s.lever.member_text for s in self.steps])
        fees = ""
        if b.exp_fee_dollars - f.exp_fee_dollars >= 5:
            fees = f", and expected overdraft fees drop from about ${b.exp_fee_dollars:,.0f} to ${f.exp_fee_dollars:,.0f}"
        shortfall = ""
        if not self.goal_met:
            if self.structural_gap:
                shortfall = (
                    f" Because your usual spending runs about ${gap:,.0f} a month above your income, that is still short of the "
                    f"{SLACK_GOAL_DAYS:.0f}-day goal — worth a budget conversation with a specialist."
                )
            else:
                shortfall = f" That is still short of the {SLACK_GOAL_DAYS:.0f}-day goal, so it is worth a conversation with a specialist."
        consent = " (if your landlord agrees)" if any(s.lever.id == "move_rent" for s in self.steps) else ""
        return (
            f"If you {what}{consent}, your tightest day over the next 90 days goes from about {b.lowest_true_slack:.1f} "
            f"to {f.lowest_true_slack:.1f} days of spending in hand{fees}.{shortfall}"
        )


def judge(tier, res, current, gain, p_pos):
    failed = next((g for g in res.state.gates if not g[1]), None)
    if failed:
        return False, f"gate failed ({failed[0]}): {failed[2]}"
    if res.summary.exp_unpaid_bills > current.summary.exp_unpaid_bills + 0.01:
        return False, "increases outstanding unpaid obligations; specialist review required"
    extra_declines = res.summary.exp_bill_declines - current.summary.exp_bill_declines
    if extra_declines > MAX_EXTRA_BILL_DECLINES:
        return False, f"turns fees into ~{extra_declines:.1f} declined bill payments per 90 days — needs a member conversation, not auto-adoption"
    if tier == Tier.Behaviour:
        if gain >= MIN_BEHAVIOUR_GAIN:
            return True, f"behaviour lever adds {gain:+.2f} days"
        return False, f"adds only {gain:+.2f} days (< {MIN_BEHAVIOUR_GAIN:.1f})"
    if gain < ARBITRATION_MARGIN_DAYS:
        return False, f"beats the higher-priority plan by only {gain:+.2f} days (< {ARBITRATION_MARGIN_DAYS:.1f}-day margin)"
    if p_pos < HIGH_CONFIDENCE:
        return False, f"gain positive in only {p_pos:.0%} of futures (< {HIGH_CONFIDENCE:.0%} confidence)"
    return True, f"beats higher-priority plan by {gain:+.2f} days, positive in {p_pos:.0%} of futures"


def decide(engine: ScenarioEngine, catalog):
    baseline = engine.run([])
    plan = Plan(baseline=baseline, final=baseline)
    goal = SLACK_GOAL_DAYS
    if baseline.summary.lowest_true_slack >= goal:
        plan.status = f"Goal already met at baseline ({baseline.summary.lowest_true_slack:.1f} ≥ {goal:.1f} days) — no lever needed."
        return plan

    chosen, current, rnd = [], baseline, 0
    for tier in ORDER:
        if current.summary.lowest_true_slack >= goal:
            break
        for consent_stage in (False, True):
            pool = [l for l in catalog if l.tier == tier and l.surfaced and l.requires_consent == consent_stage]
            while pool and current.summary.lowest_true_slack < goal:
                rnd += 1
                evaluated = []
                for lever in pool:
                    res = engine.run(chosen + [lever])
                    gain_vec = paired_gain(res, current)
                    median = float(np.median(gain_vec))
                    p_pos = float((gain_vec > 1e-9).mean())
                    score_gain = res.summary.lowest_true_slack - current.summary.lowest_true_slack
                    ok, why = judge(tier, res, current, score_gain, p_pos)
                    evaluated.append((lever, res, score_gain, p_pos, ok))
                    plan.log.append(CandidateLog(rnd, lever.id, lever.label, tier, lever.method, median, score_gain, p_pos, False, why))
                acceptable = [e for e in evaluated if e[4]]
                if not acceptable:
                    break
                best = min(acceptable, key=lambda e: (-round(e[2], 2), 0 if e[0].method == Method.Exact else 1))
                lever, res, _, p_pos, _ = best
                idx = max(i for i, entry in enumerate(plan.log) if entry.round == rnd and entry.lever_id == lever.id)
                plan.log[idx] = replace(plan.log[idx], accepted=True, reason="ACCEPTED — " + plan.log[idx].reason)
                gain_vec = paired_gain(res, current)
                plan.steps.append(PlanStep(lever, current.summary.lowest_true_slack, res.summary.lowest_true_slack, float(np.median(gain_vec)), p_pos))
                chosen.append(lever)
                current = res
                pool.remove(lever)

    plan.final = current
    if plan.goal_met:
        plan.status = f"Goal met in tier '{plan.steps[-1].lever.tier.name}' after {len(plan.steps)} lever(s)."
    elif not plan.steps:
        plan.status = "No lever passed the rules; baseline stands."
    else:
        plan.status = "Goal not met; best partial plan shown."
    return plan
