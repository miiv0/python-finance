from dataclasses import dataclass

from baseline import Baseline, build_baseline
from ledger import MemberHistory
from levers import build_catalog, monthly_surplus
from recommender import Plan, decide
from scenarios import Lever, ScenarioEngine, ScenarioResult


@dataclass
class MemberRun:
    member: MemberHistory
    baseline: Baseline
    catalog: list[Lever]
    notes: list[str]
    singles: list[ScenarioResult]
    base_result: ScenarioResult
    plan: Plan


def run_member(member, forecaster, origin):
    baseline = build_baseline(member, origin, forecaster)
    engine = ScenarioEngine(baseline)
    catalog, notes = build_catalog(baseline)
    base_result = engine.run([])
    singles = [engine.run([lever]) for lever in catalog]
    plan = decide(engine, catalog)
    plan.monthly_surplus = monthly_surplus(baseline)
    if plan.structural_gap:
        plan.status += f" Structural gap: typical spending exceeds income by ${-plan.monthly_surplus:,.0f}/month."
    return MemberRun(member, baseline, catalog, notes, singles, base_result, plan)
