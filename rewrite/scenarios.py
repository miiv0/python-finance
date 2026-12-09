from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum
from typing import Callable

from replay import Behaviour, ProductRules, ReplayResult, run
from slack import SlackSummary, summarize


class Tier(IntEnum):
    Behaviour = 1
    Product = 2
    Liquidity = 3
    Income = 4


class Method(Enum):
    Exact = "Exact"
    Learned = "Learned"


@dataclass(eq=False)
class Lever:
    id: str
    label: str
    member_text: str
    tier: Tier
    method: Method
    apply: Callable[["ScenarioState"], None]
    gate: Callable[["ScenarioState"], tuple[bool, str]] | None = None
    surfaced: bool = True
    requires_consent: bool = False
    caveat: str = ""


class ScenarioState:
    def __init__(self, baseline):
        self.baseline = baseline
        self.events = list(baseline.events)
        self.rules: ProductRules = baseline.rules
        self.behaviour: Behaviour = baseline.behaviour
        self.extra_daily_spend = 0.0
        self.notes: list[str] = []
        self.gates: list[tuple[str, bool, str]] = []

    def next_payday_after(self, day):
        days = [e.day for e in self.events if e.is_payday and e.day > day]
        return min(days) if days else -1

    def prev_payday_on_or_before(self, day):
        days = [e.day for e in self.events if e.is_payday and e.day <= day]
        return max(days) if days else -999

    def move_to(self, event, new_day):
        new_day = min(max(new_day, 0), self.baseline.horizon - 1)
        return replace(event, day=new_day, date=self.baseline.date_at(new_day))


@dataclass
class ScenarioResult:
    levers: list[Lever]
    summary: SlackSummary
    result: ReplayResult
    state: ScenarioState

    @property
    def key(self):
        return "baseline" if not self.levers else " + ".join(lever.id for lever in self.levers)

    @property
    def gates_pass(self):
        return all(passed for _, passed, _ in self.state.gates)


@dataclass
class ScenarioEngine:
    baseline: object
    cache: dict = field(default_factory=dict)

    def run(self, levers):
        key = "+".join(lever.id for lever in levers)
        if self.baseline.compute_hash() != self.baseline.frozen_hash:
            raise RuntimeError("The frozen baseline was modified — scenarios must only edit copies.")
        if key in self.cache:
            return self.cache[key]
        st = ScenarioState(self.baseline)
        for lever in levers:
            lever.apply(st)
        for lever in levers:
            if lever.gate is not None:
                passed, why = lever.gate(st)
                st.gates.append((lever.id, passed, why))
        events = sorted(st.events, key=lambda e: (e.day, -e.amount))
        result = run(self.baseline.replay_input(events=events, rules=st.rules, behaviour=st.behaviour))
        res = ScenarioResult(list(levers), summarize(result, self.baseline.ads, st.extra_daily_spend), result, st)
        self.cache[key] = res
        return res


def paired_gain(after, before):
    return after.summary.path_lowest_true_slack - before.summary.path_lowest_true_slack
