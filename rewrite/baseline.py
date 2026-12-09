import hashlib
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from everyday import EverydaySeries
from forecast import build_context, stable_seed
from ledger import MemberHistory
from recurring import FutureEvent, RecurringItem
from replay import Behaviour, ProductRules, ReplayInput, ReplayResult, run
from settings import HEALTHY_BALANCE, HORIZON, PATHS, RESIDUAL_LOOKBACK_DAYS, SEED
from slack import SlackSummary, summarize


@dataclass
class Baseline:
    history: MemberHistory
    origin: pd.Timestamp
    horizon: int
    forecaster: str
    forecaster_version: str
    seed: int
    start_balance: float
    start_savings: float
    ads: float
    recurring: list[RecurringItem]
    events: list[FutureEvent]
    series: EverydaySeries
    everyday: np.ndarray
    card_fractions: tuple
    alert_u: np.ndarray
    lever_u: np.ndarray
    event_z: np.ndarray
    event_key_index: dict
    item_level: np.ndarray
    item_index: dict
    rules: ProductRules
    behaviour: Behaviour
    result: ReplayResult
    summary: SlackSummary
    frozen_hash: str = ""

    @property
    def profile(self):
        return self.history.profile

    @property
    def paths(self):
        return len(self.everyday)

    def date_at(self, day):
        return self.origin + pd.Timedelta(days=day + 1)

    def replay_input(self, **changes):
        base = ReplayInput(
            self.start_balance, self.start_savings, self.events, self.horizon, self.everyday,
            self.alert_u, self.lever_u, self.event_z, self.event_key_index, self.rules,
            self.behaviour, self.item_level, self.item_index, self.card_fractions,
        )
        return replace(base, **changes)

    def compute_hash(self):
        h = hashlib.sha256()
        for arr in (self.everyday, self.alert_u, self.lever_u, self.event_z, self.item_level):
            h.update(np.ascontiguousarray(arr).tobytes())
        h.update(str(hash(self.card_fractions)).encode())
        meta = (
            self.origin, self.horizon, self.forecaster, self.forecaster_version, self.seed,
            self.start_balance, self.start_savings, self.ads, self.events, self.rules, self.behaviour,
            self.profile, self.recurring, sorted(self.series.category_share.items()),
            sorted(self.event_key_index.items()), sorted(self.item_index.items()),
        )
        h.update(repr(meta).encode())
        return h.hexdigest()[:16]


def checking_eod(history, date):
    i = (date - history.first_date).days
    i = min(max(i, 0), len(history.chk) - 1)
    return float(history.chk.iloc[i])


def ticket_days(history, recurring, origin):
    names = {item.description for item in recurring}
    rows = history.rows
    start = origin - pd.Timedelta(days=RESIDUAL_LOOKBACK_DAYS - 1)
    cards = rows[
        (rows["Account"] == "CHK") & (rows["Amount"] < 0) & (rows["Channel"] == "Card")
        & ~rows["Description"].isin(names) & (rows["PostedDate"] >= start)
    ]
    days = []
    for date, group in cards.groupby("PostedDate"):
        if checking_eod(history, date - pd.Timedelta(days=1)) < HEALTHY_BALANCE:
            continue
        amounts = -group["Amount"].to_numpy()
        days.append(tuple(amounts / amounts.sum()))
    return days or [(1.0,)]


def build_baseline(member, origin, forecaster, horizon=HORIZON, paths=PATHS, seed=SEED):
    ctx = build_context(member, origin, horizon)
    h, recurring, events = ctx.history, ctx.recurring, ctx.events
    origin_text = f"{origin:%Y-%m-%d}"

    rng = np.random.default_rng(stable_seed(seed, member.member_id, origin_text, forecaster.name))
    everyday = forecaster.sample_paths(ctx, horizon, paths, rng)
    alert_u = rng.random((paths, horizon))
    lever_u = rng.random(paths)
    event_key_index = {e.key: i for i, e in enumerate(events)}
    event_z = rng.standard_normal((paths, len(events)))
    level_cv = np.array([item.level_cv for item in recurring])
    item_level = np.exp(level_cv * rng.standard_normal((paths, len(recurring))) - level_cv ** 2 / 2)
    item_index = {item.key: i for i, item in enumerate(recurring)}

    tickets = ticket_days(h, recurring, origin)
    ticket_rng = np.random.default_rng(stable_seed(seed, member.member_id, origin_text, "tickets-v1"))
    picks = ticket_rng.integers(len(tickets), size=(paths, horizon))
    card_fractions = tuple(tuple(tickets[i] for i in row) for row in picks)

    start_savings = float(h.sav.iloc[-1])
    rules = ProductRules.from_profile(h.profile)
    behaviour = Behaviour()
    result = run(ReplayInput(
        ctx.start_balance, start_savings, events, horizon, everyday, alert_u, lever_u,
        event_z, event_key_index, rules, behaviour, item_level, item_index, card_fractions,
    ))
    baseline = Baseline(
        history=h, origin=origin, horizon=horizon, forecaster=forecaster.name,
        forecaster_version=forecaster.version, seed=seed, start_balance=ctx.start_balance,
        start_savings=start_savings, ads=ctx.average_daily_spend, recurring=recurring,
        events=events, series=ctx.series, everyday=everyday, card_fractions=card_fractions,
        alert_u=alert_u, lever_u=lever_u, event_z=event_z, event_key_index=event_key_index,
        item_level=item_level, item_index=item_index, rules=rules, behaviour=behaviour,
        result=result, summary=summarize(result, ctx.average_daily_spend),
    )
    baseline.frozen_hash = baseline.compute_hash()
    return baseline


def explain_dip(baseline):
    s = baseline.summary
    low = s.lowest_q50_day
    bills = [
        f"{e.category.lower()} ${-e.amount:,.0f} on {e.date:%b %d}"
        for e in baseline.events
        if low - 6 <= e.day <= low and e.amount < 0
    ]
    next_pay = next((e for e in baseline.events if e.day > low and e.is_payday), None)
    recover = f" Payday on {next_pay.date:%b %d} brings it back." if next_pay else ""
    pulls = ", ".join(bills) if bills else "everyday spending"
    return (
        f"Your balance is likely lowest on {baseline.date_at(low):%b %d} "
        f"(about ${s.q50[low]:,.0f}, {s.lowest_q50_slack:.1f} days of spending). "
        f"What pulls it down: {pulls}.{recover}"
    )
