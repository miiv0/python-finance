import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from settings import ALERT_CUT, ALERT_CUT_DAYS, ALERT_RESPONSE_RATE

EPS = 1e-9


@dataclass(frozen=True)
class ProductRules:
    courtesy_pay: bool
    od_fee: float
    max_fees_per_day: int
    min_item_for_fee: float
    card_overdraft_opt_in: bool
    nsf_fee: float
    savings_first: bool

    @classmethod
    def from_profile(cls, p):
        return cls(
            bool(p.courtesy_pay), float(p.overdraft_fee), int(p.max_fees_per_day), float(p.min_item_for_fee),
            bool(p.card_overdraft_opt_in), float(p.nsf_fee), bool(p.savings_first),
        )


@dataclass(frozen=True)
class Behaviour:
    alert_threshold: float | None = None
    alert_response_rate: float = ALERT_RESPONSE_RATE
    alert_cut: float = ALERT_CUT
    alert_days: int = ALERT_CUT_DAYS
    spend_factor_if_adhering: float = 1.0
    adherence: float = 1.0


@dataclass
class ReplayInput:
    start_balance: float
    start_savings: float
    events: list
    horizon: int
    everyday: np.ndarray
    alert_u: np.ndarray
    lever_u: np.ndarray
    event_z: np.ndarray
    event_key_index: dict
    rules: ProductRules
    behaviour: Behaviour
    item_level: np.ndarray | None = None
    item_index: dict | None = None
    card_fractions: Sequence | None = None


@dataclass
class ReplayResult:
    paths: np.ndarray
    savings_paths: np.ndarray
    outstanding_principal: np.ndarray
    unpaid_bills: np.ndarray
    fee_count: np.ndarray
    fee_dollars: np.ndarray
    bill_declines: np.ndarray
    card_declined: np.ndarray
    savings_pulled: np.ndarray

    @classmethod
    def empty(cls, n_paths, horizon):
        grid = lambda: np.zeros((n_paths, horizon))
        line = lambda: np.zeros(n_paths)
        return cls(grid(), grid(), grid(), grid(), line(), line(), line(), line(), line())


def money(value):
    return round(value * 100) / 100


def draw(event, z_row, level_row, inp):
    k = inp.event_key_index.get(event.key)
    if event.amount_cv < 0.03 or k is None:
        return event.amount
    cv = min(event.amount_cv, 0.6)
    sigma = math.sqrt(math.log(1 + cv * cv))
    level = 1.0
    item_key = event.key.split("@")[0]
    if level_row is not None and inp.item_index is not None and item_key in inp.item_index:
        level = level_row[inp.item_index[item_key]]
    return event.amount * level * math.exp(sigma * z_row[k] - sigma * sigma / 2)


def validate(inp):
    everyday = np.asarray(inp.everyday)
    n_paths, horizon = len(everyday), inp.horizon
    if n_paths == 0 or horizon <= 0 or everyday.shape != (n_paths, horizon):
        raise ValueError("Replay requires nonempty daily spending paths of length horizon.")
    if not np.isfinite(everyday).all() or (everyday < 0).any():
        raise ValueError("Replay requires finite nonnegative daily spending paths.")
    if not math.isfinite(inp.start_balance) or not math.isfinite(inp.start_savings) or inp.start_savings < 0:
        raise ValueError("Invalid opening account balances.")
    keys = [e.key for e in inp.events]
    if len(set(keys)) != len(keys) or not all(math.isfinite(e.amount) for e in inp.events):
        raise ValueError("Events need unique keys and finite amounts.")
    if inp.card_fractions is not None:
        if len(inp.card_fractions) != n_paths:
            raise ValueError("Card proportions must cover every path.")
        for path in inp.card_fractions:
            if len(path) != horizon:
                raise ValueError("Card proportions must cover every day.")
            for day in path:
                if len(day) == 0 or any(not math.isfinite(v) or v < 0 for v in day) or abs(sum(day) - 1) > 1e-8:
                    raise ValueError("Card proportions must sum to one for every path and day.")


def run(inp):
    validate(inp)
    n_paths, horizon = len(inp.everyday), inp.horizon
    by_day = [[] for _ in range(horizon)]
    for e in inp.events:
        if 0 <= e.day < horizon:
            by_day[e.day].append(e)

    res = ReplayResult.empty(n_paths, horizon)
    r, bh = inp.rules, inp.behaviour

    for p in range(n_paths):
        bal, sav, principal, cut_left, cut_days = float(inp.start_balance), float(inp.start_savings), 0.0, 0.0, 0
        pending = {}
        factor = bh.spend_factor_if_adhering if inp.lever_u[p] < bh.adherence else 1.0
        spend_row = inp.everyday[p].tolist()
        alert_row = inp.alert_u[p].tolist()
        z_row = inp.event_z[p].tolist()
        level_row = inp.item_level[p].tolist() if inp.item_level is not None else None
        bal_row, sav_row, principal_row, unpaid_row = [], [], [], []
        fee_count = fee_dollars = bill_declines = card_declined = savings_pulled = 0.0

        for d in range(horizon):
            fees_today = 0
            due = [x for x in pending.values() if x[2] < 3 and x[0].channel != "Card"]
            for e in by_day[d]:
                amt = money(draw(e, z_row, level_row, inp))
                if amt >= 0:
                    if e.category == "Transfer":
                        if sav + EPS < amt:
                            continue
                        sav = money(sav - amt)
                    bal = money(bal + amt)
                    principal = money(principal + e.principal_change)
                else:
                    due.append((e, -amt, 0))

            def pay(amount, card, transfer):
                nonlocal bal, sav, fees_today, fee_count, fee_dollars, bill_declines, card_declined, savings_pulled
                if amount <= 0:
                    return True
                covered = r.card_overdraft_opt_in if card else r.courtesy_pay
                if r.savings_first and not transfer:
                    gap = max(amount - bal, 0)
                    if covered or bal + sav + EPS >= amount:
                        pull = min(gap, sav)
                        sav = money(sav - pull)
                        bal = money(bal + pull)
                        savings_pulled += pull
                shortfall = amount > bal + EPS
                if shortfall and not covered:
                    if card:
                        card_declined += amount
                    else:
                        bill_declines += 1
                        bal = money(bal - r.nsf_fee)
                        fee_dollars += r.nsf_fee
                    return False
                bal = money(bal - amount)
                if transfer:
                    sav = money(sav + amount)
                if shortfall and amount >= r.min_item_for_fee and fees_today < r.max_fees_per_day:
                    bal = money(bal - r.od_fee)
                    fees_today += 1
                    fee_count += 1
                    fee_dollars += r.od_fee
                return True

            due.sort(key=lambda x: (x[0].channel == "Card", 0 if x[0].channel == "Card" else -x[1]))
            for e, amount, attempts in due:
                if pay(amount, e.channel == "Card", e.category == "Transfer"):
                    pending.pop(e.key, None)
                    principal = money(max(0, principal + e.principal_change))
                elif e.category != "Transfer":
                    pending[e.key] = (e, amount, attempts + 1)

            spend = max(0.0, spend_row[d] * factor)
            if cut_days > 0:
                cut = min(spend, cut_left / cut_days)
                spend -= cut
                cut_left -= cut
                cut_days -= 1

            fractions = inp.card_fractions[p][d] if inp.card_fractions is not None else (1.0,)
            total, allocated = money(spend), 0.0
            last = len(fractions) - 1
            for t, share in enumerate(fractions):
                remaining = money(total - allocated)
                amount = remaining if t == last else min(max(money(total * share), 0), remaining)
                allocated += amount
                pay(amount, True, False)

            if bh.alert_threshold is not None and bal < bh.alert_threshold and cut_days == 0 and alert_row[d] < bh.alert_response_rate:
                cut_left, cut_days = bh.alert_cut, bh.alert_days

            bal_row.append(bal)
            sav_row.append(sav)
            principal_row.append(principal)
            unpaid_row.append(sum(x[1] for x in pending.values()))

        res.paths[p] = bal_row
        res.savings_paths[p] = sav_row
        res.outstanding_principal[p] = principal_row
        res.unpaid_bills[p] = unpaid_row
        res.fee_count[p] = fee_count
        res.fee_dollars[p] = fee_dollars
        res.bill_declines[p] = bill_declines
        res.card_declined[p] = card_declined
        res.savings_pulled[p] = savings_pulled
    return res
