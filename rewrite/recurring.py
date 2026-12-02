import pandas as pd
from dataclasses import dataclass
import math

def find_candidates(history):
    rows = history.rows
    rows = rows[rows["Account"] == "CHK"]
    rows = rows[~rows["Category"].isin(["Fee", "Loan proceeds"])]
    candidates = []
    for description, group in rows.groupby("Description"):
        if len(group) < 3:
            continue
        all_pos = (group["Amount"] > 0).all()
        all_neg = (group["Amount"] < 0).all()    
        if not all_pos and not all_neg:
            continue
        kind = "income" if all_pos else "bill"
        candidates.append((description, kind, group)) 
    return candidates

def group_stats(group):
    gaps = group["PostedDate"].diff().dt.days.dropna()
    med_gap = gaps.median()
    amounts = group["Amount"]
    recent = amounts.tail(26)
    cv = recent.std(ddof=0) / abs(recent.mean())
    amount = amounts.tail(6).median() if cv < 0.03 else recent.mean()
    return gaps, med_gap, cv, amount

def full_month_window(history):
    first, last = history.first_date, history.last_date
    if first.day == 1:
        start = first
    else:
        start = first.replace(day=1) + pd.DateOffset(months=1)
    if (last + pd.Timedelta(days=1)).day == 1:
        end = last
    else:
        end = last.replace(day=1) - pd.Timedelta(days=1)
    months = max(0, (end.year - start.year) * 12 + end.month - start.month + 1)
    return start, end, months

def twice_monthly_days(group, full_start, full_end, full_months):
    dates = group["PostedDate"]
    in_full = group[(dates >= full_start) & (dates <= full_end)]
    month = in_full["PostedDate"].dt.to_period("M")
    size = in_full.groupby(month)["PostedDate"].transform("size")
    two = in_full[size == 2]
    two_month = two["PostedDate"].dt.to_period("M")
    if full_months < 2 or month.nunique() < 2 or two_month.nunique() < 0.8 * full_months:
        return None
    rank = two.groupby(two_month).cumcount()
    days = two["PostedDate"].dt.day
    r0, r1 = days[rank == 0], days[rank == 1]
    if r0.std(ddof=0) > 2.5 or r1.std(ddof=0) > 2.5:
        return None
    return round(r0.median()), round(r1.median())

def business_month_end(ts):
    d = ts.replace(day=ts.days_in_month)
    while d.weekday() >= 5:
        d = d - pd.Timedelta(days=1)
    return d

def detect(history):
    found = []
    full_start, full_end, full_months = full_month_window(history)
    for description, kind, group in find_candidates(history):
        gaps, med_gap, cv, amount = group_stats(group)
        if cv > 0.40:
            continue
        twice = twice_monthly_days(group, full_start, full_end, full_months)
        if twice:
            for day in twice:
                found.append({
                    "description": description,
                    "kind": kind,
                    "cadence": "monthly",
                    "day": day,
                    "amount": amount,
                })
            continue
        share7 = ((gaps - 7).abs() <= 1).mean()
        share14 = ((gaps - 14).abs() <= 1).mean()
        if 6 <= med_gap <= 8 and share7 >= 0.75:
            found.append({
                "description": description,
                "kind": kind,
                "cadence": "weekly",
                "day": 0,
                "amount": amount,
            })
            continue
        if 13 <= med_gap <= 15 and share14 >= 0.75:
            found.append({
                "description": description,
                "kind": kind,
                "cadence": "biweekly",
                "day": 0,
                "amount": amount,
            })
            continue
        is_payroll = kind == "income" and group["Category"].iloc[0] == "Income"
        if is_payroll and 27 <= med_gap <= 34 and all(d == business_month_end(d) for d in group["PostedDate"]):
            found.append({
                "description": description,
                "kind": kind,
                "cadence": "monthly",
                "day": 31,
                "amount": amount,
                "last_business_day": True,
            })
            continue
        days = group["PostedDate"].dt.day
        if 27 <= med_gap <= 34 and days.std(ddof=0) <= 2.5:
            found.append({
                "description": description,
                "kind": kind,
                "cadence": "monthly",
                "day": round(days.median()),
                "amount": amount,
            })
    return found

@dataclass
class RecurringItem:
    key: str
    description: str
    category: str
    channel: str
    kind: str
    cadence: str
    period_days: int
    day_of_month: int
    last_seen: pd.Timestamp
    amount: float
    amount_cv: float
    occurrences: int
    last_business_day: bool = False
    
