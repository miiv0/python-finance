import pandas as pd
from dataclasses import dataclass
import math

PERIOD_DAYS = {"weekly": 7, "biweekly": 14, "monthly": 30}
KIND_ORDER = {"income": 0, "bill": 1}
CADENCE_ORDER = {"weekly": 0, "biweekly": 1, "monthly": 2}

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

    @property
    def is_payday(self):
        return self.kind == "income" and self.category == "Income"

    @property
    def level_cv(self):
        return 0 if self.amount_cv < 0.03 else self.amount_cv / math.sqrt(min(self.occurrences, 26))

    @property
    def monthly_amount(self):
        return self.amount if self.cadence == "monthly" else self.amount * 30.4 / self.period_days

@dataclass
class FutureEvent:
    day: int
    date: pd.Timestamp
    key: str
    description: str
    category: str
    channel: str
    amount: float
    amount_cv: float
    kind: str
    source: str
    principal_change: float = 0

    @property
    def is_payday(self):
        return self.kind == "income" and self.category == "Income"

def add(found, history, group, key, kind, cadence, day, amount, cv, needed, last_business_day=False):
    period = PERIOD_DAYS[cadence]
    last = group.iloc[-1]
    last_seen = last["PostedDate"]
    if len(group) < needed:
        return
    if (history.last_date - last_seen).days > 1.5 * period + 3:
        return
    found.append(RecurringItem(
        key, last["Description"], last["Category"], last["Channel"], kind, cadence,
        period, day, last_seen, float(amount), float(cv), len(group), last_business_day,
    ))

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
            for rank, day in enumerate(twice):
                add(found, history, group, f"{description}#{rank}", kind, "monthly", day, amount, cv, needed=6)
            continue
        share7 = ((gaps - 7).abs() <= 1).mean()
        share14 = ((gaps - 14).abs() <= 1).mean()
        if 6 <= med_gap <= 8 and share7 >= 0.75:
            add(found, history, group, description, kind, "weekly", 0, amount, cv, needed=6)
            continue
        if 13 <= med_gap <= 15 and share14 >= 0.75:
            add(found, history, group, description, kind, "biweekly", 0, amount, cv, needed=4)
            continue
        is_payroll = kind == "income" and group["Category"].iloc[0] == "Income"
        if is_payroll and 27 <= med_gap <= 34 and all(d == business_month_end(d) for d in group["PostedDate"]):
            add(found, history, group, description, kind, "monthly", 31, amount, cv, needed=3, last_business_day=True)
            continue
        days = group["PostedDate"].dt.day
        if 27 <= med_gap <= 34 and days.std(ddof=0) <= 2.5:
            add(found, history, group, description, kind, "monthly", round(days.median()), amount, cv, needed=3)
    return sorted(found, key=lambda i: (KIND_ORDER[i.kind], CADENCE_ORDER[i.cadence], i.day_of_month))

def make(item, date, origin):
    return FutureEvent(
        (date - origin).days - 1, date, f"{item.key}@{date:%Y-%m-%d}", item.description,
        item.category, item.channel, item.amount, item.amount_cv, item.kind, "recurring",
    )

def project(items, origin, horizon):
    first = origin + pd.Timedelta(days=1)
    last = origin + pd.Timedelta(days=horizon)
    events = []
    for item in items:
        if item.cadence == "monthly":
            for m in pd.period_range(first, last + pd.DateOffset(months=1), freq="M"):
                if item.last_business_day:
                    date = business_month_end(m.to_timestamp())
                else:
                    date = pd.Timestamp(m.year, m.month, min(item.day_of_month, m.days_in_month))
                if item.is_payday:
                    while date.weekday() >= 5:
                        date = date - pd.Timedelta(days=1)
                if first <= date <= last:
                    events.append(make(item, date, origin))
        else:
            step = pd.Timedelta(days=item.period_days)
            k = math.ceil((first - item.last_seen).days / item.period_days)
            date = item.last_seen + k * step
            while date <= last:
                if date >= first:
                    events.append(make(item, date, origin))
                date = date + step
    return sorted(events, key=lambda e: (e.day, -e.amount))
