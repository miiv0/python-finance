from dataclasses import dataclass

import pandas as pd

from settings import HEALTHY_BALANCE, RESIDUAL_LOOKBACK_DAYS, SPEND_WINDOW_DAYS

EXCLUDED_CATEGORIES = {"Fee", "Transfer"}


@dataclass
class EverydaySeries:
    start: pd.Timestamp
    posted: pd.Series
    imputed: pd.Series
    healthy: pd.Series
    category_share: dict

    def __len__(self):
        return len(self.posted)

    def trailing_mean(self, days):
        recent = self.imputed.tail(days)
        return 0.0 if len(recent) == 0 else float(recent.mean())


def checking_rows(history):
    return history.rows[history.rows["Account"] == "CHK"]


def everyday_rows(history, recurring):
    recurring_descriptions = {item.description for item in recurring}
    chk = checking_rows(history)
    keep = (
        (chk["Amount"] < 0)
        & ~chk["Category"].isin(EXCLUDED_CATEGORIES)
        & ~chk["Description"].isin(recurring_descriptions)
    )
    return chk[keep]


def posted_series(history, rows):
    days = history.chk.index
    return (-rows["Amount"]).groupby(rows["PostedDate"]).sum().reindex(days, fill_value=0.0)


def healthy_series(history):
    days = history.chk.index
    chk = checking_rows(history)
    day0_net = chk.loc[chk["PostedDate"] == days[0], "Amount"].sum()
    start_of_day = history.chk.shift(1)
    start_of_day.iloc[0] = history.chk.iloc[0] - day0_net
    return start_of_day >= HEALTHY_BALANCE


def impute(posted, healthy):
    weekend = posted.index.day_of_week >= 5
    imputed = posted.copy()
    for i in range(len(posted)):
        if healthy.iloc[i]:
            continue
        same = []
        any_type = []
        for j in range(max(0, i - 60), i):
            if not healthy.iloc[j]:
                continue
            any_type.append(posted.iloc[j])
            if weekend[j] == weekend[i]:
                same.append(posted.iloc[j])
        if len(same) >= 4:
            imputed.iloc[i] = sum(same) / len(same)
        elif any_type:
            imputed.iloc[i] = sum(any_type) / len(any_type)
    return imputed


def category_shares(history, rows):
    cutoff = history.last_date - pd.Timedelta(days=RESIDUAL_LOOKBACK_DAYS)
    recent = rows[rows["PostedDate"] > cutoff]
    by_category = (-recent["Amount"]).groupby(recent["Category"]).sum()
    total = by_category.sum()
    if total <= 0:
        return {category: 0.0 for category in by_category.index}
    return (by_category / total).to_dict()


def build_everyday(history, recurring):
    rows = everyday_rows(history, recurring)
    posted = posted_series(history, rows)
    healthy = healthy_series(history)
    imputed = impute(posted, healthy)
    return EverydaySeries(history.first_date, posted, imputed, healthy, category_shares(history, rows))


def average_daily_spend(history):
    window = min(SPEND_WINDOW_DAYS, len(history.chk))
    start = history.last_date - pd.Timedelta(days=window - 1)
    chk = checking_rows(history)
    outflows = chk[(chk["PostedDate"] >= start) & (chk["Amount"] < 0) & (chk["Category"] != "Transfer")]
    return max(-outflows["Amount"].sum() / window, 1.0)
