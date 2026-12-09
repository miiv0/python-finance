from dataclasses import dataclass

import numpy as np

from settings import REPORT_HORIZONS


@dataclass
class SlackSummary:
    q10: np.ndarray
    q50: np.ndarray
    q90: np.ndarray
    ads: float
    denominator: float
    path_lowest_true_slack: np.ndarray
    lowest_true_slack: float
    lowest_true_slack_p10: float
    lowest_q50_day: int
    lowest_q50_slack: float
    headline: dict[int, float]
    true_slack: dict[int, float]
    risk_days: int
    p_overdraft: float
    exp_fees: float
    exp_fee_dollars: float
    exp_bill_declines: float
    exp_card_declined: float
    exp_savings_pulled: float
    exp_unpaid_bills: float


def summarize(result, ads, extra_daily_spend=0.0):
    paths = result.paths
    horizon = paths.shape[1]
    denom = max(ads + extra_daily_spend, 1.0)
    q10, q50, q90 = np.percentile(paths, [10, 50, 90], axis=0)
    net = paths - result.outstanding_principal
    path_lowest = net.min(axis=1) / denom
    headline = {}
    true_slack = {}
    for h in REPORT_HORIZONS:
        if h <= horizon:
            headline[h] = float(q50[h - 1] / ads)
            true_slack[h] = float(np.median(net[:, h - 1]) / denom)
    low_day = int(q50.argmin())
    return SlackSummary(
        q10=q10, q50=q50, q90=q90, ads=ads, denominator=denom,
        path_lowest_true_slack=path_lowest,
        lowest_true_slack=float(np.median(path_lowest)),
        lowest_true_slack_p10=float(np.percentile(path_lowest, 10)),
        lowest_q50_day=low_day,
        lowest_q50_slack=float(q50[low_day] / ads),
        headline=headline,
        true_slack=true_slack,
        risk_days=int((q10 < 0).sum()),
        p_overdraft=float((paths.min(axis=1) < 0).mean()),
        exp_fees=float(result.fee_count.mean()),
        exp_fee_dollars=float(result.fee_dollars.mean()),
        exp_bill_declines=float(result.bill_declines.mean()),
        exp_card_declined=float(result.card_declined.mean()),
        exp_savings_pulled=float(result.savings_pulled.mean()),
        exp_unpaid_bills=float(result.unpaid_bills[:, -1].mean()),
    )
