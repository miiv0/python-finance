import numpy as np

from everyday import average_daily_spend, build_everyday
from forecast import BootstrapForecaster, sample_member
from ledger import load_histories
from recurring import detect, project

forecaster = BootstrapForecaster()

for h in load_histories("data/members_ledger.xlsx"):
    items = detect(h)
    for item in items:
        print(h.member_id, item.key, item.cadence, item.day_of_month, round(item.amount, 2))
    events = project(items, h.last_date, 35)
    print(f"{h.member_id}: {len(events)} events in the next 35 days")
    for e in events:
        print("  ", e.day, f"{e.date:%Y-%m-%d}", e.key, round(e.amount, 2))
    series = build_everyday(h, items)
    top = sorted(series.category_share.items(), key=lambda kv: -kv[1])[:3]
    print(
        f"{h.member_id}: everyday days={len(series)}",
        f"posted={series.posted.sum():.2f}",
        f"unhealthy={(~series.healthy).sum()}",
        f"imputed={series.imputed.sum():.2f}",
        f"trailing90={series.trailing_mean(90):.2f}",
        f"ads={average_daily_spend(h):.2f}",
        {k: round(v, 3) for k, v in top},
    )
    ctx, paths = sample_member(h, h.last_date, forecaster)
    totals = paths.sum(axis=1)
    p10, p50, p90 = np.percentile(totals, [10, 50, 90])
    print(
        f"{h.member_id}: forecast paths={paths.shape[0]} days={paths.shape[1]}",
        f"start={ctx.start_balance:.2f}",
        f"daily_mean={paths.mean():.2f}",
        f"90d_spend p10={p10:.0f} p50={p50:.0f} p90={p90:.0f}",
    )
