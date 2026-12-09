from everyday import average_daily_spend, build_everyday
from ledger import load_histories
from recurring import detect, project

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
