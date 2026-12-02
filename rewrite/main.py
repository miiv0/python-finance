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
