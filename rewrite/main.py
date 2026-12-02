from ledger import load_histories
from recurring import detect

for h in load_histories("data/members_ledger.xlsx"):
    for item in detect(h):
        print(h.member_id, item.key, item.cadence, item.day_of_month, round(item.amount, 2))
