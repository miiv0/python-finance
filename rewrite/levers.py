from dataclasses import replace

from recurring import FutureEvent
from scenarios import Lever, Method, ScenarioState, Tier
from settings import (
    ALERT_CUT, ALERT_RESPONSE_RATE, ALERT_THRESHOLD, ATR_SHARE_OF_SURPLUS, CASH_LOAN_APR,
    CASH_LOAN_MONTHS, CASH_LOAN_PRINCIPAL, DISCRETIONARY_CATEGORIES, HOUSING_CATEGORIES,
    MOVABLE_BILL_CATEGORIES, REFI_APR, REFI_MONTHS, TIGHT_WINDOW_DAYS, TRIM_ADHERENCE, TRIM_CUT,
)


def pct(x):
    return f"{x * 100:.0f}%"


def join_and(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def is_movable(e):
    return e.kind == "bill" and e.category.lower() in MOVABLE_BILL_CATEGORIES


def is_housing(e):
    return e.kind == "bill" and e.category.lower() in HOUSING_CATEGORIES


def payment(principal, apr, months):
    r = apr / 12
    return principal * r / (1 - (1 + r) ** -months)


def mean_daily_everyday(baseline):
    return float(baseline.everyday.mean(axis=1).mean())


def monthly_surplus(baseline):
    income = sum(r.monthly_amount for r in baseline.recurring if r.kind == "income")
    bills = sum(r.monthly_amount for r in baseline.recurring if r.kind == "bill")
    return income + bills - mean_daily_everyday(baseline) * 30.4


def affordability(st, monthly_payment):
    months = st.baseline.horizon / 30.4
    net = sum(e.amount for e in st.events if e.category not in ("Loan proceeds", "Transfer")) / months
    spending = mean_daily_everyday(st.baseline) * 30.4
    after = net - spending
    before = after + monthly_payment
    passed = after > 0 and monthly_payment <= ATR_SHARE_OF_SURPLUS * before
    why = (
        f"candidate monthly surplus after payments ${after:,.0f}; payment ${monthly_payment:,.0f} "
        f"must fit {ATR_SHARE_OF_SURPLUS:.0%} of pre-payment surplus ${before:,.0f}"
    )
    return passed, why


def move_bills_lever(baseline, probe):
    def tight(st, e):
        pay = st.next_payday_after(e.day)
        return is_movable(e) and pay > 0 and pay - e.day <= TIGHT_WINDOW_DAYS

    tight_events = [e for e in baseline.events if tight(probe, e)]
    if not tight_events:
        return None
    cats = list(dict.fromkeys(e.category.lower() for e in tight_events))

    def apply(st):
        for i, e in enumerate(st.events):
            if tight(st, e):
                st.events[i] = st.move_to(e, st.next_payday_after(e.day) + 1)

    return Lever(
        id="move_bills", tier=Tier.Behaviour, method=Method.Exact,
        label=f"Move {' + '.join(cats)} autopay to the day after payday",
        member_text=f"move your {join_and(cats)} autopay to the day after payday",
        apply=apply,
    )


def move_rent_lever(probe, housing):
    def misaligned(st, e):
        prev, nxt = st.prev_payday_on_or_before(e.day), st.next_payday_after(e.day)
        return nxt > 0 and e.day - prev > 2

    if not any(misaligned(probe, e) for e in housing):
        return None
    what = housing[0].category.lower()

    def apply(st):
        for i, e in enumerate(st.events):
            if is_housing(e) and misaligned(st, e):
                st.events[i] = st.move_to(e, st.next_payday_after(e.day) + 1)

    return Lever(
        id="move_rent", tier=Tier.Behaviour, method=Method.Exact,
        label=f"Ask to move the {what} due date to the day after payday",
        member_text=f"ask your landlord to move the {what} due date to the day after payday",
        caveat="Needs the landlord's or lender's agreement; if they refuse, this lever is unavailable.",
        requires_consent=True, apply=apply,
    )


def alerts_lever():
    def apply(st):
        st.behaviour = replace(st.behaviour, alert_threshold=ALERT_THRESHOLD)

    return Lever(
        id="alerts", tier=Tier.Behaviour, method=Method.Learned,
        label=f"Turn on low-balance alert at ${ALERT_THRESHOLD:,.0f}",
        member_text=f"turn on a low-balance alert at ${ALERT_THRESHOLD:,.0f}",
        caveat=f"Learned: assumes {pct(ALERT_RESPONSE_RATE)} of alerts lead to a ~${ALERT_CUT:,.0f} cut (Occlet's illustrative figure).",
        apply=apply,
    )


def trim_lever(baseline):
    shares = [(k, v) for k, v in baseline.series.category_share.items() if k.lower() in DISCRETIONARY_CATEGORIES]
    if not shares:
        return None
    top, share = max(shares, key=lambda kv: kv[1])
    if share < 0.05:
        return None
    factor = 1 - share * TRIM_CUT
    name = top.lower()

    def apply(st):
        st.behaviour = replace(
            st.behaviour,
            spend_factor_if_adhering=st.behaviour.spend_factor_if_adhering * factor,
            adherence=TRIM_ADHERENCE,
        )

    return Lever(
        id=f"trim_{name}", tier=Tier.Behaviour, method=Method.Learned,
        label=f"Trim {name} by {pct(TRIM_CUT)} ({pct(share)} of everyday spend)",
        member_text=f"spend about {pct(TRIM_CUT)} less on {name}",
        caveat=f"Learned: assumes {pct(TRIM_ADHERENCE)} of members stick to it.",
        apply=apply,
    )


def savings_first_lever():
    def apply(st):
        st.rules = replace(st.rules, savings_first=True)

    return Lever(
        id="savings_first", tier=Tier.Product, method=Method.Exact,
        label="Switch on savings-first overdraft order",
        member_text="let your savings cover a shortfall before any overdraft fee",
        apply=apply,
    )


def no_fee_lever():
    def apply(st):
        st.rules = replace(st.rules, courtesy_pay=False, nsf_fee=0.0)

    return Lever(
        id="no_fee_account", tier=Tier.Product, method=Method.Exact,
        label="Fee-free account without courtesy pay",
        member_text="switch to the fee-free account",
        caveat="Fees can turn into declined payments — shown side by side.",
        apply=apply,
    )


def cash_loan_lever(baseline):
    principal = CASH_LOAN_PRINCIPAL
    pay = payment(principal, CASH_LOAN_APR, CASH_LOAN_MONTHS)

    def apply(st):
        st.events.append(FutureEvent(
            0, baseline.date_at(0), "loan_proceeds", "CU PERSONAL LOAN PROCEEDS", "Loan proceeds",
            "Internal", principal, 0.0, "income", "scenario", principal_change=principal,
        ))
        owed, r, paid = principal, CASH_LOAN_APR / 12, 0
        for d in range(baseline.horizon):
            date = baseline.date_at(d)
            if date.day == 10 and d >= 14 and paid < CASH_LOAN_MONTHS:
                principal_paid = min(owed, pay - owed * r)
                owed -= principal_paid
                paid += 1
                st.events.append(FutureEvent(
                    d, date, f"loan_pmt@{date:%Y-%m-%d}", "CU PERSONAL LOAN PMT", "Loan payment",
                    "Internal", -pay, 0.0, "bill", "scenario", principal_change=-principal_paid,
                ))
        st.extra_daily_spend += pay / 30.4

    return Lever(
        id="cash_loan", tier=Tier.Liquidity, method=Method.Exact,
        label=f"${principal:,.0f} personal loan, {CASH_LOAN_MONTHS} mo @ {CASH_LOAN_APR * 100:.2f}% (${pay:,.0f}/mo)",
        member_text=f"take a ${principal:,.0f} credit-union loan",
        caveat="Borrowed principal is excluded from TRUE slack; repayments count as spending.",
        apply=apply, gate=lambda st: affordability(st, pay),
    )


def refinance_lever(baseline, card):
    debt = baseline.profile.external_card_debt
    old_pay = -card.amount
    new_pay = payment(debt, REFI_APR, REFI_MONTHS)

    def apply(st):
        for i, e in enumerate(st.events):
            if e.description == card.description:
                st.events[i] = replace(
                    e, description="CU CONSOLIDATION LOAN PMT", category="Loan payment", amount=-new_pay, amount_cv=0.0,
                )
        st.extra_daily_spend += (new_pay - old_pay) / 30.4

    def gate(st):
        if new_pay >= old_pay:
            return False, "refinance does not lower the payment"
        return affordability(st, new_pay)

    return Lever(
        id="refinance_card", tier=Tier.Liquidity, method=Method.Exact,
        label=(
            f"Refinance ${debt:,.0f} card debt ({baseline.profile.external_card_apr * 100:.2f}% APR) into a "
            f"{REFI_MONTHS}-mo CU loan @ {REFI_APR * 100:.2f}%: ${old_pay:,.0f} → ${new_pay:,.0f}/mo"
        ),
        member_text=f"move your ${debt:,.0f} credit-card balance to a lower-rate credit-union loan",
        caveat="Debt conversion (Form 2): no new cash, so nothing is added to the balance; only the payment changes.",
        apply=apply, gate=gate,
    )


def scale_paydays(factor, from_day):
    def apply(st):
        for i, e in enumerate(st.events):
            if e.is_payday and e.day >= from_day:
                st.events[i] = replace(e, amount=e.amount * factor)

    return apply


def build_catalog(baseline):
    levers, notes = [], []
    probe = ScenarioState(baseline)

    lever = move_bills_lever(baseline, probe)
    if lever:
        levers.append(lever)
    else:
        notes.append("move_bills: no movable bill falls within 5 days before a payday.")

    housing = [e for e in baseline.events if is_housing(e)]
    lever = move_rent_lever(probe, housing)
    if lever:
        levers.append(lever)
    elif housing:
        notes.append("move_rent: housing payment already falls within 2 days after a payday.")

    if baseline.profile.low_balance_alert:
        notes.append("alerts: already active — its effect is already in the member's history, so it is not offered again.")
    else:
        levers.append(alerts_lever())

    lever = trim_lever(baseline)
    if lever:
        levers.append(lever)

    if not baseline.rules.savings_first and baseline.start_savings > 0:
        levers.append(savings_first_lever())
    else:
        notes.append("savings_first: already on." if baseline.rules.savings_first else "savings_first: no savings balance to draw on.")

    if baseline.rules.courtesy_pay:
        levers.append(no_fee_lever())

    levers.append(cash_loan_lever(baseline))
    card = next((r for r in baseline.recurring if r.kind == "bill" and r.category == "Card payment"), None)
    if card and baseline.profile.external_card_debt > 0:
        levers.append(refinance_lever(baseline, card))
    else:
        notes.append("refinance: no outside credit-card debt on file.")

    levers.append(Lever(
        id="income_up_10", tier=Tier.Income, method=Method.Exact,
        label="Income +10% from day 15 (e.g. extra hours)",
        member_text="add about 10% to your pay (for example extra hours)",
        apply=scale_paydays(1.10, 15),
    ))
    levers.append(Lever(
        id="stress_income_-20", tier=Tier.Income, method=Method.Exact, surfaced=False,
        label="STRESS TEST: income −20% (member-agreed, never recommended)",
        member_text="", caveat="Stress test only.",
        apply=scale_paydays(0.80, 0),
    ))
    return levers, notes
