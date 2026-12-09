import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from everyday import EverydaySeries, average_daily_spend, build_everyday
from ledger import MemberHistory
from recurring import FutureEvent, RecurringItem, detect, project
from settings import HORIZON, PATHS, RESIDUAL_LOOKBACK_DAYS, SEED


@dataclass
class ForecastContext:
    history: MemberHistory
    recurring: list[RecurringItem]
    events: list[FutureEvent]
    series: EverydaySeries
    origin: pd.Timestamp
    start_balance: float
    average_daily_spend: float


def build_context(member, origin, horizon=HORIZON):
    h = member.up_to(origin)
    recurring = detect(h)
    events = project(recurring, origin, horizon)
    series = build_everyday(h, recurring)
    return ForecastContext(h, recurring, events, series, origin, float(h.chk.iloc[-1]), average_daily_spend(h))


def stable_seed(*parts):
    text = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


class BootstrapForecaster:
    name = "Bootstrap"
    version = "bootstrap-1.0"

    def fit(self, universe, cutoff):
        pass

    def pools(self, series):
        window = slice(max(0, len(series) - RESIDUAL_LOOKBACK_DAYS), len(series))
        posted = series.posted.iloc[window]
        healthy = series.healthy.iloc[window]
        weekend = posted.index.day_of_week >= 5
        weekday_pool = posted[healthy & ~weekend].to_numpy()
        weekend_pool = posted[healthy & weekend].to_numpy()
        if len(weekday_pool) < 5:
            weekday_pool = series.imputed.iloc[window].to_numpy()
        if len(weekend_pool) < 2:
            weekend_pool = weekday_pool
        return weekday_pool, weekend_pool

    def moods(self, series):
        window = slice(max(0, len(series) - RESIDUAL_LOOKBACK_DAYS), len(series))
        imputed = series.imputed.iloc[window]
        overall = imputed.mean()
        rolling = imputed.rolling(30).mean().iloc[29::7]
        moods = (rolling / overall).to_numpy() if overall > 0 else np.ones(len(rolling))
        if len(moods) < 4:
            moods = np.array([1.0])
        return moods

    def sample_paths(self, ctx, horizon, n_paths, rng):
        weekday_pool, weekend_pool = self.pools(ctx.series)
        moods = self.moods(ctx.series)
        future_days = pd.date_range(ctx.origin + pd.Timedelta(days=1), periods=horizon)
        future_weekend = future_days.day_of_week >= 5
        mood = moods[rng.integers(len(moods), size=n_paths)]
        weekday_draws = weekday_pool[rng.integers(len(weekday_pool), size=(n_paths, horizon))]
        weekend_draws = weekend_pool[rng.integers(len(weekend_pool), size=(n_paths, horizon))]
        draws = np.where(future_weekend, weekend_draws, weekday_draws)
        return draws * mood[:, None]


def sample_member(member, origin, forecaster, horizon=HORIZON, paths=PATHS, seed=SEED):
    ctx = build_context(member, origin, horizon)
    rng = np.random.default_rng(stable_seed(seed, ctx.history.member_id, f"{origin:%Y-%m-%d}", forecaster.name))
    return ctx, forecaster.sample_paths(ctx, horizon, paths, rng)
