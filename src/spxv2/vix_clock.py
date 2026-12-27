"""Resolve the VIX and Treasury observation dates independently. OpenAI Codex assisted."""
import json

import duckdb
import numpy as np
import pandas as pd

from .stage import ROOT, digest


def validation_dates():
    """Verify the stored 2020–22 closes against their last strictly earlier VIX print.

    In the archived regime table 'obs' belongs to the Treasury curve. The VIX
    value was obtained by a separate lookup, which did not store its source date.
    Reconstruct it without changing the archived panel or its assigned groups.
    """
    base = ROOT / "evidence"
    source = base / "02/prior_vix.parquet"
    if digest(source) != json.loads((base / "02/hashes.json").read_text())[source.name]:
        raise ValueError("Unexpected VIX source")
    with duckdb.connect(config={"threads": 1}) as db:
        history = db.execute("""
            SELECT quote_date, close AS vix_close FROM read_parquet(?)
            WHERE quote_date < DATE '2023-01-01' AND isfinite(close)
            ORDER BY quote_date
        """, [str(source)]).df()
    if not history.quote_date.is_unique:
        raise ValueError("Ambiguous VIX dates")
    history["quote_date"] = pd.to_datetime(history.quote_date).astype("datetime64[ns]")
    dates = pd.read_csv(base / "09/regime.csv", parse_dates=["d", "obs"])
    dates.rename(columns={"obs": "treasury_date"}, inplace=True)
    calendar = pd.read_csv(base / "01/calendar.csv", parse_dates=["day"])
    days = calendar.loc[calendar.status.ne("off_calendar"), "day"].reset_index(drop=True)
    expected = days.loc[days.dt.year.between(2020, 2022)].reset_index(drop=True)
    if not dates.d.equals(expected) or not days.is_unique or not days.is_monotonic_increasing:
        raise ValueError("Validation calendar mismatch")
    joined = pd.merge_asof(dates, history, left_on="d", right_on="quote_date",
                           direction="backward", allow_exact_matches=False)
    if not (joined.quote_date < joined.d).all() or not np.array_equal(joined.vix_close, joined.lag_vix):
        raise ValueError("Stored VIX values do not match strictly prior quotes")
    joined["vix_age"] = (joined.d - joined.quote_date).dt.days
    joined["prior_session"] = joined.d.map(pd.Series(days.shift().to_numpy(), index=days))
    vix17 = pd.read_csv(ROOT / "extensions/inputs/20b/vix_cboe.csv", parse_dates=["DATE"])
    joined["session_close"] = joined.prior_session.map(vix17.set_index("DATE").CLOSE)
    if not np.isfinite(joined.session_close).all() or not (joined.prior_session < joined.d).all():
        raise ValueError("Prior SPX session missing a VIX close")
    for closes in (joined.vix_close, joined.session_close):
        groups = np.where(closes < 20, "below20", np.where(closes < 30, "20to30", "30plus"))
        if not np.array_equal(groups, joined.regime):
            raise ValueError("VIX group differs from the registered assignment")
    return joined
