import html
import io
import math
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from analytics import (
    build_features,
    monte_carlo_suite,
    parameter_stability_grid,
    risk_guard_multiplier,
    rolling_walk_forward,
    run_backtest,
    xgboost_meta_labeling,
)
from storage import delete_trade, import_csv_trades, insert_trade, load_trades_with_id

st.set_page_config(page_title="XAUUSD Day Trade Desk ($500)", layout="wide")
st.title("XAUUSD Day Trade Decision Desk ($500)")


def _get_tz(name: str, fallback_hours: int):
    try:
        return ZoneInfo(name)
    except Exception:
        return timezone(timedelta(hours=fallback_hours))


BKK_TZ = _get_tz("Asia/Bangkok", 7)
LON_TZ = _get_tz("Europe/London", 0)
NY_TZ = _get_tz("America/New_York", -5)

ALL_SETUPS = [
    "Asian Range Breakout",
    "NY Liquidity Sweep + MSS",
    "Trend Pullback (H1+EMA)",
]


def render_banner(bg_rgba: str, border_hex: str, title: str, lines: list[str] | None = None):
    body = "".join(
        f"<div style='margin-top:4px;font-size:0.95rem;'>• {html.escape(str(ln))}</div>"
        for ln in (lines or [])
    )
    st.markdown(
        f"<div style='background:{bg_rgba};border-left:5px solid {border_hex};"
        f"padding:12px 16px;border-radius:6px;margin:6px 0 10px 0;'>"
        f"<div style='font-weight:700;font-size:1.05rem;'>{html.escape(title)}</div>{body}</div>",
        unsafe_allow_html=True,
    )


def get_session_bounds_bkk(d) -> tuple[int, int, int, int, int]:
    """คืนค่านาทีจากเที่ยงคืน (เวลาไทย): asian_start, lon_open, lon_end, ny_open, ny_end"""
    asian_start = 6 * 60
    lon_open_dt = datetime(d.year, d.month, d.day, 7, 0, tzinfo=LON_TZ).astimezone(BKK_TZ)
    lon_end_dt = datetime(d.year, d.month, d.day, 10, 0, tzinfo=LON_TZ).astimezone(BKK_TZ)
    ny_open_dt = datetime(d.year, d.month, d.day, 8, 0, tzinfo=NY_TZ).astimezone(BKK_TZ)
    ny_end_dt = datetime(d.year, d.month, d.day, 11, 0, tzinfo=NY_TZ).astimezone(BKK_TZ)
    to_min = lambda dt: dt.hour * 60 + dt.minute
    return asian_start, to_min(lon_open_dt), to_min(lon_end_dt), to_min(ny_open_dt), to_min(ny_end_dt)


def fmt_min(m: int) -> str:
    return f"{(m // 60) % 24:02d}:{m % 60:02d}"


def describe_session(ts_bkk: datetime) -> tuple[str, tuple[int, int, int, int, int]]:
    bounds = get_session_bounds_bkk(ts_bkk.date())
    a_start, lon_o, lon_e, ny_o, ny_e = bounds
    m = ts_bkk.hour * 60 + ts_bkk.minute
    if a_start <= m < lon_o:
        return f"Asian Range ({fmt_min(a_start)}–{fmt_min(lon_o)})", bounds
    if lon_o <= m < lon_e:
        return f"London Breakout ({fmt_min(lon_o)}–{fmt_min(lon_e)})", bounds
    if lon_e <= m < ny_o:
        return f"London Mid / Bridge ({fmt_min(lon_e)}–{fmt_min(ny_o)})", bounds
    if ny_o <= m < ny_e:
        return f"NY Liquidity Window ({fmt_min(ny_o)}–{fmt_min(ny_e)})", bounds
    return "Off-Session / Late NY", bounds


def to_epoch_sec(ts_index: pd.DatetimeIndex) -> np.ndarray:
    idx_utc = ts_index.tz_localize("UTC") if ts_index.tz is None else ts_index.tz_convert("UTC")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return ((idx_utc - epoch) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64)


def calc_safe_lot(
    target_risk_usd: float,
    sl_dist: float,
    contract_mult: float,
    account_usd: float,
    max_risk_cap_pct: float,
    guard_mult: float = 1.0,
    min_lot: float = 0.01,
    lot_step: float = 0.01,
) -> tuple[float, float, float, float, float, float]:
    """ปัด Lot ลงเสมอ และบล็อกเป็น 0.00 หากขั้นต่ำเสี่ยงเกินเพดาน"""
    if sl_dist <= 0 or contract_mult <= 0 or account_usd <= 0 or guard_mult <= 0:
        return 0.0, 0.0, 0.0, 0.0, 999.0, 0.0

    eff_cap_pct = max_risk_cap_pct * min(max(guard_mult, 0.0), 1.0)
    raw_lot = max(target_risk_usd, 0.0) / (sl_dist * contract_mult)
    lot = round(math.floor((raw_lot + 1e-9) / lot_step) * lot_step, 2)

    min_lot_risk_usd = min_lot * sl_dist * contract_mult
    min_lot_risk_pct = (min_lot_risk_usd / account_usd) * 100.0

    if lot < min_lot:
        lot = min_lot if min_lot_risk_pct <= eff_cap_pct + 1e-9 else 0.0

    actual_risk_usd = lot * sl_dist * contract_mult
    actual_risk_pct = (actual_risk_usd / account_usd) * 100.0
    if actual_risk_pct > eff_cap_pct + 1e-9:
        lot = 0.0
        actual_risk_usd = 0.0
        actual_risk_pct = 0.0

    return lot, actual_risk_usd, actual_risk_pct, min_lot_risk_usd, min_lot_risk_pct, eff_cap_pct


def parse_mt5_csv(file_bytes: bytes, broker_utc_offset: int) -> pd.DataFrame:
    """อ่านไฟล์ CSV ราคาทองที่ Export จาก MT5 แล้วแปลงเวลาเป็น Asia/Bangkok"""
    text = file_bytes.decode("utf-8", errors="ignore")
    first_line = text.splitlines()[0] if text.splitlines() else ""
    sep = "\t" if "\t" in first_line else ","
    raw = pd.read_csv(io.StringIO(text), sep=sep)
    raw.columns = [str(c).strip().strip("<>").lower() for c in raw.columns]

    if "date" in raw.columns and "time" in raw.columns:
        dt_raw = pd.to_datetime(
            raw["date"].astype(str).str.strip() + " " + raw["time"].astype(str).str.strip(),
            errors="coerce",
        )
    elif "datetime" in raw.columns:
        dt_raw = pd.to_datetime(raw["datetime"], errors="coerce")
    elif "timestamp" in raw.columns:
        dt_raw = pd.to_datetime(raw["timestamp"], errors="coerce")
    elif "time" in raw.columns:
        dt_raw = pd.to_datetime(raw["time"], errors="coerce")
    else:
        raise ValueError("ไม่พบคอลัมน์เวลา (<DATE>/<TIME> หรือ datetime/time)")

    req = ["open", "high", "low", "close"]
    if not all(c in raw.columns for c in req):
        raise ValueError("ไม่พบคอลัมน์ Open/High/Low/Close ในไฟล์ CSV")

    broker_tz = timezone(timedelta(hours=int(broker_utc_offset)))
    out = pd.DataFrame(
        {
            "Open": pd.to_numeric(raw["open"], errors="coerce"),
            "High": pd.to_numeric(raw["high"], errors="coerce"),
            "Low": pd.to_numeric(raw["low"], errors="coerce"),
            "Close": pd.to_numeric(raw["close"], errors="coerce"),
        }
    )
    out.index = pd.DatetimeIndex(dt_raw)
    out = out.loc[out.index.notna()].dropna()
    out.index = out.index.tz_localize(broker_tz).tz_convert(BKK_TZ)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


@st.cache_data(ttl=300)
def load_ohlc(ticker: str, period: str, interval: str) -> pd.DataFrame:
    if interval in ("5m", "15m"):
        eff_period = period if period in ("7d", "30d", "60d") else "60d"
    elif interval == "1h" and period in ("5y", "10y"):
        eff_period = "730d"
    else:
        eff_period = period
    df = yf.download(ticker, period=eff_period, interval=interval, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    return df[cols].dropna()


def compute_htf_bias_from_ltf(ltf_bkk: pd.DataFrame, ema_f: int = 20, ema_s: int = 50) -> pd.DataFrame:
    h1 = (
        ltf_bkk.resample("1h")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        .dropna()
    )
    ef = h1["Close"].ewm(span=ema_f, adjust=False).mean()
    es = h1["Close"].ewm(span=ema_s, adjust=False).mean()
    h1["Bias"] = np.where(ef > es, "BULL", np.where(ef < es, "BEAR", "NEUTRAL"))
    return h1


def build_intraday_signals(
    ltf_bkk: pd.DataFrame,
    htf_bias_df: pd.DataFrame,
    tf_minutes: int,
    ema_fast_n: int,
    ema_slow_n: int,
    atr_win: int,
    sl_mode: str,
    sl_mult: float,
    target_rr: float,
    require_h1_bias: bool,
    enabled_setups: list[str],
    min_atr_usd: float = 0.8,
) -> pd.DataFrame:
    d = ltf_bkk[["Open", "High", "Low", "Close"]].copy().sort_index()
    if d.index.tz is None:
        d.index = d.index.tz_localize("UTC").tz_convert(BKK_TZ)
    else:
        d.index = d.index.tz_convert(BKK_TZ)

    high = d["High"]
    low = d["Low"]
    close = d["Close"]
    prev_c = close.shift(1)

    tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1.0 / max(atr_win, 1), adjust=False).mean()
    d["ATR_Pct"] = d["ATR"].rolling(min(200, max(len(d), 20)), min_periods=20).rank(pct=True) * 100.0
    d["EMA_Fast"] = close.ewm(span=ema_fast_n, adjust=False).mean()
    d["EMA_Slow"] = close.ewm(span=ema_slow_n, adjust=False).mean()

    bar_sec = tf_minutes * 60
    ltf_close_sec = to_epoch_sec(d.index) + bar_sec
    if htf_bias_df is not None and not htf_bias_df.empty and "Bias" in htf_bias_df.columns:
        htf_avail_sec = to_epoch_sec(htf_bias_df.index) + 3600
        bias_map = pd.DataFrame(
            {"avail_sec": htf_avail_sec, "H1_Bias": htf_bias_df["Bias"].astype(str).str.upper().to_numpy()}
        ).sort_values("avail_sec")
        ltf_key = pd.DataFrame({"bar_close_sec": ltf_close_sec, "pos": np.arange(len(d))}).sort_values("bar_close_sec")
        merged = pd.merge_asof(
            ltf_key, bias_map, left_on="bar_close_sec", right_on="avail_sec", direction="backward"
        ).sort_values("pos")
        d["H1_Bias"] = merged["H1_Bias"].fillna("NEUTRAL").to_numpy()
    else:
        d["H1_Bias"] = "NEUTRAL"

    n = len(d)
    opens = d["Open"].to_numpy(dtype=float)
    highs = d["High"].to_numpy(dtype=float)
    lows = d["Low"].to_numpy(dtype=float)
    closes = d["Close"].to_numpy(dtype=float)
    atrs = d["ATR"].to_numpy(dtype=float)
    ef = d["EMA_Fast"].to_numpy(dtype=float)
    es = d["EMA_Slow"].to_numpy(dtype=float)
    h1_biases = d["H1_Bias"].to_numpy()

    idx_dates = d.index.date
    idx_mins = (d.index.hour * 60 + d.index.minute).to_numpy()
    bounds_cache = {dt: get_session_bounds_bkk(dt) for dt in pd.unique(idx_dates)}

    asian_high_arr = np.full(n, np.nan)
    asian_low_arr = np.full(n, np.nan)
    preny_high_arr = np.full(n, np.nan)
    preny_low_arr = np.full(n, np.nan)
    session_arr = np.empty(n, dtype=object)

    sig_setup = np.full(n, "", dtype=object)
    sig_side = np.full(n, "", dtype=object)
    sig_sl_dist = np.full(n, np.nan)
    sig_tp_dist = np.full(n, np.nan)
    sig_reason = np.full(n, "", dtype=object)

    s1_side, s1_sl, s1_msg = np.full(n, "", dtype=object), np.full(n, np.nan), np.full(n, "", dtype=object)
    s2_side, s2_sl, s2_msg = np.full(n, "", dtype=object), np.full(n, np.nan), np.full(n, "", dtype=object)
    s3_side, s3_sl, s3_msg = np.full(n, "", dtype=object), np.full(n, np.nan), np.full(n, "", dtype=object)

    cur_date = None
    a_hi, a_lo, a_cnt = np.nan, np.nan, 0
    pn_hi, pn_lo, pn_cnt = np.nan, np.nan, 0
    use_struct_sl = sl_mode.startswith("Structure")

    for i in range(n):
        dt = idx_dates[i]
        m = int(idx_mins[i])
        a_start, lon_o, lon_e, ny_o, ny_e = bounds_cache[dt]

        if dt != cur_date:
            cur_date = dt
            a_hi, a_lo, a_cnt = np.nan, np.nan, 0
            pn_hi, pn_lo, pn_cnt = np.nan, np.nan, 0

        if a_start <= m < lon_o:
            a_hi = highs[i] if np.isnan(a_hi) else max(a_hi, highs[i])
            a_lo = lows[i] if np.isnan(a_lo) else min(a_lo, lows[i])
            a_cnt += 1
            session_arr[i] = "Asian Range"
        elif lon_o <= m < lon_e:
            session_arr[i] = "London Breakout"
        elif lon_e <= m < ny_o:
            session_arr[i] = "London Mid"
        elif ny_o <= m < ny_e:
            session_arr[i] = "NY Sweep"
        else:
            session_arr[i] = "Off-Session"

        if a_start <= m < ny_o:
            pn_hi = highs[i] if np.isnan(pn_hi) else max(pn_hi, highs[i])
            pn_lo = lows[i] if np.isnan(pn_lo) else min(pn_lo, lows[i])
            pn_cnt += 1

        if m >= lon_o and a_cnt >= 4:
            asian_high_arr[i], asian_low_arr[i] = a_hi, a_lo
        if m >= ny_o and pn_cnt >= 8:
            preny_high_arr[i], preny_low_arr[i] = pn_hi, pn_lo

        if i < max(6, ema_slow_n // 2) or np.isnan(atrs[i]) or atrs[i] < min_atr_usd:
            continue

        atr = atrs[i]
        c, o, h, l = closes[i], opens[i], highs[i], lows[i]
        pc = closes[i - 1]
        hb = h1_biases[i]

        # Setup 1: Asian Range Breakout
        if lon_o <= m < lon_e and not np.isnan(asian_high_arr[i]):
            ah, al = asian_high_arr[i], asian_low_arr[i]
            break_up = (pc <= ah and c > ah and c > o) or (l <= ah + 0.25 * atr and c > ah and c > o and pc > ah)
            break_dn = (pc >= al and c < al and c < o) or (h >= al - 0.25 * atr and c < al and c < o and pc < al)

            if break_up and (not require_h1_bias or hb == "BULL"):
                swing_lo = float(np.min(lows[max(0, i - 2) : i + 1]))
                raw_sl = (c - swing_lo + 0.3 * atr) if use_struct_sl else (sl_mult * atr)
                s1_side[i], s1_sl[i] = "BUY", max(raw_sl, 0.8 * atr)
                s1_msg[i] = f"ปิดทะลุ/ยืนเหนือ Asian High ({ah:.2f})"
            elif break_dn and (not require_h1_bias or hb == "BEAR"):
                swing_hi = float(np.max(highs[max(0, i - 2) : i + 1]))
                raw_sl = (swing_hi - c + 0.3 * atr) if use_struct_sl else (sl_mult * atr)
                s1_side[i], s1_sl[i] = "SELL", max(raw_sl, 0.8 * atr)
                s1_msg[i] = f"ปิดหลุด/ยืนใต้ Asian Low ({al:.2f})"
            elif break_up or break_dn:
                s1_msg[i] = f"ทะลุกรอบแต่สวน H1 Bias ({hb})"
            else:
                s1_msg[i] = f"ยังอยู่ในกรอบ ({al:.2f} – {ah:.2f})"
        else:
            s1_msg[i] = f"นอกหน้าต่างเวลา ({fmt_min(lon_o)}–{fmt_min(lon_e)})"

        # Setup 2: NY Liquidity Sweep + MSS
        if ny_o <= m < ny_e and not np.isnan(preny_high_arr[i]) and i >= 5:
            ph, pl = preny_high_arr[i], preny_low_arr[i]
            recent_hi = float(np.max(highs[i - 2 : i + 1]))
            recent_lo = float(np.min(lows[i - 2 : i + 1]))
            prior_swing_lo = float(np.min(lows[i - 4 : i]))
            prior_swing_hi = float(np.max(highs[i - 4 : i]))

            bear_sweep = (recent_hi > ph) and (c < ph) and (c < o) and (c < prior_swing_lo)
            bull_sweep = (recent_lo < pl) and (c > pl) and (c > o) and (c > prior_swing_hi)

            if bull_sweep and (not require_h1_bias or hb == "BULL"):
                raw_sl = (c - recent_lo + 0.3 * atr) if use_struct_sl else (sl_mult * atr)
                s2_side[i], s2_sl[i] = "BUY", max(raw_sl, 0.8 * atr)
                s2_msg[i] = f"กวาด Pre-NY Low ({pl:.2f}) แล้ว MSS ขึ้น"
            elif bear_sweep and (not require_h1_bias or hb == "BEAR"):
                raw_sl = (recent_hi - c + 0.3 * atr) if use_struct_sl else (sl_mult * atr)
                s2_side[i], s2_sl[i] = "SELL", max(raw_sl, 0.8 * atr)
                s2_msg[i] = f"กวาด Pre-NY High ({ph:.2f}) แล้ว MSS ลง"
            elif bull_sweep or bear_sweep:
                s2_msg[i] = f"เกิด Sweep+MSS แต่สวน H1 Bias ({hb})"
            else:
                s2_msg[i] = f"เฝ้าจุด Sweep ({pl:.2f} / {ph:.2f})"
        else:
            s2_msg[i] = f"นอกหน้าต่างเวลา ({fmt_min(ny_o)}–{fmt_min(ny_e)})"

        # Setup 3: Trend Pullback (H1 Bias + EMA20/50)
        if lon_o <= m < ny_e:
            prev_l, prev_h = lows[i - 1], highs[i - 1]
            touch_buy = (min(l, prev_l) <= ef[i] + 0.15 * atr) and (min(l, prev_l) >= es[i] - 0.5 * atr)
            touch_sell = (max(h, prev_h) >= ef[i] - 0.15 * atr) and (max(h, prev_h) <= es[i] + 0.5 * atr)

            if hb == "BULL" and ef[i] > es[i] and touch_buy and c > ef[i] and c > o:
                swing_lo = float(np.min(lows[max(0, i - 2) : i + 1]))
                raw_sl = (c - swing_lo + 0.3 * atr) if use_struct_sl else (sl_mult * atr)
                s3_side[i], s3_sl[i] = "BUY", max(raw_sl, 0.8 * atr)
                s3_msg[i] = f"ย่อโซน EMA{ema_fast_n}–{ema_slow_n} แล้วดีดกลับตาม H1 BULL"
            elif hb == "BEAR" and ef[i] < es[i] and touch_sell and c < ef[i] and c < o:
                swing_hi = float(np.max(highs[max(0, i - 2) : i + 1]))
                raw_sl = (swing_hi - c + 0.3 * atr) if use_struct_sl else (sl_mult * atr)
                s3_side[i], s3_sl[i] = "SELL", max(raw_sl, 0.8 * atr)
                s3_msg[i] = f"เด้งโซน EMA{ema_fast_n}–{ema_slow_n} แล้วปฏิเสธตาม H1 BEAR"
            else:
                s3_msg[i] = f"รอราคาย่อ/เด้งเข้าโซน EMA ({hb})"
        else:
            s3_msg[i] = f"นอกหน้าต่างสภาพคล่อง ({fmt_min(lon_o)}–{fmt_min(ny_e)})"

        if "NY Liquidity Sweep + MSS" in enabled_setups and s2_side[i]:
            sig_setup[i], sig_side[i], sig_sl_dist[i] = "NY Liquidity Sweep + MSS", s2_side[i], s2_sl[i]
            sig_tp_dist[i], sig_reason[i] = s2_sl[i] * target_rr, s2_msg[i]
        elif "Asian Range Breakout" in enabled_setups and s1_side[i]:
            sig_setup[i], sig_side[i], sig_sl_dist[i] = "Asian Range Breakout", s1_side[i], s1_sl[i]
            sig_tp_dist[i], sig_reason[i] = s1_sl[i] * target_rr, s1_msg[i]
        elif "Trend Pullback (H1+EMA)" in enabled_setups and s3_side[i]:
            sig_setup[i], sig_side[i], sig_sl_dist[i] = "Trend Pullback (H1+EMA)", s3_side[i], s3_sl[i]
            sig_tp_dist[i], sig_reason[i] = s3_sl[i] * target_rr, s3_msg[i]

    d["Session"] = session_arr
    d["Asian_High"], d["Asian_Low"] = asian_high_arr, asian_low_arr
    d["PreNY_High"], d["PreNY_Low"] = preny_high_arr, preny_low_arr
    d["Setup"], d["Side"], d["SL_Dist"], d["TP_Dist"], d["Reason"] = (
        sig_setup, sig_side, sig_sl_dist, sig_tp_dist, sig_reason
    )
    d["S1_Side"], d["S1_SL"], d["S1_Msg"] = s1_side, s1_sl, s1_msg
    d["S2_Side"], d["S2_SL"], d["S2_Msg"] = s2_side, s2_sl, s2_msg
    d["S3_Side"], d["S3_SL"], d["S3_Msg"] = s3_side, s3_sl, s3_msg
    return d


def run_intraday_backtest(
    sig_df: pd.DataFrame,
    account_usd: float,
    risk_pct: float,
    max_risk_cap_pct: float,
    contract_mult: float,
    round_trip_cost: float,
    max_trades_day: int,
    daily_loss_limit_pct: float,
    max_consec_losses: int,
    max_hold_bars: int,
    selected_setups: list[str],
    compound_equity: bool = True,
    atr_pct_cap: float = 95.0,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    n = len(sig_df)
    if n < 20:
        return pd.DataFrame(), pd.Series(dtype=float), {"trades": 0, "skipped_risk": 0}

    opens = sig_df["Open"].to_numpy(dtype=float)
    highs = sig_df["High"].to_numpy(dtype=float)
    lows = sig_df["Low"].to_numpy(dtype=float)
    closes = sig_df["Close"].to_numpy(dtype=float)
    atr_pcts = sig_df["ATR_Pct"].to_numpy(dtype=float)
    setups = sig_df["Setup"].to_numpy()
    sides = sig_df["Side"].to_numpy()
    sl_dists = sig_df["SL_Dist"].to_numpy(dtype=float)
    tp_dists = sig_df["TP_Dist"].to_numpy(dtype=float)
    times = sig_df.index
    dates = times.date

    equity = float(account_usd)
    eq_points, eq_times, trades = [equity], [times[0]], []
    daily_trades, daily_pnl, daily_consec_loss = {}, {}, {}
    skipped_risk, active_until = 0, -1

    for i in range(n - 1):
        if i <= active_until:
            continue
        setup, side = setups[i], sides[i]
        if not setup or not side or setup not in selected_setups:
            continue
        if not np.isnan(atr_pcts[i]) and atr_pcts[i] > atr_pct_cap:
            continue

        d_entry = dates[i + 1]
        base_eq = equity if compound_equity else account_usd
        d_loss_cap = -(base_eq * daily_loss_limit_pct / 100.0)
        if daily_trades.get(d_entry, 0) >= max_trades_day:
            continue
        if daily_pnl.get(d_entry, 0.0) <= d_loss_cap:
            continue
        if daily_consec_loss.get(d_entry, 0) >= max_consec_losses:
            continue

        sl_d, tp_d = float(sl_dists[i]), float(tp_dists[i])
        if np.isnan(sl_d) or sl_d <= 0 or np.isnan(tp_d) or tp_d <= 0:
            continue

        lot, *_ = calc_safe_lot(base_eq * (risk_pct / 100.0), sl_d, contract_mult, base_eq, max_risk_cap_pct, 1.0)
        if lot < 0.01:
            skipped_risk += 1
            continue

        entry_idx = i + 1
        entry_px = opens[entry_idx]
        sl_px = entry_px - sl_d if side == "BUY" else entry_px + sl_d
        tp_px = entry_px + tp_d if side == "BUY" else entry_px - tp_d

        exit_idx = min(entry_idx + max_hold_bars - 1, n - 1)
        exit_px, outcome = closes[exit_idx], "TIME"

        for j in range(entry_idx, min(entry_idx + max_hold_bars, n)):
            hit_sl = (lows[j] <= sl_px) if side == "BUY" else (highs[j] >= sl_px)
            hit_tp = (highs[j] >= tp_px) if side == "BUY" else (lows[j] <= tp_px)
            if hit_sl:
                exit_idx, exit_px, outcome = j, sl_px, "SL"
                break
            if hit_tp:
                exit_idx, exit_px, outcome = j, tp_px, "TP"
                break

        diff = (exit_px - entry_px) if side == "BUY" else (entry_px - exit_px)
        pnl_usd = (diff - round_trip_cost) * lot * contract_mult
        risk_usd = sl_d * lot * contract_mult
        r_mult = pnl_usd / risk_usd if risk_usd > 0 else 0.0

        equity += pnl_usd
        active_until = exit_idx
        daily_trades[d_entry] = daily_trades.get(d_entry, 0) + 1
        daily_pnl[d_entry] = daily_pnl.get(d_entry, 0.0) + pnl_usd
        daily_consec_loss[d_entry] = daily_consec_loss.get(d_entry, 0) + 1 if pnl_usd < 0 else 0

        eq_points.append(equity)
        eq_times.append(times[exit_idx])
        trades.append(
            {
                "Entry_Time_BKK": times[entry_idx].strftime("%Y-%m-%d %H:%M"),
                "Exit_Time_BKK": times[exit_idx].strftime("%Y-%m-%d %H:%M"),
                "Setup": setup,
                "Side": side,
                "Lot": lot,
                "Entry": round(entry_px, 2),
                "SL": round(sl_px, 2),
                "TP": round(tp_px, 2),
                "Exit": round(exit_px, 2),
                "Outcome": outcome,
                "PnL_USD": round(pnl_usd, 2),
                "R_Mult": round(r_mult, 2),
                "Equity_After": round(equity, 2),
            }
        )

    tdf = pd.DataFrame(trades)
    eq_series = pd.Series(eq_points, index=pd.Index(eq_times, name="Time"))
    if tdf.empty:
        return tdf, eq_series, {"trades": 0, "skipped_risk": skipped_risk}

    gross_win = float(tdf.loc[tdf["PnL_USD"] > 0, "PnL_USD"].sum())
    gross_loss = float(abs(tdf.loc[tdf["PnL_USD"] < 0, "PnL_USD"].sum()))
    pf = (gross_win / gross_loss) if gross_loss > 0 else np.inf
    dd_pct = ((eq_series - eq_series.cummax()) / eq_series.cummax().replace(0, np.nan) * 100.0).min()
    max_streak = cur_streak = 0
    for pnl_v in tdf["PnL_USD"]:
        if pnl_v < 0:
            cur_streak += 1
            max_streak = max(max_streak, cur_streak)
        else:
            cur_streak = 0

    return tdf, eq_series, {
        "trades": len(tdf),
        "skipped_risk": skipped_risk,
        "net_pnl": float(tdf["PnL_USD"].sum()),
        "total_ret_pct": (equity / account_usd - 1.0) * 100.0,
        "win_rate_pct": float((tdf["PnL_USD"] > 0).mean() * 100.0),
        "avg_r": float(tdf["R_Mult"].mean()),
        "profit_factor": pf,
        "max_dd_pct": float(dd_pct),
        "max_consec_loss": max_streak,
        "expectancy_usd": float(tdf["PnL_USD"].mean()),
    }


def get_today_journal_stats(today_str: str) -> tuple[int, float, int]:
    try:
        raw = load_trades_with_id()
    except Exception:
        return 0, 0.0, 0
    if raw is None or raw.empty or "date" not in raw.columns:
        return 0, 0.0, 0
    sub = raw[raw["date"].astype(str) == today_str].copy()
    if sub.empty:
        return 0, 0.0, 0
    cnt, pnl = len(sub), float(sub["pnl_usd"].sum())
    consec = 0
    for v in sub.sort_values("id", ascending=False)["pnl_usd"]:
        if float(v) < 0:
            consec += 1
        else:
            break
    return cnt, pnl, consec


# =========================
# SIDEBAR CONFIGURATION
# =========================
with st.sidebar:
    st.header("1. Day Trade Setup (LTF)")
    ltf_interval = st.selectbox("Execution Timeframe", ["15m", "5m"], index=0)
    ltf_period = st.selectbox("ช่วงข้อมูล LTF (Yahoo)", ["60d", "30d", "7d"], index=0)
    mt5_csv = st.file_uploader("อัปโหลด MT5 CSV แทน GC=F (ทางเลือก)", type=["csv"])
    broker_utc_offset = st.number_input("Broker Server UTC Offset (หน้าหนาว=2, หน้าร้อน=3)", -12, 14, 2)

    enabled_setups = st.multiselect("เปิดใช้งาน Setup", ALL_SETUPS, default=ALL_SETUPS)
    sl_mode = st.selectbox("วิธีวาง SL (สำหรับ Backtest)", ["Structure (Swing/ไส้ + 0.3×ATR)", "ATR (ตามค่า Multiplier)"], index=0)
    target_rr = st.slider("เป้าหมาย R:R (Day Trade)", 1.5, 4.0, 2.5, 0.25)
    require_h1_bias = st.checkbox("บังคับเทรดตามทิศ H1 Bias เท่านั้น", value=True)
    only_closed_bars = st.checkbox("ประเมินเฉพาะแท่งที่ปิดแล้ว (กันสัญญาณหลอก)", value=True)

    st.header("2. Indicators & H1 Macro")
    ema_fast_n = st.slider("EMA Fast", 10, 30, 20)
    ema_slow_n = st.slider("EMA Slow", 30, 100, 50)
    atr_win = st.slider("ATR Window", 7, 30, 14)
    sl_mult = st.slider("SL Mult (x ATR)", 0.8, 3.0, 1.5, 0.1)
    htf_period = st.selectbox("ช่วงข้อมูล H1 Macro", ["1y", "2y", "6mo"], index=0)
    corr_win = st.slider("Rolling Corr Window (DXY)", 20, 120, 60)
    div_thresh = st.slider("Divergence Threshold (z)", 0.5, 2.5, 1.25, 0.25)

    st.header("3. Capital & Daily Guard ($500)")
    account_usd = st.number_input("ทุนพอร์ต (USD)", min_value=50.0, value=500.0, step=50.0)
    acct_mode = st.selectbox(
        "ประเภทบัญชี MT5",
        ["Standard/Raw (1 lot = 100 oz)", "Cent (1 lot = 1 oz)", "กำหนดเอง"],
        index=0,
    )
    if acct_mode.startswith("Standard"):
        contract_mult = 100.0
    elif acct_mode.startswith("Cent"):
        contract_mult = 1.0
    else:
        contract_mult = st.number_input("$/$1 move ต่อ 1.00 lot", min_value=0.01, value=10.0, step=1.0)
    st.caption("บัญชี Cent บางโบรกตั้ง Contract Size ต่างกัน (1 oz vs 10 oz) ให้เช็กหน้า Specification ใน MT5")

    risk_pct = st.slider("เป้าความเสี่ยงต่อไม้ (%)", 0.5, 3.0, 1.5, 0.25)
    max_risk_cap_pct = st.slider("เพดานเสี่ยงสูงสุดที่ยอมได้ (%)", 1.0, 5.0, 2.5, 0.25)
    max_trades_day = st.slider("จำกัดจำนวนไม้ต่อวัน", 1, 5, 2)
    daily_loss_limit_pct = st.slider("Daily Loss Limit (%)", 2.0, 10.0, 4.0, 0.5)
    max_consec_losses = st.slider("พักเทรดเมื่อแพ้ติดกัน (ไม้/วัน)", 1, 4, 2)

    spread_usd = st.number_input("Spread ปัจจุบัน ($/oz)", min_value=0.0, value=0.20, step=0.05)
    max_spread_usd = st.number_input("Spread สูงสุดที่ยอมเข้า ($/oz)", min_value=0.05, value=0.45, step=0.05)
    slippage_usd = st.number_input("Slippage ต่อฝั่ง ($/oz)", min_value=0.0, value=0.08, step=0.02)
    atr_pct_cap = st.slider("ข้ามเมื่อ ATR Pct (H1) เกิน (%)", 60, 100, 95, 5)

    st.header("4. XGBoost Meta-Label (ตัวกรองเสริม)")
    use_meta_filter = st.checkbox("กรองเพิ่มด้วย XGBoost (H1)", value=False)
    meta_thresh = st.slider("Meta-Label Threshold", 0.45, 0.75, 0.55, 0.01)


# =========================
# DATA LOADING
# =========================
tf_minutes = 5 if ltf_interval == "5m" else 15
bar_delta = timedelta(minutes=tf_minutes)
round_trip_cost = spread_usd + 2.0 * slippage_usd
now_bkk = datetime.now(BKK_TZ)
today_str = now_bkk.strftime("%Y-%m-%d")
live_session_lbl, today_bounds = describe_session(now_bkk)

gold_htf = load_ohlc("GC=F", htf_period, "1h")
dxy_htf = load_ohlc("DX-Y.NYB", htf_period, "1h")

if gold_htf.empty or dxy_htf.empty:
    st.error("ดึงข้อมูล H1 Macro (GC=F / DX-Y.NYB) ไม่สำเร็จ")
    st.stop()

df_htf = build_features(gold_htf, dxy_htf, ema_fast_n, ema_slow_n, atr_win, corr_win, div_thresh)
if df_htf.empty:
    st.error("ข้อมูล H1 Macro ไม่เพียงพอสำหรับคำนวณ Features")
    st.stop()

htf_last = df_htf.iloc[-1]
h1_atr_pct = float(htf_last["ATR_Pct"])
h1_div_z = float(htf_last["Div_Z"])
guard_mult, guard_reasons = risk_guard_multiplier(h1_atr_pct, h1_div_z, div_thresh)

use_mt5_csv = mt5_csv is not None
if use_mt5_csv:
    try:
        gold_ltf_bkk = parse_mt5_csv(mt5_csv.getvalue(), int(broker_utc_offset))
        ltf_source_label = f"MT5 CSV ({mt5_csv.name})"
        htf_bias_source = compute_htf_bias_from_ltf(gold_ltf_bkk, ema_fast_n, ema_slow_n)
    except Exception as exc:
        st.error(f"อ่านไฟล์ MT5 CSV ไม่สำเร็จ: {exc}")
        st.stop()
else:
    raw_ltf = load_ohlc("GC=F", ltf_period, ltf_interval)
    if raw_ltf.empty:
        st.error(f"ดึงข้อมูล LTF ({ltf_interval}) จาก Yahoo Finance ไม่สำเร็จ")
        st.stop()
    gold_ltf_bkk = raw_ltf.copy()
    if gold_ltf_bkk.index.tz is None:
        gold_ltf_bkk.index = gold_ltf_bkk.index.tz_localize("UTC").tz_convert(BKK_TZ)
    else:
        gold_ltf_bkk.index = gold_ltf_bkk.index.tz_convert(BKK_TZ)
    ltf_source_label = f"Yahoo GC=F ({ltf_interval}, {ltf_period})"
    htf_bias_source = df_htf[["Bias"]].copy()

if len(gold_ltf_bkk) < 40:
    st.warning("ข้อมูล LTF มีน้อยกว่า 40 แท่ง กรุณาเลือกช่วงข้อมูลที่ยาวขึ้น")
    st.stop()

sig_df = build_intraday_signals(
    ltf_bkk=gold_ltf_bkk,
    htf_bias_df=htf_bias_source,
    tf_minutes=tf_minutes,
    ema_fast_n=ema_fast_n,
    ema_slow_n=ema_slow_n,
    atr_win=atr_win,
    sl_mode=sl_mode,
    sl_mult=sl_mult,
    target_rr=target_rr,
    require_h1_bias=require_h1_bias,
    enabled_setups=enabled_setups if enabled_setups else ALL_SETUPS,
)

last_ts = sig_df.index[-1]
is_forming = (not use_mt5_csv) and (timedelta(0) <= (now_bkk - last_ts) < bar_delta)
eval_idx = len(sig_df) - 2 if (only_closed_bars and is_forming and len(sig_df) >= 2) else len(sig_df) - 1
ev = sig_df.iloc[eval_idx]
eval_ts = sig_df.index[eval_idx]
eval_close_ts = eval_ts + bar_delta
lag_mins = max(0.0, (now_bkk - eval_close_ts).total_seconds() / 60.0)

meta_probs, meta_metrics, meta_error, last_meta_prob = None, {"samples": 0, "latest_prob": np.nan}, None, np.nan
if use_meta_filter:
    try:
        meta_probs, meta_metrics = xgboost_meta_labeling(df_htf, round_trip_cost, 20, True)
        raw_mp = meta_metrics.get("latest_prob", np.nan)
        last_meta_prob = np.nan if raw_mp is None else float(raw_mp)
    except Exception as exc:
        meta_error = str(exc)

today_cnt, today_pnl, today_consec = get_today_journal_stats(today_str)

# แถบ KPI ด้านบน
st.caption(
    f"เวลาไทยตอนนี้: **{now_bkk.strftime('%Y-%m-%d %H:%M')}** | Session: **{live_session_lbl}** | "
    f"แหล่งแท่งเทียน: `{ltf_source_label}` | แท่งที่ประเมิน: `{eval_ts.strftime('%m-%d %H:%M')}` (ดีเลย์ ~{lag_mins:.0f} นาที)"
)

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("ราคาปิดแท่ง (LTF)", f"{float(ev['Close']):,.2f}")
k2.metric(f"ATR แอป ({ltf_interval})", f"${float(ev['ATR']):,.2f}")
k3.metric("H1 Bias", str(ev["H1_Bias"]))
k4.metric("H1 Div Z", "N/A" if np.isnan(h1_div_z) else f"{h1_div_z:+.2f}")
k5.metric("เทรดวันนี้", f"{today_cnt}/{max_trades_day}", f"${today_pnl:+.2f}", delta_color="off")
k6.metric("Guard Mult", f"{guard_mult:.2f}x", f"H1 ATR Pct {h1_atr_pct:.0f}%", delta_color="off")

# =========================
# HYBRID EXECUTION DESK
# (แท่งเทียนจากแอปบอกฝั่ง + ราคา/ATR จากโบรกคำนวณ SL/TP/Lot)
# =========================
st.subheader("🎯 Day Trade Execution Desk (Hybrid: สัญญาณจากแอป + ราคา/ATR โบรก)")

auto_side = str(ev["Side"])
auto_setup = str(ev["Setup"])
h1_dir = str(ev["H1_Bias"]).upper()
lean_txt = "BUY (ขาขึ้น)" if h1_dir == "BULL" else ("SELL (ขาลง)" if h1_dir == "BEAR" else "NEUTRAL (ยังไม่มีเทรนด์ชัด)")

if auto_side:
    st.info(f"🧭 คำแนะนำจากแท่งเทียนในแอปตอนนี้: **{auto_side}** ({auto_setup}) | H1 Bias: **{lean_txt}**")
else:
    st.info(f"🧭 คำแนะนำจากแท่งเทียนในแอปตอนนี้: **WAIT (รอแท่งยืนยัน)** | แนวโน้มหลัก H1 Bias: **{lean_txt}**")

# ช่องกรอกค่าสดจากโบรก MT5 อยู่ด้านหน้าเสมอ ไม่ซ่อนตามโหมด
default_app_atr = float(ev["ATR"]) if (not np.isnan(ev["ATR"]) and ev["ATR"] > 0) else 4.00
bx1, bx2, bx3, bx4 = st.columns([1.25, 1.2, 1.25, 1.1])
with bx1:
    spot_entry = st.number_input(
        "ราคา Spot จากโบรก MT5",
        min_value=0.01,
        value=max(round(float(ev["Close"]), 2), 0.01),
        step=0.10,
        format="%.2f",
        key="hybrid_spot",
    )
with bx2:
    mt5_atr = st.number_input(
        "ATR บนกราฟ MT5 ($/oz)",
        min_value=0.20,
        value=max(round(default_app_atr, 2), 0.20),
        step=0.10,
        format="%.2f",
        key="hybrid_atr",
    )
with bx3:
    side_choice = st.selectbox(
        "ฝั่งที่จะใช้คำนวณ",
        ["ตามสัญญาณระบบ (แนะนำ)", "เช็กฝั่งเอง: BUY", "เช็กฝั่งเอง: SELL"],
        index=0,
        key="hybrid_side_choice",
    )
with bx4:
    use_broker_atr = st.checkbox("ใช้ ATR จากโบรก MT5", value=True, key="hybrid_use_atr")
    confirm_spot = st.checkbox("ยืนยันราคา Spot MT5", value=False, key="hybrid_confirm")

st.caption(
    f"Basis (Spot MT5 − LTF แอป): `{spot_entry - float(ev['Close']):+.2f}` | "
    f"ทุนที่คำนวณ: `${account_usd:,.0f}` | Spread ปัจจุบัน (ปรับใน Sidebar): `${spread_usd:.2f}`"
)

if side_choice == "ตามสัญญาณระบบ (แนะนำ)":
    active_side = auto_side
    active_setup_name = auto_setup
else:
    active_side = "BUY" if "BUY" in side_choice else "SELL"
    active_setup_name = "Manual Override"

if use_broker_atr:
    active_sl_dist = float(mt5_atr * sl_mult)
    active_tp_dist = float(active_sl_dist * target_rr)
    atr_src_txt = f"MT5 ATR `${mt5_atr:.2f}` × `{sl_mult:.2f}`"
else:
    active_sl_dist = float(ev["SL_Dist"]) if not np.isnan(ev["SL_Dist"]) else float(ev["ATR"] * sl_mult)
    active_tp_dist = float(ev["TP_Dist"]) if not np.isnan(ev["TP_Dist"]) else float(active_sl_dist * target_rr)
    atr_src_txt = f"App LTF (`{ltf_interval}`)"

target_risk_usd = account_usd * (risk_pct / 100.0) * guard_mult
safe_lot, actual_risk_usd, actual_risk_pct, min_risk_usd, min_risk_pct, eff_cap_pct = calc_safe_lot(
    target_risk_usd=target_risk_usd,
    sl_dist=active_sl_dist,
    contract_mult=contract_mult,
    account_usd=account_usd,
    max_risk_cap_pct=max_risk_cap_pct,
    guard_mult=guard_mult,
)
tp_profit_usd = safe_lot * active_tp_dist * contract_mult
est_cost_usd = safe_lot * round_trip_cost * contract_mult
eff_rr = (active_tp_dist / active_sl_dist) if active_sl_dist > 0 else 0.0

if active_side == "BUY":
    sl_price, tp_price = spot_entry - active_sl_dist, spot_entry + active_tp_dist
elif active_side == "SELL":
    sl_price, tp_price = spot_entry + active_sl_dist, spot_entry - active_tp_dist
else:
    sl_price, tp_price = None, None

# ตรวจสอบเงื่อนไขและ Guard
reasons_skip, reasons_wait = [], []
daily_loss_limit_usd = account_usd * (daily_loss_limit_pct / 100.0)

if today_cnt >= max_trades_day:
    reasons_skip.append(f"ครบโควตาเทรดวันนี้แล้ว ({today_cnt}/{max_trades_day} ไม้)")
if today_pnl <= -daily_loss_limit_usd:
    reasons_skip.append(f"ชน Daily Loss Limit วันนี้แล้ว (${today_pnl:.2f} ≤ -${daily_loss_limit_usd:.2f})")
if today_consec >= max_consec_losses:
    reasons_skip.append(f"แพ้ติดกันวันนี้ {today_consec} ไม้ (พักเทรดกัน Revenge Trade)")
if guard_mult <= 0:
    reasons_skip.append("Guard Mult = 0.00x (Risk Guard สั่งพักเทรด)")
if not np.isnan(h1_atr_pct) and h1_atr_pct > atr_pct_cap:
    reasons_skip.append(f"ความผันผวน H1 สูงเกินเกณฑ์ ({h1_atr_pct:.0f}% > {atr_pct_cap}%)")
if spread_usd > max_spread_usd:
    reasons_skip.append(f"Spread ถ่างเกินเกณฑ์ (${spread_usd:.2f} > ${max_spread_usd:.2f})")
if active_sl_dist > 0 and guard_mult > 0 and safe_lot < 0.01:
    reasons_skip.append(
        f"SL ${active_sl_dist:.2f} ({atr_src_txt}) กว้างเกินทุน ${account_usd:,.0f}: ขั้นต่ำ 0.01 lot "
        f"เสี่ยง ${min_risk_usd:.2f} ({min_risk_pct:.2f}% > เพดาน {eff_cap_pct:.2f}%)"
    )

# บล็อกฝั่งสวน H1 Bias แม้กดเลือกฝั่งเอง
if side_choice != "ตามสัญญาณระบบ (แนะนำ)" and require_h1_bias and active_side in ("BUY", "SELL"):
    if (h1_dir == "BULL" and active_side == "SELL") or (h1_dir == "BEAR" and active_side == "BUY"):
        reasons_skip.append(f"สวนทิศ H1 Bias (เลือก {active_side} แต่ H1 เป็น {h1_dir})")
    elif h1_dir == "NEUTRAL":
        reasons_wait.append("H1 Bias ยังเป็นกลาง (NEUTRAL) — รอเลือกทางชัดเจน")

if not active_side:
    reasons_wait.append(f"แท่ง {eval_ts.strftime('%H:%M')} ยังไม่เข้าเงื่อนไข Setup ที่เปิดไว้ (ดูแท็บ 1)")
if (not use_mt5_csv) and lag_mins > 90:
    reasons_wait.append(f"ข้อมูล Yahoo เก่า ~{lag_mins:.0f} นาที (ตลาดอาจปิด หรือควรอัปโหลด MT5 CSV)")
if use_meta_filter:
    if meta_error:
        reasons_wait.append(f"XGBoost H1 รันไม่สำเร็จ: {meta_error}")
    elif np.isnan(last_meta_prob):
        reasons_wait.append("ยังไม่มีค่าความน่าจะเป็นล่าสุดจาก XGBoost H1")
    elif last_meta_prob < meta_thresh:
        reasons_wait.append(f"XGBoost H1 ต่ำกว่าเกณฑ์ ({last_meta_prob*100:.1f}% < {meta_thresh*100:.1f}%)")

if guard_reasons:
    st.caption("ℹ️ H1 Risk Guard: " + " | ".join(guard_reasons))
if (not use_mt5_csv) and max(tf_minutes * 2, 20) < lag_mins <= 90:
    st.caption(f"⏱️ ข้อมูล Yahoo ดีเลย์ราว {lag_mins:.0f} นาที — ใช้ฝั่งเป็นแนวโน้มและตรวจแท่งปิดจริงบน MT5 ก่อนกด")

if reasons_skip:
    exec_status = "SKIP"
    render_banner("rgba(185, 28, 28, 0.16)", "#dc2626", "⛔ SKIP — ห้าม / งดเข้าเทรดตอนนี้", reasons_skip + [f"(เพิ่มเติม) {w}" for w in reasons_wait])
elif reasons_wait:
    exec_status = "WAIT"
    render_banner("rgba(217, 119, 6, 0.14)", "#d97706", f"🟡 WAIT — ยังไม่มีจุดเข้า ({live_session_lbl})", reasons_wait)
else:
    exec_status = f"ENTRY {active_side}"
    detail_txt = ev["Reason"] if active_setup_name != "Manual Override" else "โหมดเลือกฝั่งเอง (ตรง H1 Bias และผ่านความเสี่ยง)"
    if active_side == "BUY":
        render_banner("rgba(22, 163, 74, 0.14)", "#16a34a", f"🟢 ENTRY BUY — {active_setup_name}", [detail_txt])
    else:
        render_banner("rgba(234, 88, 12, 0.15)", "#ea580c", f"🟠 ENTRY SELL — {active_setup_name}", [detail_txt])
    if not confirm_spot and not use_mt5_csv:
        st.warning("กรุณากรอกราคา Spot และ ATR สดจาก MT5 ด้านบน แล้วติ๊ก 'ยืนยันราคา Spot MT5' ก่อนส่งคำสั่ง")

if exec_status.startswith("ENTRY") and active_side:
    p1, p2, p3, p4 = st.columns(4)
    p1.metric(f"Entry ({active_side})", f"{spot_entry:,.2f}")
    p2.metric("Stop Loss (SL)", f"{sl_price:,.2f}", f"ระยะ ${active_sl_dist:,.2f}", delta_color="off")
    p3.metric("Take Profit (TP)", f"{tp_price:,.2f}", f"ระยะ ${active_tp_dist:,.2f}", delta_color="off")
    p4.metric("Safe Lot", f"{safe_lot:.2f}", f"เสี่ยง {actual_risk_pct:.2f}% (${actual_risk_usd:.2f})", delta_color="off")
    st.code(
        f"ORDER: {active_side} XAUUSD | LOT: {safe_lot:.2f} | SETUP: {active_setup_name}\n"
        f"ENTRY: {spot_entry:.2f}  ({atr_src_txt})\n"
        f"SL:    {sl_price:.2f}  (-${actual_risk_usd:.2f} / -{actual_risk_pct:.2f}%)\n"
        f"TP:    {tp_price:.2f}  (+${tp_profit_usd:.2f} / R:R 1:{eff_rr:.2f})\n"
        f"EST COST (Spread+Slip): ~${est_cost_usd:.2f}",
        language="text",
    )
elif h1_dir in ("BULL", "BEAR"):
    plan_side = "BUY" if h1_dir == "BULL" else "SELL"
    plan_sl = spot_entry - active_sl_dist if plan_side == "BUY" else spot_entry + active_sl_dist
    plan_tp = spot_entry + active_tp_dist if plan_side == "BUY" else spot_entry - active_tp_dist
    with st.expander(f"👁️ ดูราคา SL / TP / Lot เตรียมล่วงหน้าตาม H1 Bias ({plan_side} — ยังไม่ใช่สัญญาณเข้า)", expanded=False):
        q1, q2, q3, q4 = st.columns(4)
        q1.metric(f"Entry สมมติ ({plan_side})", f"{spot_entry:,.2f}")
        q2.metric("SL เตรียมไว้", f"{plan_sl:,.2f}", f"ระยะ ${active_sl_dist:,.2f}", delta_color="off")
        q3.metric("TP เตรียมไว้", f"{plan_tp:,.2f}", f"ระยะ ${active_tp_dist:,.2f}", delta_color="off")
        q4.metric("Safe Lot", f"{safe_lot:.2f}", f"เสี่ยง {actual_risk_pct:.2f}% (${actual_risk_usd:.2f})" if safe_lot > 0 else "เกินเพดานเสี่ยง", delta_color="off")


# =========================
# TABS
# =========================
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "1. Live Day-Trade Scanner",
    "2. Intraday Backtest",
    "3. H1 Macro & Div",
    "4. H1 Backtest & Stability",
    "5. XGBoost Meta-Label (H1)",
    "6. Trade Journal (SQLite)",
    "7. Monte Carlo ($500)",
])

with tab1:
    st.markdown("#### สถานะทั้ง 3 Setup บนแท่งปิดล่าสุด")
    sc1, sc2, sc3 = st.columns(3)
    for col, title, s_col, sl_col, msg_col in [
        (sc1, "1. Asian Range Breakout", "S1_Side", "S1_SL", "S1_Msg"),
        (sc2, "2. NY Sweep + MSS", "S2_Side", "S2_SL", "S2_Msg"),
        (sc3, "3. Trend Pullback (H1+EMA)", "S3_Side", "S3_SL", "S3_Msg"),
    ]:
        sd = str(ev[s_col])
        sl_v = float(ev[sl_col]) if not np.isnan(ev[sl_col]) else 0.0
        with col:
            if sd == "BUY":
                st.success(f"**{title}**\n\n🟢 BUY | SL แอป `${sl_v:.2f}`\n\n{ev[msg_col]}")
            elif sd == "SELL":
                st.warning(f"**{title}**\n\n🟠 SELL | SL แอป `${sl_v:.2f}`\n\n{ev[msg_col]}")
            else:
                st.info(f"**{title}**\n\nรอสัญญาณ\n\n{ev[msg_col]}")

    st.markdown("#### กราฟระดับสำคัญที่ต้องเฝ้าบน MT5 (100 แท่งล่าสุด)")
    st.line_chart(sig_df[["Close", "EMA_Fast", "EMA_Slow", "Asian_High", "Asian_Low", "PreNY_High", "PreNY_Low"]].tail(100))

    lv1, lv2, lv3, lv4 = st.columns(4)
    lv1.metric("Asian High", "N/A" if np.isnan(ev["Asian_High"]) else f"{float(ev['Asian_High']):,.2f}")
    lv2.metric("Asian Low", "N/A" if np.isnan(ev["Asian_Low"]) else f"{float(ev['Asian_Low']):,.2f}")
    lv3.metric("Pre-NY High", "N/A" if np.isnan(ev["PreNY_High"]) else f"{float(ev['PreNY_High']):,.2f}")
    lv4.metric("Pre-NY Low", "N/A" if np.isnan(ev["PreNY_Low"]) else f"{float(ev['PreNY_Low']):,.2f}")

    st.markdown("#### สัญญาณย้อนหลังล่าสุด")
    hist_sigs = sig_df[sig_df["Setup"] != ""][
        ["Close", "H1_Bias", "Session", "Setup", "Side", "SL_Dist", "TP_Dist", "Reason"]
    ].tail(20).iloc[::-1]
    if hist_sigs.empty:
        st.caption("ยังไม่พบสัญญาณตามเงื่อนไขปัจจุบันในช่วงข้อมูลนี้")
    else:
        st.dataframe(hist_sigs.round(2), use_container_width=True)

with tab2:
    st.subheader(f"Intraday Backtest ({ltf_interval} | {ltf_source_label})")
    bc1, bc2, bc3 = st.columns(3)
    bt_setups = bc1.multiselect("เลือก Setup ที่ทดสอบ", ALL_SETUPS, default=enabled_setups or ALL_SETUPS, key="bt_setups")
    max_hold_hrs = bc2.slider("ถือไม้นานสุด (ชั่วโมง — บังคับปิดจบวัน)", 1, 12, 6)
    compound_eq = bc3.checkbox("ทบต้น Lot ตามทุนปัจจุบัน (Fixed Fractional)", value=True)
    max_hold_bars = max(1, int(max_hold_hrs * 60 / tf_minutes))

    bt_trades, bt_eq, bt_stats = run_intraday_backtest(
        sig_df=sig_df,
        account_usd=account_usd,
        risk_pct=risk_pct,
        max_risk_cap_pct=max_risk_cap_pct,
        contract_mult=contract_mult,
        round_trip_cost=round_trip_cost,
        max_trades_day=max_trades_day,
        daily_loss_limit_pct=daily_loss_limit_pct,
        max_consec_losses=max_consec_losses,
        max_hold_bars=max_hold_bars,
        selected_setups=bt_setups if bt_setups else ALL_SETUPS,
        compound_equity=compound_eq,
        atr_pct_cap=float(atr_pct_cap),
    )

    if bt_stats["trades"] == 0:
        st.warning(
            f"ไม่มีไม้ที่เข้าเงื่อนไข (ถูกข้ามเพราะ SL กว้างเกินเพดาน 0.01 lot: **{bt_stats['skipped_risk']}** สัญญาณ) "
            "— ลองสลับบัญชี Cent, ขยายเพดานเสี่ยง หรือปิดการบังคับ H1 Bias เพื่อตรวจดู"
        )
    else:
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Trades", f"{bt_stats['trades']}", f"ข้าม {bt_stats['skipped_risk']} (Risk Cap)", delta_color="off")
        m2.metric("Net P&L", f"${bt_stats['net_pnl']:+,.2f}", f"{bt_stats['total_ret_pct']:+.2f}%")
        m3.metric("Win Rate", f"{bt_stats['win_rate_pct']:.1f}%")
        m4.metric("Avg R / ไม้", f"{bt_stats['avg_r']:+.2f}R", f"${bt_stats['expectancy_usd']:+.2f}")
        m5.metric("Profit Factor", "inf" if np.isinf(bt_stats["profit_factor"]) else f"{bt_stats['profit_factor']:.2f}")
        m6.metric("Max DD", f"{bt_stats['max_dd_pct']:.2f}%", f"แพ้ติดสูงสุด {bt_stats['max_consec_loss']} ไม้", delta_color="off")

        st.line_chart(bt_eq)
        if len(bt_trades) > 0:
            by_setup = (
                bt_trades.groupby("Setup")
                .agg(
                    Trades=("PnL_USD", "count"),
                    Win_Rate=("PnL_USD", lambda s: round((s > 0).mean() * 100.0, 1)),
                    Total_PnL=("PnL_USD", "sum"),
                    Avg_R=("R_Mult", "mean"),
                )
                .round(2)
            )
            st.dataframe(by_setup, use_container_width=True)
            st.dataframe(bt_trades.iloc[::-1], use_container_width=True)
            st.download_button(
                "Export ผล Backtest (CSV)",
                bt_trades.to_csv(index=False).encode("utf-8"),
                f"xauusd_daytrade_bt_{ltf_interval}.csv",
                "text/csv",
            )

with tab3:
    col1, col2 = st.columns(2)
    with col1:
        st.line_chart(pd.DataFrame({
            "Gold (H1)": df_htf["Close"] / df_htf["Close"].iloc[0] * 100.0,
            "DXY (H1)": df_htf["DXY"] / df_htf["DXY"].iloc[0] * 100.0,
        }))
    with col2:
        st.line_chart(df_htf[["Div_Z", "Corr_DXY"]].tail(300))
    st.dataframe(
        df_htf[["Close", "DXY", "Bias", "ATR", "ATR_Pct", "Corr_DXY", "Div_Z", "Div_Signal"]].tail(20).round(2),
        use_container_width=True,
    )

with tab4:
    st.subheader("H1 Macro Backtest & Stability (ใช้โมดูล analytics.py เดิม)")
    b1, b2, b3 = st.columns(3)
    allow_short = b1.checkbox("เปิดฝั่ง SHORT (H1)", value=True)
    use_div_filter = b2.checkbox("ใช้ Divergence Filter (H1)", value=True)
    min_atr_pct = b3.slider("ATR Pct ขั้นต่ำ (H1)", 0, 80, 20, 5)

    res_h1 = run_backtest(df_htf, account_usd, round_trip_cost, min_atr_pct, div_thresh, allow_short, use_div_filter)
    h1m1, h1m2, h1m3, h1m4, h1m5 = st.columns(5)
    h1m1.metric("Return", f"{res_h1['total_ret_pct']:+.2f}%")
    h1m2.metric("Max DD", f"{res_h1['max_dd_pct']:.2f}%")
    h1m3.metric("Sharpe*", f"{res_h1['sharpe']:.2f}")
    h1m4.metric("Win Rate", f"{res_h1['win_rate_pct']:.1f}%")
    h1m5.metric("PF", "inf" if np.isinf(res_h1["profit_factor"]) else f"{res_h1['profit_factor']:.2f}")
    st.caption("*ฟังก์ชัน Sharpe ใน analytics.py เดิมตั้งฐาน Annualize สำหรับแท่งรายวัน จึงอาจสูงเกินจริงเมื่อรันบนแท่ง H1")
    st.line_chart(res_h1["equity"])

    if st.button("รัน Stability Grid & Walk-Forward OOS (อาจใช้เวลาหลายวินาที)"):
        grid = parameter_stability_grid(gold_htf, dxy_htf, account_usd, round_trip_cost)
        if not grid.empty:
            st.dataframe(grid.sort_values("OOS_Sharpe", ascending=False), use_container_width=True)
        wf_summary, wf_curve = rolling_walk_forward(df_htf, account_usd, round_trip_cost, 20, div_thresh, True, 252, 63)
        if not wf_curve.empty:
            st.line_chart(wf_curve)
            st.dataframe(wf_summary, use_container_width=True)

with tab5:
    st.subheader("XGBoost Meta-Label (H1 Macro Filter)")
    st.caption(f"Threshold จาก Sidebar: `{meta_thresh:.2f}` (เปิดติ๊กใน Sidebar เพื่อนำมาใช้กรองจุดเข้าจริง)")
    if not use_meta_filter:
        if st.button("รัน XGBoost Meta-Label (H1)"):
            try:
                p_run, met_run = xgboost_meta_labeling(df_htf, round_trip_cost, 20, True)
                lp = met_run.get("latest_prob", np.nan)
                c_a, c_b, c_c = st.columns(3)
                c_a.metric("Samples", f"{met_run['samples']}")
                c_b.metric("OOS Acc (0.5)", "N/A" if "test_acc" not in met_run else f"{met_run['test_acc']*100:.1f}%")
                c_c.metric("Latest Meta Prob", "N/A" if np.isnan(lp) else f"{lp*100:.1f}%")
                mr = run_backtest(df_htf, account_usd, round_trip_cost, 20, div_thresh, True, True, meta_prob=p_run, meta_thresh=meta_thresh)
                st.line_chart(mr["equity"])
            except Exception as exc:
                st.warning(f"รันไม่สำเร็จ: {exc}")
    else:
        if meta_error:
            st.warning(f"รันไม่สำเร็จ: {meta_error}")
        else:
            c_a, c_b, c_c = st.columns(3)
            c_a.metric("Samples", f"{meta_metrics['samples']}")
            c_b.metric("OOS Acc (0.5)", "N/A" if "test_acc" not in meta_metrics else f"{meta_metrics['test_acc']*100:.1f}%")
            c_c.metric("Latest Meta Prob", "N/A" if np.isnan(last_meta_prob) else f"{last_meta_prob*100:.1f}%")
            mr = run_backtest(df_htf, account_usd, round_trip_cost, 20, div_thresh, True, True, meta_prob=meta_probs, meta_thresh=meta_thresh)
            st.line_chart(mr["equity"])

with tab6:
    st.subheader("Trade Journal (SQLite + เซฟมือ CSV)")
    st.info(f"สรุปวันนี้ ({today_str}): เทรดไปแล้ว **{today_cnt}/{max_trades_day}** ไม้ | P&L: **${today_pnl:+.2f}** | แพ้ติดล่าสุด: **{today_consec}** ไม้")
    with st.form("journal_form", clear_on_submit=True):
        f1, f2, f3, f4 = st.columns(4)
        trade_date = f1.date_input("วันที่", value=now_bkk.date())
        default_side_idx = 1 if (active_side == "SELL" or (not active_side and h1_dir == "BEAR")) else 0
        side = f2.selectbox("ฝั่ง", ["LONG", "SHORT"], index=default_side_idx)
        entry_px = f3.number_input("ราคาเข้า", min_value=0.0, value=float(round(spot_entry, 2)), step=0.1)
        exit_px = f4.number_input("ราคาออก", min_value=0.0, value=float(round(spot_entry, 2)), step=0.1)

        f5, f6, f7 = st.columns(3)
        lots = f5.number_input("Lot", min_value=0.01, value=float(max(safe_lot, 0.01)), step=0.01)
        planned_sl = f6.number_input("SL ตามแผน ($/oz)", min_value=0.1, value=float(max(round(active_sl_dist, 2), 0.1)), step=0.1)
        note = f7.text_input("หมายเหตุ / Setup", value=active_setup_name or "Day Trade")

        if st.form_submit_button("บันทึกลง SQLite"):
            diff = (exit_px - entry_px) if side == "LONG" else (entry_px - exit_px)
            pnl = (diff - round_trip_cost) * lots * contract_mult
            r_mult = diff / planned_sl if planned_sl > 0 else 0.0
            insert_trade({
                "date": str(trade_date), "side": side, "entry": entry_px, "exit": exit_px,
                "lots": lots, "planned_sl_oz": planned_sl, "pnl_usd": round(pnl, 2),
                "r_multiple": round(r_mult, 2), "note": note,
            })
            st.success("บันทึกลง SQLite แล้ว")
            st.rerun()

    raw_jdf = load_trades_with_id()
    c_dl, c_up = st.columns([1, 2])
    if not raw_jdf.empty:
        c_dl.download_button(
            "Export CSV (เซฟมือ)",
            raw_jdf.drop(columns=["id"]).to_csv(index=False).encode("utf-8"),
            "xauusd_journal.csv",
            "text/csv",
        )
    uploaded = c_up.file_uploader("Import CSV สำรอง", type=["csv"])
    if uploaded is not None:
        imported = import_csv_trades(pd.read_csv(uploaded))
        st.success(f"นำเข้า {imported} แถวแล้ว")
        st.rerun()

    if not raw_jdf.empty:
        raw_jdf["date_dt"] = pd.to_datetime(raw_jdf["date"], errors="coerce")
        min_d, max_d = raw_jdf["date_dt"].min().date(), raw_jdf["date_dt"].max().date()
        g1, g2, g3 = st.columns([2, 1, 2])
        date_range = g1.date_input("ช่วงวันที่", value=(min_d, max_d), min_value=min_d, max_value=max_d)
        side_filter = g2.multiselect("ฝั่ง", ["LONG", "SHORT"], default=["LONG", "SHORT"])
        note_query = g3.text_input("ค้นหาหมายเหตุ", placeholder="เช่น Asian, NY Sweep")

        jdf = raw_jdf[raw_jdf["side"].isin(side_filter)].copy()
        if isinstance(date_range, tuple) and len(date_range) == 2:
            jdf = jdf[(jdf["date_dt"].dt.date >= date_range[0]) & (jdf["date_dt"].dt.date <= date_range[1])]
        if note_query.strip():
            jdf = jdf[jdf["note"].fillna("").str.contains(note_query.strip(), case=False, na=False)]

        if not jdf.empty:
            jdf_chron = jdf.sort_values(["date_dt", "id"]).copy()
            equity_curve = account_usd + jdf_chron["pnl_usd"].cumsum()
            j_dd = (equity_curve - equity_curve.cummax()) / equity_curve.cummax().replace(0, np.nan) * 100.0

            jk1, jk2, jk3, jk4 = st.columns(4)
            jk1.metric("Filtered P&L", f"${jdf['pnl_usd'].sum():+,.2f}")
            jk2.metric("Avg R-Multiple", f"{jdf['r_multiple'].mean():+.2f}R")
            jk3.metric("Trades", f"{len(jdf)}")
            jk4.metric("Journal Max DD", f"{j_dd.min():.2f}%")
            st.line_chart(equity_curve.reset_index(drop=True))
            st.dataframe(jdf.drop(columns=["date_dt"]), use_container_width=True)

            d1, d2 = st.columns([2, 1])
            del_id = d1.selectbox("เลือก ID ไม้ที่ต้องการลบ", options=jdf["id"].tolist())
            if d2.button("ลบรายการนี้"):
                delete_trade(int(del_id))
                st.success(f"ลบ ID {del_id} แล้ว")
                st.rerun()

with tab7:
    st.subheader("Monte Carlo Risk & Stress Lab ($500)")
    mc1, mc2, mc3, mc4 = st.columns(4)
    source_mode = mc1.selectbox(
        "แหล่งผลตอบแทน",
        ["Intraday Day-Trade Returns", "Trade Journal (SQLite)", "H1 Macro Backtest Returns"],
    )
    n_sims = mc2.selectbox("จำนวนรอบจำลอง", [300, 500, 1000, 2000], index=2)
    block_size = mc3.slider("Block Size", 1, 15, 5)
    ruin_dd_pct = mc4.slider("Ruin Threshold Max DD (%)", -70, -10, -30, 5)

    if st.button("รัน Monte Carlo"):
        if source_mode == "Intraday Day-Trade Returns":
            if bt_trades.empty or len(bt_trades) < 15:
                st.warning("ผล Backtest เทรดสั้นมีน้อยกว่า 15 ไม้ (ลองขยายช่วง/อัปโหลด MT5 CSV หรือสลับแหล่งข้อมูล)")
                st.stop()
            ret_series = (bt_trades["PnL_USD"] / account_usd).reset_index(drop=True)
            hv_ret_series = None
        elif source_mode == "Trade Journal (SQLite)":
            jdf = load_trades_with_id()
            if jdf.empty or len(jdf) < 15:
                st.warning("ต้องมีไม้ใน Trade Journal อย่างน้อย 15 ไม้ขึ้นไป")
                st.stop()
            ret_series = (jdf["pnl_usd"] / account_usd).reset_index(drop=True)
            hv_ret_series = None
        else:
            base_res = run_backtest(df_htf, account_usd, round_trip_cost, 20, div_thresh, True, True)
            ret_series = base_res["equity"].pct_change().dropna()
            hv_ret_series = ret_series.reindex(df_htf.index[df_htf["ATR_Pct"] >= 75.0]).dropna()

        mc = monte_carlo_suite(
            returns=ret_series,
            high_vol_returns=hv_ret_series,
            account_usd=account_usd,
            n_sims=int(n_sims),
            block_size=int(block_size),
            ruin_dd_pct=float(ruin_dd_pct),
            base_risk_pct=float(risk_pct),
        )

        if not mc.get("ok"):
            st.warning("ข้อมูลผลตอบแทนน้อยเกินไปสำหรับการจำลอง")
        else:
            sug_risk = mc["suggested_risk_pct"]
            before_risk_usd = account_usd * (risk_pct / 100.0) * guard_mult
            after_risk_usd = account_usd * (sug_risk / 100.0) * guard_mult
            before_lots, *_ = calc_safe_lot(
                before_risk_usd, active_sl_dist, contract_mult, account_usd, max_risk_cap_pct, guard_mult
            )
            after_lots, *_ = calc_safe_lot(
                after_risk_usd, active_sl_dist, contract_mult, account_usd, max_risk_cap_pct, guard_mult
            )

            mk1, mk2, mk3 = st.columns(3)
            mk1.metric("Risk of Ruin", f"{mc['ruin_prob']:.2f}%")
            mk2.metric("Risk ก่อนปรับ (Guard แล้ว)", f"{risk_pct*guard_mult:.2f}% | ${before_risk_usd:,.2f} | {before_lots:.2f} lot")
            mk3.metric("Risk หลังปรับ (MC)", f"{sug_risk*guard_mult:.2f}% | ${after_risk_usd:,.2f} | {after_lots:.2f} lot")

            st.line_chart(mc["bands"])
            st.dataframe(mc["summary"], use_container_width=True)
            if not mc["stress"].empty:
                st.dataframe(mc["stress"], use_container_width=True)
