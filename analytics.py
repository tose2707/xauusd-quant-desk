from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier


def compute_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift(1)).abs(),
            (df["Low"] - df["Close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window).mean()


def build_features(
    gold: pd.DataFrame,
    dxy: pd.DataFrame,
    ema_fast_n: int = 20,
    ema_slow_n: int = 50,
    atr_win: int = 14,
    corr_win: int = 60,
    div_thresh: float = 1.25,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "Open": gold["Open"],
            "High": gold["High"],
            "Low": gold["Low"],
            "Close": gold["Close"],
            "DXY": dxy["Close"],
        }
    ).dropna()

    df["ATR"] = compute_atr(df, atr_win)
    df["ATR_Pct"] = df["ATR"].rank(pct=True) * 100.0
    df["EMA_Fast"] = df["Close"].ewm(span=ema_fast_n, adjust=False).mean()
    df["EMA_Slow"] = df["Close"].ewm(span=ema_slow_n, adjust=False).mean()
    df["EMA_Spread_Pct"] = (df["EMA_Fast"] - df["EMA_Slow"]) / df["Close"].replace(0, np.nan)

    df["Ret_Gold"] = df["Close"].pct_change()
    df["Ret_DXY"] = df["DXY"].pct_change()
    df["Vol_20"] = df["Ret_Gold"].rolling(20).std()
    df["Corr_DXY"] = df["Ret_Gold"].rolling(corr_win).corr(df["Ret_DXY"])

    cov = df["Ret_Gold"].rolling(corr_win).cov(df["Ret_DXY"])
    var_dxy = df["Ret_DXY"].rolling(corr_win).var()
    beta = cov / (var_dxy + 1e-12)
    resid = df["Ret_Gold"] - beta * df["Ret_DXY"]
    df["Div_Z"] = (resid - resid.rolling(corr_win).mean()) / (resid.rolling(corr_win).std() + 1e-12)

    def label_div(z: float) -> str:
        if np.isnan(z):
            return "N/A"
        if z >= div_thresh:
            return "Gold Rich vs DXY (Caution Long)"
        if z <= -div_thresh:
            return "Gold Cheap vs DXY (Watch Rebound)"
        return "Aligned / Neutral"

    df["Div_Signal"] = df["Div_Z"].apply(label_div)
    df["Bias"] = np.where(df["EMA_Fast"] > df["EMA_Slow"], "BULL", "BEAR")
    return df


def risk_guard_multiplier(atr_pct: float, div_z: float, div_thresh: float) -> tuple[float, list[str]]:
    mult = 1.0
    reasons: list[str] = []
    if not np.isnan(atr_pct) and atr_pct >= 90:
        mult *= 0.5
        reasons.append("ATR >= 90th pct (Spike risk -> cut size 50%)")
    elif not np.isnan(atr_pct) and atr_pct <= 15:
        mult *= 0.75
        reasons.append("ATR <= 15th pct (Low vol / squeeze -> cut size 25%)")
    if not np.isnan(div_z) and abs(div_z) >= div_thresh * 1.4:
        mult *= 0.5
        reasons.append("Extreme DXY divergence -> cut size 50%")
    return mult, reasons


def _candidate_side(df: pd.DataFrame, min_atr_pct: float, allow_short: bool) -> pd.Series:
    long_sig = (df["EMA_Fast"] > df["EMA_Slow"]) & (df["ATR_Pct"] >= min_atr_pct)
    short_sig = (df["EMA_Fast"] < df["EMA_Slow"]) & (df["ATR_Pct"] >= min_atr_pct)
    side = np.where(long_sig, 1, np.where(short_sig & allow_short, -1, 0))
    return pd.Series(side, index=df.index)


def run_backtest(
    df: pd.DataFrame,
    account_usd: float,
    round_trip_cost_usd: float,
    min_atr_pct: float,
    div_thresh: float,
    allow_short: bool = True,
    use_div_filter: bool = True,
    meta_prob: pd.Series | None = None,
    meta_thresh: float = 0.55,
) -> dict:
    raw_side = _candidate_side(df, min_atr_pct, allow_short)
    if use_div_filter:
        raw_side = raw_side.where(~((raw_side == 1) & (df["Div_Z"] >= div_thresh)), 0)
        raw_side = raw_side.where(~((raw_side == -1) & (df["Div_Z"] <= -div_thresh)), 0)

    if meta_prob is not None:
        aligned_prob = meta_prob.reindex(df.index).fillna(0.0)
        raw_side = raw_side.where(aligned_prob >= meta_thresh, 0)

    pos = raw_side.astype(float).shift(1).fillna(0.0)
    flips = (pos != pos.shift(1).fillna(0.0)) & (pos != 0.0)
    cost_ret = (flips.astype(float) * round_trip_cost_usd) / df["Close"].replace(0, np.nan)
    strat_ret = (pos * df["Ret_Gold"] - cost_ret).fillna(0.0)

    equity = account_usd * (1.0 + strat_ret).cumprod()
    peak = equity.cummax()
    dd = (equity - peak) / peak

    active = strat_ret[pos != 0.0]
    gross_win = active[active > 0].sum()
    gross_loss = abs(active[active < 0].sum())
    profit_factor = float(gross_win / gross_loss) if gross_loss > 0 else np.inf
    ann_vol = float(strat_ret.std() * np.sqrt(252))
    ann_ret = float(strat_ret.mean() * 252)

    return {
        "equity": equity,
        "drawdown_pct": dd * 100.0,
        "max_dd_pct": float(dd.min() * 100.0),
        "total_ret_pct": float((equity.iloc[-1] / account_usd - 1.0) * 100.0),
        "win_rate_pct": float((active > 0).mean() * 100.0) if len(active) else 0.0,
        "profit_factor": profit_factor,
        "sharpe": float(ann_ret / ann_vol) if ann_vol > 0 else 0.0,
        "entries": int(flips.sum()),
    }


def parameter_stability_grid(
    gold: pd.DataFrame,
    dxy: pd.DataFrame,
    account_usd: float,
    round_trip_cost_usd: float,
) -> pd.DataFrame:
    rows = []
    for fast_n, slow_n in [(10, 30), (20, 50), (20, 100), (30, 100)]:
        for atr_win in [10, 14, 21]:
            feat = build_features(gold, dxy, fast_n, slow_n, atr_win, 60, 1.25)
            split = int(len(feat) * 0.7)
            if split < 120:
                continue
            is_res = run_backtest(feat.iloc[:split], account_usd, round_trip_cost_usd, 20, 1.25)
            oos_res = run_backtest(feat.iloc[split:], account_usd, round_trip_cost_usd, 20, 1.25)
            rows.append({
                "EMA": f"{fast_n}/{slow_n}",
                "ATR": atr_win,
                "IS_Ret_%": round(is_res["total_ret_pct"], 1),
                "OOS_Ret_%": round(oos_res["total_ret_pct"], 1),
                "OOS_Sharpe": round(oos_res["sharpe"], 2),
                "OOS_MaxDD_%": round(oos_res["max_dd_pct"], 1),
            })
    return pd.DataFrame(rows)


def rolling_walk_forward(
    df: pd.DataFrame,
    account_usd: float,
    round_trip_cost_usd: float,
    min_atr_pct: float,
    div_thresh: float,
    allow_short: bool = True,
    train_bars: int = 252,
    test_bars: int = 63,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    oos_segments = []
    n = len(df)
    start = train_bars
    fold = 1

    while start + test_bars <= n:
        train_df = df.iloc[start - train_bars : start]
        test_df = df.iloc[start : start + test_bars]

        is_res = run_backtest(train_df, account_usd, round_trip_cost_usd, min_atr_pct, div_thresh, allow_short, True)
        oos_res = run_backtest(test_df, account_usd, round_trip_cost_usd, min_atr_pct, div_thresh, allow_short, True)

        records.append({
            "fold": fold,
            "start": str(test_df.index[0].date()) if hasattr(test_df.index[0], "date") else str(test_df.index[0]),
            "end": str(test_df.index[-1].date()) if hasattr(test_df.index[-1], "date") else str(test_df.index[-1]),
            "IS_Ret_%": round(is_res["total_ret_pct"], 1),
            "OOS_Ret_%": round(oos_res["total_ret_pct"], 1),
            "OOS_Sharpe": round(oos_res["sharpe"], 2),
            "OOS_MaxDD_%": round(oos_res["max_dd_pct"], 1),
        })

        seg_ret = oos_res["equity"].pct_change().fillna(0.0)
        oos_segments.append(seg_ret)
        start += test_bars
        fold += 1

    summary = pd.DataFrame(records)
    if not oos_segments:
        return summary, pd.DataFrame()

    stitched_ret = pd.concat(oos_segments)
    stitched_eq = account_usd * (1.0 + stitched_ret).cumprod()
    return summary, pd.DataFrame({"OOS_Equity": stitched_eq})


def xgboost_meta_labeling(
    df: pd.DataFrame,
    round_trip_cost_usd: float,
    min_atr_pct: float,
    allow_short: bool = True,
    train_ratio: float = 0.7,
    embargo_bars: int = 5,
) -> tuple[pd.Series, dict]:
    feat_cols = ["ATR_Pct", "EMA_Spread_Pct", "Vol_20", "Corr_DXY", "Div_Z", "Ret_DXY"]
    work = df.copy()
    side = _candidate_side(work, min_atr_pct, allow_short)

    next_ret = work["Ret_Gold"].shift(-1)
    cost_frac = round_trip_cost_usd / work["Close"].replace(0, np.nan)
    net_next_ret = side * next_ret - (side.abs() * cost_frac)
    y = (net_next_ret > 0).astype(int)

    X = work[feat_cols].shift(1)
    valid = X.notna().all(axis=1) & next_ret.notna() & (side != 0)
    work_v = work.loc[valid]
    X_v = X.loc[valid]
    y_v = y.loc[valid]

    probs = pd.Series(index=df.index, dtype=float)
    metrics = {"samples": int(len(work_v)), "latest_prob": np.nan}

    if len(work_v) < 120:
        return probs, metrics

    split_idx = int(len(work_v) * train_ratio)
    train_end = max(1, split_idx - embargo_bars)
    X_train, y_train = X_v.iloc[:train_end], y_v.iloc[:train_end]
    X_test, y_test = X_v.iloc[split_idx:], y_v.iloc[split_idx:]

    if len(X_test) == 0 or y_train.nunique() < 2:
        return probs, metrics

    model = XGBClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    test_proba = model.predict_proba(X_test)[:, 1]
    probs.loc[X_test.index] = test_proba

    model.fit(X_v, y_v)
    latest_row = work[feat_cols].iloc[[-1]]
    if not latest_row.isna().any().any():
        metrics["latest_prob"] = float(model.predict_proba(latest_row)[0, 1])

    pred_label = (test_proba >= 0.5).astype(int)
    metrics["test_acc"] = float((pred_label == y_test.values).mean())
    metrics["test_pos_rate"] = float(y_test.mean())
    return probs, metrics


def _bootstrap_curves(
    clean: np.ndarray,
    account_usd: float,
    n_sims: int,
    horizon: int,
    block_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    eff_block = max(1, min(block_size, len(clean)))
    n_blocks = int(np.ceil(horizon / eff_block))
    max_start = max(0, len(clean) - eff_block)

    sim_curves = np.empty((n_sims, horizon + 1), dtype=float)
    sim_curves[:, 0] = account_usd
    max_dds = np.empty(n_sims, dtype=float)
    end_rets = np.empty(n_sims, dtype=float)

    for i in range(n_sims):
        starts = rng.integers(0, max_start + 1, size=n_blocks) if max_start > 0 else np.zeros(n_blocks, dtype=int)
        sampled = np.concatenate([clean[s : s + eff_block] for s in starts])[:horizon]
        curve = account_usd * np.cumprod(1.0 + sampled)
        sim_curves[i, 1:] = curve

        peak = np.maximum.accumulate(curve)
        dd = (curve - peak) / np.where(peak == 0, np.nan, peak)
        max_dds[i] = float(np.nanmin(dd) * 100.0)
        end_rets[i] = float((curve[-1] / account_usd - 1.0) * 100.0)

    return sim_curves, max_dds, end_rets


def monte_carlo_suite(
    returns: pd.Series,
    high_vol_returns: pd.Series | None = None,
    account_usd: float = 10000.0,
    n_sims: int = 1000,
    horizon: int | None = None,
    block_size: int = 5,
    ruin_dd_pct: float = -30.0,
    base_risk_pct: float = 1.0,
    seed: int = 42,
) -> dict:
    clean = pd.Series(returns).dropna().to_numpy(dtype=float)
    if len(clean) < 20:
        return {"ok": False}

    h = horizon or len(clean)
    curves, max_dds, end_rets = _bootstrap_curves(clean, account_usd, n_sims, h, block_size, seed)

    pcts = [5, 25, 50, 75, 95]
    band_df = pd.DataFrame({f"P{p}": np.percentile(curves, p, axis=0) for p in pcts})

    ruin_prob = float((max_dds <= ruin_dd_pct).mean() * 100.0)
    p5_dd = float(np.percentile(max_dds, 5))
    target_dd = abs(ruin_dd_pct)
    suggested_risk_pct = (
        base_risk_pct * (target_dd / abs(p5_dd)) if p5_dd < 0 and target_dd > 0 else base_risk_pct
    )
    suggested_risk_pct = float(np.clip(suggested_risk_pct, 0.1, 5.0))

    summary = pd.DataFrame(
        {
            "Metric": ["Ending Return (%)", "Max Drawdown (%)", "Prob. Loss (%)", f"Risk of Ruin (<={ruin_dd_pct:.0f}%)"],
            "P5 / Worst": [
                round(float(np.percentile(end_rets, 5)), 2),
                round(p5_dd, 2),
                round(float((end_rets < 0).mean() * 100.0), 1),
                round(ruin_prob, 2),
            ],
            "Median (P50)": [
                round(float(np.percentile(end_rets, 50)), 2),
                round(float(np.percentile(max_dds, 50)), 2),
                np.nan,
                np.nan,
            ],
            "P95 / Best": [
                round(float(np.percentile(end_rets, 95)), 2),
                round(float(np.percentile(max_dds, 95)), 2),
                np.nan,
                np.nan,
            ],
        }
    )

    stress_summary = pd.DataFrame()
    if high_vol_returns is not None:
        hv = pd.Series(high_vol_returns).dropna().to_numpy(dtype=float)
        if len(hv) >= 15:
            _, hv_dds, hv_rets = _bootstrap_curves(
                hv,
                account_usd,
                max(300, n_sims // 2),
                min(h, len(hv)),
                max(1, min(block_size, 3)),
                seed + 99,
            )
            stress_summary = pd.DataFrame(
                {
                    "Scenario": ["Normal Block Bootstrap", "High-Vol Stress (ATR >= 75th)"],
                    "P5_Ret_%": [round(float(np.percentile(end_rets, 5)), 2), round(float(np.percentile(hv_rets, 5)), 2)],
                    "P50_Ret_%": [round(float(np.percentile(end_rets, 50)), 2), round(float(np.percentile(hv_rets, 50)), 2)],
                    "P5_MaxDD_%": [round(p5_dd, 2), round(float(np.percentile(hv_dds, 5)), 2)],
                    "Ruin_Prob_%": [round(ruin_prob, 2), round(float((hv_dds <= ruin_dd_pct).mean() * 100.0), 2)],
                }
            )

    return {
        "ok": True,
        "summary": summary,
        "bands": band_df,
        "stress": stress_summary,
        "ruin_prob": ruin_prob,
        "suggested_risk_pct": suggested_risk_pct,
    }
