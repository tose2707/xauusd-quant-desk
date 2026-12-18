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

st.set_page_config(page_title="XAUUSD Quant Desk Pro", layout="wide")
st.title("XAUUSD Quant Decision Desk (Pro)")

with st.sidebar:
    st.header("Data & Regime")
    period = st.selectbox("ช่วงย้อนหลัง", ["1y", "2y", "5y", "10y"], index=2)
    interval = st.selectbox("Timeframe", ["1d", "1h"], index=0)
    ema_fast_n = st.slider("EMA Fast", 10, 50, 20)
    ema_slow_n = st.slider("EMA Slow", 30, 200, 50)
    atr_win = st.slider("ATR Window", 7, 30, 14)
    corr_win = st.slider("Rolling Corr Window (DXY)", 20, 120, 60)
    div_thresh = st.slider("Divergence Threshold (z)", 0.5, 2.5, 1.25, 0.25)

    st.header("Risk & Cost")
    account_usd = st.number_input("ทุนจำลอง (USD)", min_value=100.0, value=10000.0, step=500.0)
    risk_pct = st.slider("ความเสี่ยงฐานต่อไม้ (%)", 0.25, 3.0, 1.0, 0.25)
    sl_mult = st.slider("SL Multiplier (x ATR)", 0.5, 3.0, 1.5, 0.25)
    tp_mult = st.slider("TP Multiplier (x ATR)", 0.5, 5.0, 2.5, 0.25)
    spread_usd = st.number_input("Spread ($/oz)", min_value=0.0, value=0.35, step=0.05)
    slippage_usd = st.number_input("Slippage ต่อฝั่ง ($/oz)", min_value=0.0, value=0.25, step=0.05)
    contract_mult = st.number_input("มูลค่าต่อ 1.00 lot ต่อ $1", min_value=1.0, value=100.0, step=10.0)


@st.cache_data(ttl=600)
def load_ohlc(ticker: str, period: str, interval: str) -> pd.DataFrame:
    eff_period = "730d" if interval == "1h" and period in ("5y", "10y") else period
    df = yf.download(ticker, period=eff_period, interval=interval, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


gold = load_ohlc("GC=F", period, interval)
dxy = load_ohlc("DX-Y.NYB", period, interval)

if gold.empty or dxy.empty:
    st.error("ดึงข้อมูล GC=F หรือ DX-Y.NYB ไม่สำเร็จ")
    st.stop()

df = build_features(gold, dxy, ema_fast_n, ema_slow_n, atr_win, corr_win, div_thresh)
if df.empty:
    st.warning("ข้อมูลไม่เพียงพอ")
    st.stop()

last = df.iloc[-1]
guard_mult, guard_reasons = risk_guard_multiplier(float(last["ATR_Pct"]), float(last["Div_Z"]), div_thresh)
adj_risk_usd = account_usd * (risk_pct / 100.0) * guard_mult
sl_dist = float(last["ATR"] * sl_mult)
tp_dist = float(last["ATR"] * tp_mult)
round_trip_cost = spread_usd + 2.0 * slippage_usd
adj_lots = adj_risk_usd / (sl_dist * contract_mult) if sl_dist > 0 else 0.0

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("GC=F Last", f"{last['Close']:,.2f}")
c2.metric("ATR", f"{last['ATR']:,.2f}")
c3.metric("ATR Pct", f"{last['ATR_Pct']:.0f}%")
c4.metric("Corr DXY", "N/A" if np.isnan(last["Corr_DXY"]) else f"{last['Corr_DXY']:.2f}")
c5.metric("Guard Mult", f"{guard_mult:.2f}x")
c6.metric("Adj. Lot", f"{adj_lots:.2f}")

if guard_reasons:
    st.warning("Risk Guard Active: " + " | ".join(guard_reasons))
else:
    st.success(f"Bias: **{last['Bias']}** | Div: **{last['Div_Signal']}** (z={last['Div_Z']:.2f}) | SL: **${sl_dist:,.2f}** | TP: **${tp_dist:,.2f}**")

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "1. Macro & Divergence",
    "2. Backtest",
    "3. Stability Grid",
    "4. Walk-Forward OOS",
    "5. XGBoost Meta-Label",
    "6. Trade Journal (SQLite)",
    "7. Monte Carlo",
])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.line_chart(pd.DataFrame({
            "Gold": df["Close"] / df["Close"].iloc[0] * 100.0,
            "DXY": df["DXY"] / df["DXY"].iloc[0] * 100.0,
        }))
    with col2:
        st.line_chart(df[["Div_Z", "Corr_DXY"]].tail(300))
    st.dataframe(df[["Close", "DXY", "Bias", "ATR", "ATR_Pct", "Corr_DXY", "Div_Z", "Div_Signal"]].tail(20).round(2), use_container_width=True)

with tab2:
    b1, b2, b3 = st.columns(3)
    allow_short = b1.checkbox("เปิดฝั่ง SHORT", value=True)
    use_div_filter = b2.checkbox("ใช้ Divergence Filter", value=True)
    min_atr_pct = b3.slider("ATR Pct ขั้นต่ำ", 0, 80, 20, 5)

    res = run_backtest(df, account_usd, round_trip_cost, min_atr_pct, div_thresh, allow_short, use_div_filter)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Return", f"{res['total_ret_pct']:+.2f}%")
    m2.metric("Max DD", f"{res['max_dd_pct']:.2f}%")
    m3.metric("Sharpe", f"{res['sharpe']:.2f}")
    m4.metric("Win Rate", f"{res['win_rate_pct']:.1f}%")
    m5.metric("PF", "inf" if np.isinf(res["profit_factor"]) else f"{res['profit_factor']:.2f}")
    st.line_chart(res["equity"])
    st.line_chart(res["drawdown_pct"])

with tab3:
    grid = parameter_stability_grid(gold, dxy, account_usd, round_trip_cost)
    st.dataframe(grid.sort_values("OOS_Sharpe", ascending=False) if not grid.empty else grid, use_container_width=True)

with tab4:
    w1, w2 = st.columns(2)
    train_bars = w1.slider("Train Window (bars)", 120, 504, 252, 21)
    test_bars = w2.slider("Test Window (bars)", 21, 126, 63, 21)
    wf_summary, wf_curve = rolling_walk_forward(df, account_usd, round_trip_cost, 20, div_thresh, True, train_bars, test_bars)
    if wf_curve.empty:
        st.info("ข้อมูลสั้นเกินไปสำหรับ Rolling Walk-Forward")
    else:
        st.line_chart(wf_curve)
        st.dataframe(wf_summary, use_container_width=True)

with tab5:
    meta_thresh = st.slider("Meta-Label Probability Threshold", 0.45, 0.75, 0.55, 0.01)
    probs, meta_metrics = xgboost_meta_labeling(df, round_trip_cost, 20, True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Samples", f"{meta_metrics['samples']}")
    m2.metric("OOS Acc (0.5)", "N/A" if "test_acc" not in meta_metrics else f"{meta_metrics['test_acc']*100:.1f}%")
    m3.metric("Latest Meta Prob", "N/A" if np.isnan(meta_metrics["latest_prob"]) else f"{meta_metrics['latest_prob']*100:.1f}%")
    meta_res = run_backtest(df, account_usd, round_trip_cost, 20, div_thresh, True, True, meta_prob=probs, meta_thresh=meta_thresh)
    st.line_chart(meta_res["equity"])

with tab6:
    st.subheader("Trade Journal (SQLite + เซฟมือ CSV)")
    with st.form("journal_form", clear_on_submit=True):
        f1, f2, f3, f4 = st.columns(4)
        trade_date = f1.date_input("วันที่")
        side = f2.selectbox("ฝั่ง", ["LONG", "SHORT"])
        entry_px = f3.number_input("ราคาเข้า", min_value=0.0, value=float(round(last["Close"], 2)), step=0.5)
        exit_px = f4.number_input("ราคาออก", min_value=0.0, value=float(round(last["Close"], 2)), step=0.5)

        f5, f6, f7 = st.columns(3)
        lots = f5.number_input("Lot", min_value=0.01, value=float(round(max(adj_lots, 0.01), 2)), step=0.01)
        planned_sl = f6.number_input("SL ตามแผน ($/oz)", min_value=0.1, value=float(round(sl_dist, 2)), step=0.5)
        note = f7.text_input("หมายเหตุ")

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
        note_query = g3.text_input("ค้นหาหมายเหตุ", placeholder="เช่น NY overlap, FOMC")

        jdf = raw_jdf[raw_jdf["side"].isin(side_filter)].copy()
        if isinstance(date_range, tuple) and len(date_range) == 2:
            jdf = jdf[(jdf["date_dt"].dt.date >= date_range[0]) & (jdf["date_dt"].dt.date <= date_range[1])]
        if note_query.strip():
            jdf = jdf[jdf["note"].fillna("").str.contains(note_query.strip(), case=False, na=False)]

        if not jdf.empty:
            jdf_chron = jdf.sort_values(["date_dt", "id"]).copy()
            equity_curve = account_usd + jdf_chron["pnl_usd"].cumsum()
            j_dd = (equity_curve - equity_curve.cummax()) / equity_curve.cummax().replace(0, np.nan) * 100.0

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Filtered P&L", f"${jdf['pnl_usd'].sum():+,.2f}")
            k2.metric("Avg R-Multiple", f"{jdf['r_multiple'].mean():+.2f}R")
            k3.metric("Trades", f"{len(jdf)}")
            k4.metric("Journal Max DD", f"{j_dd.min():.2f}%")
            st.line_chart(equity_curve.reset_index(drop=True))

            summary_rows = []
            for s in ["LONG", "SHORT"]:
                sub = jdf[jdf["side"] == s]
                if not sub.empty:
                    summary_rows.append({
                        "Side": s,
                        "Trades": len(sub),
                        "Win_Rate_%": round((sub["pnl_usd"] > 0).mean() * 100.0, 1),
                        "Total_PnL_USD": round(sub["pnl_usd"].sum(), 2),
                        "Avg_R": round(sub["r_multiple"].mean(), 2),
                        "Worst_Trade_USD": round(sub["pnl_usd"].min(), 2),
                    })
            if summary_rows:
                st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

            st.dataframe(jdf.drop(columns=["date_dt"]), use_container_width=True)
            d1, d2 = st.columns([2, 1])
            del_id = d1.selectbox("เลือก ID ไม้ที่ต้องการลบ", options=jdf["id"].tolist())
            if d2.button("ลบรายการนี้"):
                delete_trade(int(del_id))
                st.success(f"ลบ ID {del_id} แล้ว")
                st.rerun()

with tab7:
    st.subheader("Monte Carlo Risk & Stress Lab")
    m1, m2, m3, m4 = st.columns(4)
    source_mode = m1.selectbox("แหล่งผลตอบแทน", ["Backtest Returns", "Trade Journal (SQLite)"])
    n_sims = m2.selectbox("จำนวนรอบจำลอง", [300, 500, 1000, 2000], index=2)
    block_size = m3.slider("Block Size", 1, 15, 5)
    ruin_dd_pct = m4.slider("Ruin Threshold Max DD (%)", -70, -10, -30, 5)

    if st.button("รัน Monte Carlo"):
        if source_mode == "Backtest Returns":
            base_res = run_backtest(df, account_usd, round_trip_cost, 20, div_thresh, True, True)
            ret_series = base_res["equity"].pct_change().dropna()
            hv_ret_series = ret_series.reindex(df.index[df["ATR_Pct"] >= 75.0]).dropna()
        else:
            jdf = load_trades_with_id()
            if jdf.empty or len(jdf) < 20:
                st.warning("ต้องมีไม้ใน Trade Journal อย่างน้อย 20 ไม้ขึ้นไป")
                st.stop()
            ret_series = (jdf["pnl_usd"] / account_usd).reset_index(drop=True)
            hv_ret_series = None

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
            before_lots = before_risk_usd / (sl_dist * contract_mult) if sl_dist > 0 else 0.0
            after_lots = after_risk_usd / (sl_dist * contract_mult) if sl_dist > 0 else 0.0

            k1, k2, k3 = st.columns(3)
            k1.metric("Risk of Ruin", f"{mc['ruin_prob']:.2f}%")
            k2.metric("Risk ก่อนปรับ (Guard แล้ว)", f"{risk_pct*guard_mult:.2f}% | ${before_risk_usd:,.0f} | {before_lots:.2f} lot")
            k3.metric("Risk หลังปรับ (MC)", f"{sug_risk*guard_mult:.2f}% | ${after_risk_usd:,.0f} | {after_lots:.2f} lot")

            st.line_chart(mc["bands"])
            st.dataframe(mc["summary"], use_container_width=True)
            if not mc["stress"].empty:
                st.dataframe(mc["stress"], use_container_width=True)
