import math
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

st.set_page_config(page_title="XAUUSD Quant Desk Pro ($500)", layout="wide")
st.title("XAUUSD Quant Decision Desk (Pro)")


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
    """คำนวณ Lot แบบปัดลงเสมอ และบล็อก 0.00 หาก Lot ขั้นต่ำเสี่ยงเกินเพดาน"""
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


with st.sidebar:
    st.header("Data & Regime")
    period = st.selectbox("ช่วงย้อนหลัง", ["1y", "2y", "5y", "10y"], index=0)
    interval = st.selectbox("Timeframe", ["1d", "1h"], index=1)
    ema_fast_n = st.slider("EMA Fast", 10, 50, 20)
    ema_slow_n = st.slider("EMA Slow", 30, 200, 50)
    atr_win = st.slider("ATR Window", 7, 30, 14)
    corr_win = st.slider("Rolling Corr Window (DXY)", 20, 120, 60)
    div_thresh = st.slider("Divergence Threshold (z)", 0.5, 2.5, 1.25, 0.25)

    st.header("Account & Risk ($500)")
    account_usd = st.number_input("ทุนพอร์ต (USD)", min_value=50.0, value=500.0, step=50.0)
    acct_mode = st.selectbox(
        "ประเภทบัญชี MT5",
        ["Standard (1 lot = 100 oz)", "Cent (1 lot = 1 oz)", "กำหนดเอง"],
        index=0,
    )
    if acct_mode.startswith("Standard"):
        contract_mult = 100.0
    elif acct_mode.startswith("Cent"):
        contract_mult = 1.0
    else:
        contract_mult = st.number_input("มูลค่าต่อ 1.00 lot ต่อ $1", min_value=0.01, value=10.0, step=1.0)
    st.caption("บัญชี Cent บางโบรกเกอร์ตั้ง Contract Size ต่างกัน (เช่น 1 oz vs 10 oz) ให้เช็กหน้า Specification ใน MT5")

    risk_pct = st.slider("ความเสี่ยงฐานต่อไม้ (%)", 0.25, 3.0, 1.5, 0.25)
    max_risk_cap_pct = st.slider("เพดานเสี่ยงสูงสุดที่ยอมได้ (%)", 1.0, 5.0, 2.5, 0.25)
    sl_mult = st.slider("SL Multiplier (x ATR)", 0.5, 3.0, 1.5, 0.25)
    tp_mult = st.slider("TP Multiplier (x ATR)", 0.5, 5.0, 2.5, 0.25)
    spread_usd = st.number_input("Spread ปัจจุบัน ($/oz)", min_value=0.0, value=0.25, step=0.05)
    max_spread_usd = st.number_input("Spread สูงสุดที่ยอมเข้า ($/oz)", min_value=0.05, value=0.60, step=0.05)
    slippage_usd = st.number_input("Slippage ต่อฝั่ง ($/oz)", min_value=0.0, value=0.15, step=0.05)
    atr_pct_cap = st.slider("ข้ามเมื่อ ATR Pct เกิน (%)", 50, 100, 95, 5)

    st.header("AI Meta-Label Filter")
    use_meta_filter = st.checkbox("กรองจุดเข้าด้วย XGBoost Meta-Label", value=False)
    meta_thresh = st.slider("Meta-Label Probability Threshold", 0.45, 0.75, 0.55, 0.01)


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
gc_last = float(last["Close"])
atr_val = float(last["ATR"])
atr_pct_val = float(last["ATR_Pct"])
corr_dxy_val = float(last["Corr_DXY"])
z_val = float(last["Div_Z"])
div_sig = str(last["Div_Signal"])
bias_raw = str(last["Bias"]).upper().strip()

guard_mult, guard_reasons = risk_guard_multiplier(atr_pct_val, z_val, div_thresh)
app_sl_dist = float(atr_val * sl_mult)
app_tp_dist = float(atr_val * tp_mult)
round_trip_cost = spread_usd + 2.0 * slippage_usd

# คำนวณ XGBoost Meta-Label ครั้งเดียวเพื่อใช้ทั้ง Execution Desk และแท็บ 5
try:
    meta_probs, meta_metrics = xgboost_meta_labeling(df, round_trip_cost, 20, True)
    meta_error = None
except Exception as exc:
    meta_probs = pd.Series(index=df.index, dtype=float)
    meta_metrics = {"samples": 0, "latest_prob": np.nan}
    meta_error = str(exc)

raw_latest_prob = meta_metrics.get("latest_prob", np.nan)
last_meta_prob = np.nan if raw_latest_prob is None else float(raw_latest_prob)

# --- Execution Desk (ทุน $500) ---
st.subheader("Execution Desk (Entry / SL / TP & สถานะการเข้า)")
ex1, ex2, ex3 = st.columns([1.3, 1.6, 1.2])
with ex1:
    spot_entry = st.number_input(
        "ราคา Entry / Spot XAUUSD ล่าสุดจาก MT5",
        min_value=0.01,
        value=max(round(gc_last, 2), 0.01),
        step=0.10,
        format="%.2f",
    )
with ex2:
    dist_source = st.selectbox(
        "แหล่งระยะ SL / TP",
        ["ใช้ระยะจากแอป (GC=F ATR)", "กรอก ATR M15/H1 จาก MT5 เอง (แนะนำสำหรับเล่นสั้น)"],
        index=0,
    )
with ex3:
    confirm_spot = st.checkbox("ยืนยันราคา Spot จาก MT5 แล้ว", value=False)
    st.caption(f"Basis (Spot − GC=F): `{spot_entry - gc_last:+.2f}`")

if dist_source == "กรอก ATR M15/H1 จาก MT5 เอง (แนะนำสำหรับเล่นสั้น)":
    a1, a2, a3 = st.columns(3)
    mt5_atr = a1.number_input("ATR บนกราฟ MT5 ($/oz)", min_value=0.10, value=4.50, step=0.10, format="%.2f")
    active_sl_dist = float(mt5_atr * sl_mult)
    active_tp_dist = float(mt5_atr * tp_mult)
    a2.info(f"SL Distance ({sl_mult:.2f}× ATR): **${active_sl_dist:,.2f}**")
    a3.info(f"TP Distance ({tp_mult:.2f}× ATR): **${active_tp_dist:,.2f}**")
else:
    active_sl_dist = app_sl_dist
    active_tp_dist = app_tp_dist

adj_risk_usd = account_usd * (risk_pct / 100.0) * guard_mult
safe_lot, actual_risk_usd, actual_risk_pct, min_lot_risk_usd, min_lot_risk_pct, eff_cap_pct = calc_safe_lot(
    target_risk_usd=adj_risk_usd,
    sl_dist=active_sl_dist,
    contract_mult=contract_mult,
    account_usd=account_usd,
    max_risk_cap_pct=max_risk_cap_pct,
    guard_mult=guard_mult,
)
tp_profit_usd = safe_lot * active_tp_dist * contract_mult
est_cost_usd = safe_lot * round_trip_cost * contract_mult
rr_ratio = (active_tp_dist / active_sl_dist) if active_sl_dist > 0 else 0.0

# คำนวณราคาฝั่ง BUY / SELL
if bias_raw in {"BULL", "BUY", "LONG"}:
    exec_side = "BUY"
    sl_price = spot_entry - active_sl_dist
    tp_price = spot_entry + active_tp_dist
elif bias_raw in {"BEAR", "SELL", "SHORT"}:
    exec_side = "SELL"
    sl_price = spot_entry + active_sl_dist
    tp_price = spot_entry - active_tp_dist
else:
    exec_side = None
    sl_price = None
    tp_price = None

# แถวสรุปตัวเลขหลักด้านบน
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("GC=F Last", f"{gc_last:,.2f}")
c2.metric("ATR (App)", f"{atr_val:,.2f}")
c3.metric("ATR Pct", "N/A" if np.isnan(atr_pct_val) else f"{atr_pct_val:.0f}%")
c4.metric("Corr DXY", "N/A" if np.isnan(corr_dxy_val) else f"{corr_dxy_val:.2f}")
c5.metric("Guard Mult", f"{guard_mult:.2f}x")
c6.metric("Safe Lot", f"{safe_lot:.2f}")

# ตรวจสอบเงื่อนไขเข้าเทรดทั้งหมด
reasons_skip = []
reasons_wait = []

if guard_mult <= 0:
    reasons_skip.append("Guard Mult = 0.00x (Risk Guard สั่งพักเทรด)")
if not np.isnan(atr_pct_val) and atr_pct_val > atr_pct_cap:
    reasons_skip.append(f"ความผันผวนสูงเกินเกณฑ์ (ATR Pct {atr_pct_val:.0f}% > {atr_pct_cap}%)")
if spread_usd > max_spread_usd:
    reasons_skip.append(f"Spread ถ่างเกินเกณฑ์ (${spread_usd:.2f} > ${max_spread_usd:.2f})")
if active_sl_dist <= 0:
    reasons_skip.append("ระยะ SL ต้องมากกว่า 0")
elif guard_mult > 0 and safe_lot < 0.01:
    reasons_skip.append(
        f"SL ${active_sl_dist:.2f} กว้างเกินทุน ${account_usd:,.0f}: ขั้นต่ำ 0.01 lot "
        f"เสี่ยง ${min_lot_risk_usd:.2f} ({min_lot_risk_pct:.2f}% > เพดาน {eff_cap_pct:.2f}%)"
    )

if exec_side is None:
    reasons_wait.append(f"Bias ยังเป็นกลาง ({bias_raw})")
if np.isnan(z_val):
    reasons_wait.append("ยังไม่มีค่า Divergence z-score")
elif abs(z_val) < div_thresh:
    reasons_wait.append(f"Divergence ยังไม่ถึงเกณฑ์ (|z| = {abs(z_val):.2f} < {div_thresh:.2f}, Div = {div_sig})")
if use_meta_filter:
    if meta_error:
        reasons_wait.append("XGBoost Meta-Label รันไม่สำเร็จ (ดูข้อความในแท็บ 5)")
    elif np.isnan(last_meta_prob):
        reasons_wait.append("ยังไม่มีค่าความน่าจะเป็นล่าสุดจาก XGBoost Meta-Label")
    elif last_meta_prob < meta_thresh:
        reasons_wait.append(f"Meta-Label ต่ำกว่าเกณฑ์ ({last_meta_prob*100:.1f}% < {meta_thresh*100:.1f}%)")

# แสดงป้ายสถานะชัดเจน
if guard_reasons:
    st.info("Risk Guard Active: " + " | ".join(guard_reasons))

if reasons_skip:
    exec_status = "SKIP"
    st.error(f"⛔ **SKIP — ยังไม่ควรเข้าเทรด ({exec_side or 'NEUTRAL'} Bias | Div: {div_sig})**")
    for r in reasons_skip:
        st.write(f"- {r}")
    for r in reasons_wait:
        st.write(f"- *(รอเพิ่มเติม)* {r}")
elif reasons_wait:
    exec_status = "WAIT"
    st.warning(f"🟡 **WAIT — รอจังหวะเข้า ({exec_side or 'NEUTRAL'} Bias | Div: {div_sig}, z={z_val:.2f})**")
    for r in reasons_wait:
        st.write(f"- {r}")
else:
    exec_status = f"ENTRY {exec_side}"
    meta_txt = "N/A" if np.isnan(last_meta_prob) else f"{last_meta_prob*100:.1f}%"
    if exec_side == "BUY":
        st.success(f"🟢 **ENTRY BUY — เงื่อนไขครบ พร้อมเข้าซื้อ (Div: {div_sig}, z={z_val:.2f} | Meta: {meta_txt})**")
    else:
        st.error(f"🔴 **ENTRY SELL — เงื่อนไขครบ พร้อมเข้าขาย (Div: {div_sig}, z={z_val:.2f} | Meta: {meta_txt})**")
    if not confirm_spot:
        st.warning("อย่าลืมนำราคา Spot XAUUSD ล่าสุดจาก MT5 มากรอกด้านบนแล้วติ๊กยืนยัน (ค่าเริ่มต้นยังอิง GC=F)")

# แสดงราคา Entry / SL / TP / Lot
if exec_side is not None and exec_status.startswith("ENTRY"):
    p1, p2, p3, p4 = st.columns(4)
    p1.metric(f"Entry ({exec_side})", f"{spot_entry:,.2f}")
    p2.metric("Stop Loss (SL)", f"{sl_price:,.2f}", f"ระยะ ${active_sl_dist:,.2f}", delta_color="off")
    p3.metric("Take Profit (TP)", f"{tp_price:,.2f}", f"ระยะ ${active_tp_dist:,.2f}", delta_color="off")
    p4.metric("Lot แนะนำ", f"{safe_lot:.2f}", f"เสี่ยง {actual_risk_pct:.2f}% (${actual_risk_usd:.2f})", delta_color="off")

    st.code(
        f"ORDER: {exec_side} XAUUSD | LOT: {safe_lot:.2f}\n"
        f"ENTRY: {spot_entry:.2f}\n"
        f"SL:    {sl_price:.2f}  (-${actual_risk_usd:.2f} / -{actual_risk_pct:.2f}%)\n"
        f"TP:    {tp_price:.2f}  (+${tp_profit_usd:.2f} / R:R 1:{rr_ratio:.2f})\n"
        f"EST COST (Spread+Slip): ~${est_cost_usd:.2f}",
        language="text",
    )
elif exec_side is not None:
    with st.expander("ดูราคาอ้างอิงเบื้องต้น (ยังไม่ใช้กดเข้าจริง จนกว่าสถานะจะขึ้น ENTRY)", expanded=False):
        p1, p2, p3, p4 = st.columns(4)
        p1.metric(f"Entry สมมติ ({exec_side})", f"{spot_entry:,.2f}")
        p2.metric("SL อ้างอิง", f"{sl_price:,.2f}", f"ระยะ ${active_sl_dist:,.2f}", delta_color="off")
        p3.metric("TP อ้างอิง", f"{tp_price:,.2f}", f"ระยะ ${active_tp_dist:,.2f}", delta_color="off")
        p4.metric("Safe Lot", f"{safe_lot:.2f}", f"R:R 1:{rr_ratio:.2f}", delta_color="off")
        if safe_lot > 0:
            st.caption(
                f"หากเงื่อนไขครบ: เสี่ยง ~${actual_risk_usd:,.2f} ({actual_risk_pct:.2f}%) | "
                f"เป้ากำไร ~${tp_profit_usd:,.2f} | ต้นทุนรวมประมาณ ~${est_cost_usd:,.2f}"
            )
        else:
            st.caption(
                "ล็อก 0.00 lot เพราะ SL กว้างเกินทุน — แนะนำเลือก 'กรอก ATR M15/H1 จาก MT5 เอง' "
                "หรือสลับเป็นบัญชี Cent ใน Sidebar"
            )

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
    st.dataframe(
        df[["Close", "DXY", "Bias", "ATR", "ATR_Pct", "Corr_DXY", "Div_Z", "Div_Signal"]].tail(20).round(2),
        use_container_width=True,
    )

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
    st.caption(f"ใช้ Threshold ปัจจุบันจาก Sidebar: `{meta_thresh:.2f}`")
    if meta_error:
        st.warning(f"XGBoost Meta-Label รันไม่สำเร็จ: {meta_error}")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Samples", f"{meta_metrics['samples']}")
        m2.metric("OOS Acc (0.5)", "N/A" if "test_acc" not in meta_metrics else f"{meta_metrics['test_acc']*100:.1f}%")
        m3.metric("Latest Meta Prob", "N/A" if np.isnan(last_meta_prob) else f"{last_meta_prob*100:.1f}%")
        meta_res = run_backtest(
            df, account_usd, round_trip_cost, 20, div_thresh, True, True,
            meta_prob=meta_probs, meta_thresh=meta_thresh,
        )
        st.line_chart(meta_res["equity"])

with tab6:
    st.subheader("Trade Journal (SQLite + เซฟมือ CSV)")
    with st.form("journal_form", clear_on_submit=True):
        f1, f2, f3, f4 = st.columns(4)
        trade_date = f1.date_input("วันที่")
        side = f2.selectbox("ฝั่ง", ["LONG", "SHORT"], index=1 if exec_side == "SELL" else 0)
        entry_px = f3.number_input("ราคาเข้า", min_value=0.0, value=float(round(spot_entry, 2)), step=0.5)
        exit_px = f4.number_input("ราคาออก", min_value=0.0, value=float(round(spot_entry, 2)), step=0.5)

        f5, f6, f7 = st.columns(3)
        lots = f5.number_input("Lot", min_value=0.01, value=float(max(safe_lot, 0.01)), step=0.01)
        planned_sl = f6.number_input("SL ตามแผน ($/oz)", min_value=0.1, value=float(max(round(active_sl_dist, 2), 0.1)), step=0.5)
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
            before_lots, *_ = calc_safe_lot(
                before_risk_usd, active_sl_dist, contract_mult, account_usd, max_risk_cap_pct, guard_mult
            )
            after_lots, *_ = calc_safe_lot(
                after_risk_usd, active_sl_dist, contract_mult, account_usd, max_risk_cap_pct, guard_mult
            )

            k1, k2, k3 = st.columns(3)
            k1.metric("Risk of Ruin", f"{mc['ruin_prob']:.2f}%")
            k2.metric("Risk ก่อนปรับ (Guard แล้ว)", f"{risk_pct*guard_mult:.2f}% | ${before_risk_usd:,.2f} | {before_lots:.2f} lot")
            k3.metric("Risk หลังปรับ (MC)", f"{sug_risk*guard_mult:.2f}% | ${after_risk_usd:,.2f} | {after_lots:.2f} lot")

            st.line_chart(mc["bands"])
            st.dataframe(mc["summary"], use_container_width=True)
            if not mc["stress"].empty:
                st.dataframe(mc["stress"], use_container_width=True)
