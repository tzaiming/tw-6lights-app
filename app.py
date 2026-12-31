import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="台股 6 燈號與短線回測", layout="wide")
st.title("台股 6 燈號與短線動態出場回測")
st.caption("僅供量化指標與歷史回測教學參考，不構成任何投資買賣建議。")


def compute_indicators(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    df["ma5"] = close.rolling(5).mean()
    df["ma20"] = close.rolling(20).mean()
    vol_ma20 = vol.rolling(20).mean()

    # 1. 趨勢燈：收盤站上 20MA 且 20MA 上彎
    l1_trend = (close > df["ma20"]) & (df["ma20"] > df["ma20"].shift(1))

    # 2. 動能燈：MACD 柱狀體 > 0 或 RSI(14) >= 50
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    hist = dif - dea

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi14 = 100 - (100 / (1 + rs))
    l2_momentum = (hist > 0) | (rsi14 >= 50)

    # 3. 量能燈：成交量 > 20 日均量 1.5 倍
    l3_volume = vol > (vol_ma20 * 1.5)

    # 4. 型態／結構燈（無未來函數）：近 10 日回檔低點高於前 10 日低點（底底高）且收盤創 10 日高
    recent_low = low.shift(1).rolling(10).min()
    prev_low = low.shift(11).rolling(10).min()
    recent_high = high.shift(1).rolling(10).max()
    l4_structure = (recent_low > prev_low) & (close > recent_high)

    # 5. 環境燈：ADX(14) >= 20
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(14).mean() / atr14.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(14).mean() / atr14.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx14 = dx.rolling(14).mean()
    l5_adx = adx14 >= 20

    # 6. 風控燈：20MA 正乖離 < 10%
    bias20 = (close - df["ma20"]) / df["ma20"]
    l6_bias = bias20 < 0.10

    vote_sum = (
        l1_trend.astype(int)
        + l2_momentum.astype(int)
        + l3_volume.astype(int)
        + l4_structure.astype(int)
    )

    df["l1_trend"] = l1_trend
    df["l2_momentum"] = l2_momentum
    df["l3_volume"] = l3_volume
    df["l4_structure"] = l4_structure
    df["l5_adx"] = l5_adx
    df["l6_bias"] = l6_bias
    df["lights_on"] = vote_sum + l5_adx.astype(int) + l6_bias.astype(int)
    df["entry_signal"] = (vote_sum >= 3) & l5_adx & l6_bias
    return df


def backtest_short_term(
    df: pd.DataFrame,
    max_hold_days: int = 15,
    round_trip_cost: float = 0.0038,
) -> dict:
    trades = []
    i = 0
    n = len(df)
    half_cost = round_trip_cost / 2.0

    while i < n - 2:
        if not bool(df["entry_signal"].iloc[i]):
            i += 1
            continue

        entry_idx = i + 1
        entry_price = float(df["Open"].iloc[entry_idx])
        peak_ret = 0.0
        trailing_active = False
        exit_idx = min(entry_idx + max_hold_days, n - 1)
        exit_reason = f"time_{max_hold_days}d"

        for d in range(1, max_hold_days + 1):
            cur = entry_idx + d - 1
            if cur >= n - 1:
                exit_idx = n - 1
                exit_reason = "end_of_data"
                break

            close_price = float(df["Close"].iloc[cur])
            high_price = float(df["High"].iloc[cur])
            ret_close = close_price / entry_price - 1.0
            ret_high = high_price / entry_price - 1.0

            if ret_high > peak_ret:
                peak_ret = ret_high
            if peak_ret >= 0.06:
                trailing_active = True

            # 1. 硬停損 -4%
            if ret_close <= -0.04:
                exit_idx = cur + 1
                exit_reason = "hard_stop_-4%"
                break

            # 2. 第 5 個交易日動能檢查
            if d == 5 and ret_close <= 0.0:
                exit_idx = cur + 1
                exit_reason = "day5_check"
                break

            # 3. 移動停利：最高達 +6% 後保底 +2%，並自高點回檔 3% 出場
            if trailing_active:
                stop_level = max(0.02, peak_ret - 0.03)
                if ret_close <= stop_level:
                    exit_idx = cur + 1
                    exit_reason = "trailing_stop"
                    break

            # 4. 燈號少於 4 且收盤跌破 5MA
            if int(df["lights_on"].iloc[cur]) < 4 and close_price < float(df["ma5"].iloc[cur]):
                exit_idx = cur + 1
                exit_reason = "signal_fade"
                break

        exit_price = float(df["Open"].iloc[exit_idx])
        net_ret = (exit_price * (1.0 - half_cost)) / (entry_price * (1.0 + half_cost)) - 1.0
        trades.append(
            {
                "entry_date": df.index[entry_idx].strftime("%Y-%m-%d"),
                "exit_date": df.index[exit_idx].strftime("%Y-%m-%d"),
                "hold_days": exit_idx - entry_idx,
                "net_ret_pct": round(net_ret * 100, 2),
                "reason": exit_reason,
            }
        )
        i = exit_idx

    if not trades:
        return {
            "上限天數": max_hold_days,
            "交易次數": 0,
            "勝率(%)": 0.0,
            "平均報酬(%)": 0.0,
            "累積報酬(%)": 0.0,
            "最大回撤(%)": 0.0,
        }

    tdf = pd.DataFrame(trades)
    rets = tdf["net_ret_pct"] / 100.0
    equity = (1.0 + rets).cumprod()
    dd = equity / equity.cummax() - 1.0
    return {
        "上限天數": max_hold_days,
        "交易次數": len(tdf),
        "勝率(%)": round(float((rets > 0).mean() * 100), 2),
        "平均報酬(%)": round(float(rets.mean() * 100), 2),
        "累積報酬(%)": round(float((equity.iloc[-1] - 1.0) * 100), 2),
        "最大回撤(%)": round(float(dd.min() * 100), 2),
    }


with st.sidebar:
    symbol = st.text_input("台股代號（上市加 .TW、上櫃加 .TWO）", value="2330.TW")
    asset_type = st.selectbox("來回交易成本設定", ["個股（0.38%）", "ETF（0.18%）"])
    period = st.selectbox("回測區間", ["2y", "3y", "5y"], index=1)
    run_btn = st.button("執行計算", type="primary")

round_trip_cost = 0.0038 if "個股" in asset_type else 0.0018

if run_btn or symbol:
    raw = yf.download(symbol.strip(), period=period, auto_adjust=True, progress=False)
    if raw.empty:
        st.error("抓不到資料，請確認代號格式（例如 2330.TW 或 0050.TW）。")
    else:
        df = compute_indicators(raw)
        latest = df.iloc[-1]
        st.subheader(f"{symbol.strip()} 最新交易日燈號狀態（{df.index[-1].strftime('%Y-%m-%d')}）")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("1. 趨勢", "綠燈" if latest["l1_trend"] else "灰燈")
        c2.metric("2. 動能", "綠燈" if latest["l2_momentum"] else "灰燈")
        c3.metric("3. 量能", "綠燈" if latest["l3_volume"] else "灰燈")
        c4.metric("4. 結構", "綠燈" if latest["l4_structure"] else "灰燈")
        c5.metric("5. ADX趨勢", "綠燈" if latest["l5_adx"] else "紅燈")
        c6.metric("6. 乖離風控", "綠燈" if latest["l6_bias"] else "紅燈")

        st.subheader("10 / 15 / 20 個交易日上限對照（已扣來回成本）")
        summary = pd.DataFrame(
            [
                backtest_short_term(df, max_hold_days=d, round_trip_cost=round_trip_cost)
                for d in (10, 15, 20)
            ]
        )
        st.dataframe(summary, use_container_width=True, hide_index=True)
