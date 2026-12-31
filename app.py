import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="台股 6 燈號策略篩選與回測", layout="wide")
st.title("台股 6 燈號策略篩選與短線回測")
st.caption("聲明：本工具僅依使用者設定之技術指標進行歷史統計與條件篩選，不構成任何投資買賣建議，投資前請獨立評估風險。")

TW50_CORE = {
    "2330.TW": "台積電",
    "2317.TW": "鴻海",
    "2454.TW": "聯發科",
    "2308.TW": "台達電",
    "2382.TW": "廣達",
    "2881.TW": "富邦金",
    "2882.TW": "國泰金",
    "2891.TW": "中信金",
    "2886.TW": "兆豐金",
    "2884.TW": "玉山金",
    "2412.TW": "中華電",
    "1216.TW": "統一",
    "2303.TW": "聯電",
    "3711.TW": "日月光投控",
    "2357.TW": "華碩",
    "3231.TW": "緯創",
    "2603.TW": "長榮",
    "2002.TW": "中鋼",
    "1301.TW": "台塑",
    "0050.TW": "元大台灣50",
}

LIGHT_STYLES = {
    "green": ("#16a34a", "0 0 8px rgba(22,163,74,0.85)"),
    "red": ("#dc2626", "0 0 8px rgba(220,38,38,0.85)"),
    "gray": ("#6b7280", "none"),
}


def lamp_html(color: str, size: int = 16) -> str:
    bg, shadow = LIGHT_STYLES[color]
    return (
        f"<span style='display:inline-block;width:{size}px;height:{size}px;"
        f"border-radius:50%;background:{bg};box-shadow:{shadow};"
        f"vertical-align:middle;margin-right:4px;'></span>"
    )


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

    # 4. 型態／結構燈（無未來函數）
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
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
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
    df["vote_sum"] = vote_sum
    df["lights_on"] = vote_sum + l5_adx.astype(int) + l6_bias.astype(int)
    df["entry_signal"] = (vote_sum >= 3) & l5_adx & l6_bias
    return df


def backtest_short_term(df: pd.DataFrame, max_hold_days: int = 15, round_trip_cost: float = 0.0038) -> dict:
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

            if ret_close <= -0.04:
                exit_idx = cur + 1
                exit_reason = "hard_stop_-4%"
                break
            if d == 5 and ret_close <= 0.0:
                exit_idx = cur + 1
                exit_reason = "day5_check"
                break
            if trailing_active:
                stop_level = max(0.02, peak_ret - 0.03)
                if ret_close <= stop_level:
                    exit_idx = cur + 1
                    exit_reason = "trailing_stop"
                    break
            if int(df["lights_on"].iloc[cur]) < 4 and close_price < float(df["ma5"].iloc[cur]):
                exit_idx = cur + 1
                exit_reason = "signal_fade"
                break

        exit_price = float(df["Open"].iloc[exit_idx])
        net_ret = (exit_price * (1.0 - half_cost)) / (entry_price * (1.0 + half_cost)) - 1.0
        trades.append(round(net_ret * 100, 2))
        i = exit_idx

    if not trades:
        return {"上限天數": max_hold_days, "交易次數": 0, "勝率(%)": 0.0, "平均報酬(%)": 0.0, "累積報酬(%)": 0.0, "最大回撤(%)": 0.0}

    rets = np.array(trades) / 100.0
    equity = np.cumprod(1.0 + rets)
    dd = equity / np.maximum.accumulate(equity) - 1.0
    return {
        "上限天數": max_hold_days,
        "交易次數": len(trades),
        "勝率(%)": round(float((rets > 0).mean() * 100), 2),
        "平均報酬(%)": round(float(rets.mean() * 100), 2),
        "累積報酬(%)": round(float((equity[-1] - 1.0) * 100), 2),
        "最大回撤(%)": round(float(dd.min() * 100), 2),
    }


@st.cache_data(ttl=1800)
def fetch_and_compute(symbol: str, period: str) -> pd.DataFrame:
    raw = yf.download(symbol, period=period, auto_adjust=True, progress=False)
    if raw.empty:
        return pd.DataFrame()
    return compute_indicators(raw)


def row_lamps_html(row: pd.Series) -> str:
    specs = [
        ("l1_trend", "gray"),
        ("l2_momentum", "gray"),
        ("l3_volume", "gray"),
        ("l4_structure", "gray"),
        ("l5_adx", "red"),
        ("l6_bias", "red"),
    ]
    return "".join(lamp_html("green" if bool(row[c]) else off, size=14) for c, off in specs)


def evaluate_status(row: pd.Series) -> tuple[int, str, str]:
    # 0: 達標（可列入觀察買進清單）, 1: 觀察（差 1 條件）, 2: 未達標
    if bool(row["entry_signal"]):
        return (0, "🟢 條件達標", "background:rgba(22,163,74,0.18);")
    if int(row["vote_sum"]) >= 2 and bool(row["l5_adx"]) and bool(row["l6_bias"]):
        return (1, "🟡 接近達標（差1燈）", "")
    return (2, "⚪ 未達標", "opacity:0.75;")


with st.sidebar:
    default_list = list(TW50_CORE.keys())
    selected = st.multiselect(
        "選擇掃描清單（預設 20 檔權值股）",
        default_list,
        default=default_list,
        format_func=lambda s: f"{TW50_CORE[s]} ({s})",
    )
    extra_raw = st.text_input("額外代號（逗號分隔）", value="")
    only_qualified = st.checkbox("只顯示「🟢 條件達標 / 🟡 接近達標」", value=False)
    asset_type = st.selectbox("來回交易成本設定", ["個股（0.38%）", "ETF（0.18%）"])
    period = st.selectbox("回測區間", ["2y", "3y", "5y"], index=1)

extra = [s.strip().upper() for s in extra_raw.split(",") if s.strip()]
symbols = list(dict.fromkeys(selected + extra))
round_trip_cost = 0.0038 if "個股" in asset_type else 0.0018

if not symbols:
    st.warning("請在左側選單至少勾選一檔股票。")
    st.stop()

records = []
loaded_dfs = {}

for sym in symbols:
    df = fetch_and_compute(sym, period)
    if df.empty or len(df) < 95:
        continue
    loaded_dfs[sym] = df
    latest = df.iloc[-1]
    close_val = float(latest["Close"])
    stop_val = close_val * 0.93
    rank, badge, row_bg = evaluate_status(latest)
    bt15 = backtest_short_term(df, max_hold_days=15, round_trip_cost=round_trip_cost)
    name = TW50_CORE.get(sym, sym.replace(".TW", ""))

    records.append(
        {
            "rank": rank,
            "lights": int(latest["lights_on"]),
            "win_rate": bt15["勝率(%)"],
            "sym": sym,
            "name": name,
            "badge": badge,
            "row_bg": row_bg,
            "close": close_val,
            "stop": stop_val,
            "lamps": row_lamps_html(latest),
            "cum_ret": bt15["累積報酬(%)"],
            "trades": bt15["交易次數"],
        }
    )

# 依「達標狀態 → 亮燈數 → 歷史勝率」自動排序
records.sort(key=lambda r: (r["rank"], -r["lights"], -r["win_rate"]))

qualified = [r for r in records if r["rank"] == 0]
near_qualified = [r for r in records if r["rank"] == 1]

if qualified:
    names_str = "、".join(f"**{r['name']} ({r['sym']})**" for r in qualified)
    st.success(f"今日策略條件完全達標（前4燈≥3 且 ADX趨勢+乖離風控通過）共 **{len(qualified)}** 檔：{names_str}")
elif near_qualified:
    names_str = "、".join(f"**{r['name']} ({r['sym']})**" for r in near_qualified[:5])
    st.info(f"今日無完全達標個股；最接近達標（差 1 燈）共 **{len(near_qualified)}** 檔：{names_str}")
else:
    st.warning("今日掃描清單中無符合進場條件之個股（大盤或個股多數處於盤整／乖離過熱）。")

display_records = [r for r in records if r["rank"] <= 1] if only_qualified else records

rows_html = []
for r in display_records:
    rows_html.append(
        f"<tr style='border-bottom:1px solid #2d2d2d;{r['row_bg']}'>"
        f"<td style='padding:8px;'><b>{r['name']}</b><br><span style='font-size:12px;color:#9ca3af;'>{r['sym']}</span></td>"
        f"<td style='padding:8px;'><b>{r['badge']}</b></td>"
        f"<td style='padding:8px;'>{r['lamps']} <b>{r['lights']}/6</b></td>"
        f"<td style='padding:8px;'>{r['close']:.2f} / <b>{r['stop']:.2f}</b></td>"
        f"<td style='padding:8px;'><b>{r['win_rate']:.1f}%</b> ({r['trades']}次)</td>"
        f"<td style='padding:8px;'>{r['cum_ret']:+.1f}%</td>"
        "</tr>"
    )

st.subheader(f"策略篩選總表（已依達標狀態與勝率排序，共 {len(display_records)} 檔）")
if rows_html:
    table_html = (
        "<div style='overflow-x:auto;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:14px;'>"
        "<thead><tr style='border-bottom:2px solid #555;text-align:left;'>"
        "<th style='padding:8px;'>名稱 / 代號</th>"
        "<th style='padding:8px;'>策略判定</th>"
        "<th style='padding:8px;'>6 燈號明細</th>"
        "<th style='padding:8px;'>收盤 / -7%停損</th>"
        "<th style='padding:8px;'>15日勝率</th>"
        "<th style='padding:8px;'>15日累積</th>"
        "</tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)

if loaded_dfs:
    st.markdown("---")
    sorted_syms = [r["sym"] for r in records]
    detail_sym = st.selectbox(
        "檢視單檔 6 燈號與多天期回測明細",
        sorted_syms,
        format_func=lambda s: f"{TW50_CORE.get(s, '')} ({s})",
    )
    df_d = loaded_dfs[detail_sym]
    latest_d = df_d.iloc[-1]
    st.subheader(f"{TW50_CORE.get(detail_sym, '')} ({detail_sym}) 燈號明細（{df_d.index[-1].strftime('%Y-%m-%d')}）")

    labels = [
        ("1. 趨勢", "l1_trend", "gray"),
        ("2. 動能", "l2_momentum", "gray"),
        ("3. 量能", "l3_volume", "gray"),
        ("4. 結構", "l4_structure", "gray"),
        ("5. ADX趨勢", "l5_adx", "red"),
        ("6. 乖離風控", "l6_bias", "red"),
    ]
    cols = st.columns(6)
    for col, (title, key, off_color) in zip(cols, labels):
        on = bool(latest_d[key])
        c = "green" if on else off_color
        txt = "綠燈" if on else ("紅燈" if off_color == "red" else "灰燈")
        col.markdown(
            f"<div style='padding:10px;border:1px solid #333;border-radius:10px;text-align:center;'>"
            f"<div style='font-size:13px;margin-bottom:6px;'>{title}</div>"
            f"{lamp_html(c, size=26)}"
            f"<div style='font-size:12px;margin-top:4px;'>{txt}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.subheader("10 / 15 / 20 個交易日上限對照（已扣來回成本）")
    summary = pd.DataFrame(
        [backtest_short_term(df_d, max_hold_days=d, round_trip_cost=round_trip_cost) for d in (10, 15, 20)]
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)
