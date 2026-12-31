import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="台股 6 燈號精準組合勝率篩選", layout="wide")
st.title("台股 6 燈號：精準組合與大盤濾網前 10 大")
st.caption("聲明：本系統依「6燈號精準排列組合」與「大盤強弱濾網」回溯歷史第 15 交易日報酬分布，僅供量化研究參考，不構成任何投資買賣建議。")

TW50_ALL = {
    "2330.TW": "台積電", "2317.TW": "鴻海", "2454.TW": "聯發科", "2308.TW": "台達電",
    "2382.TW": "廣達", "2881.TW": "富邦金", "2882.TW": "國泰金", "2891.TW": "中信金",
    "2886.TW": "兆豐金", "2884.TW": "玉山金", "2412.TW": "中華電", "1216.TW": "統一",
    "2303.TW": "聯電", "3711.TW": "日月光投控", "2357.TW": "華碩", "3231.TW": "緯創",
    "2603.TW": "長榮", "2002.TW": "中鋼", "1301.TW": "台塑", "1303.TW": "南亞",
    "1326.TW": "台化", "6505.TW": "台塑化", "2885.TW": "元大金", "2892.TW": "第一金",
    "5880.TW": "合庫金", "2880.TW": "華南金", "2883.TW": "凱基金", "2887.TW": "台新金",
    "2890.TW": "永豐金", "5871.TW": "中租-KY", "5876.TW": "上海商銀", "3045.TW": "台灣大",
    "4904.TW": "遠傳", "2912.TW": "統一超", "2207.TW": "和泰車", "1101.TW": "台泥",
    "2327.TW": "國巨", "2395.TW": "研華", "3008.TW": "大立光", "3034.TW": "聯詠",
    "2379.TW": "瑞昱", "3017.TW": "奇鋐", "6669.TW": "緯穎", "2345.TW": "智邦",
    "2301.TW": "光寶科", "4938.TW": "和碩", "2609.TW": "陽明", "2615.TW": "萬海",
    "9910.TW": "豐泰", "0050.TW": "元大台灣50",
}

LIGHT_STYLES = {
    "green": ("#16a34a", "0 0 8px rgba(22,163,74,0.85)"),
    "red": ("#dc2626", "0 0 8px rgba(220,38,38,0.85)"),
    "gray": ("#6b7280", "none"),
}


def lamp_html(color: str, size: int = 15) -> str:
    bg, shadow = LIGHT_STYLES[color]
    return (
        f"<span style='display:inline-block;width:{size}px;height:{size}px;"
        f"border-radius:50%;background:{bg};box-shadow:{shadow};"
        f"vertical-align:middle;margin-right:4px;'></span>"
    )


def compute_indicators(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        lvl0 = df.columns.get_level_values(0)
        df.columns = lvl0 if "Close" in lvl0 else df.columns.get_level_values(-1)

    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in df.columns for col in needed):
        return pd.DataFrame()

    df = df[needed].apply(pd.to_numeric, errors="coerce").dropna().copy()
    if len(df) < 50:
        return pd.DataFrame()

    close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]
    df["ma20"] = close.rolling(20).mean()
    df["ret20"] = close.pct_change(20)
    vol_ma20 = vol.rolling(20).mean()

    l1_trend = (close > df["ma20"]) & (df["ma20"] > df["ma20"].shift(1))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    hist = dif - dif.ewm(span=9, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi14 = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))
    l2_momentum = (hist > 0) | (rsi14 >= 50)

    l3_volume = vol > (vol_ma20 * 1.5)

    recent_low = low.shift(1).rolling(10).min()
    prev_low = low.shift(11).rolling(10).min()
    recent_high = high.shift(1).rolling(10).max()
    l4_structure = (recent_low > prev_low) & (close > recent_high)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(14).mean() / atr14.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(14).mean() / atr14.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    l5_adx = dx.rolling(14).mean() >= 20

    bias20 = (close - df["ma20"]) / df["ma20"].replace(0, np.nan)
    l6_bias = bias20 < 0.10

    daily_ret = close.pct_change()
    vol_ratio = vol / vol.shift(1).rolling(5).mean().replace(0, np.nan)
    amp = (high - low) / close.shift(1).replace(0, np.nan)
    spike = ((daily_ret > 0.08) & (vol_ratio > 3.0)) | (amp > 0.095)
    df["is_manipulated"] = spike.rolling(5).max().fillna(0).astype(bool)

    b1 = l1_trend.fillna(False).astype(int)
    b2 = l2_momentum.fillna(False).astype(int)
    b3 = l3_volume.fillna(False).astype(int)
    b4 = l4_structure.fillna(False).astype(int)
    b5 = l5_adx.fillna(False).astype(int)
    b6 = l6_bias.fillna(False).astype(int)

    df["l1_trend"] = b1.astype(bool)
    df["l2_momentum"] = b2.astype(bool)
    df["l3_volume"] = b3.astype(bool)
    df["l4_structure"] = b4.astype(bool)
    df["l5_adx"] = b5.astype(bool)
    df["l6_bias"] = b6.astype(bool)
    df["lights_on"] = b1 + b2 + b3 + b4 + b5 + b6
    df["pattern_code"] = (
        b1.astype(str) + b2.astype(str) + b3.astype(str)
        + b4.astype(str) + b5.astype(str) + b6.astype(str)
    )
    return df


def forward_15d_exact(
    df: pd.DataFrame,
    mkt_bull: pd.Series,
    target_pattern: str,
    use_mkt_filter: bool = True,
    round_trip_cost: float = 0.0038,
) -> dict:
    """精準比對 6 燈號排列組合 + 大盤多頭環境下的未來 15 日勝率與 P25 風險報酬"""
    if len(df) < 50:
        return {"win_rate": 0.0, "avg_ret": 0.0, "p25_ret": 0.0, "samples": 0}

    entry_open = df["Open"].shift(-1)
    exit_close_15 = df["Close"].shift(-15)
    fwd_ret = (exit_close_15 / entry_open - 1.0) - round_trip_cost

    valid_hist = df.iloc[:-15]
    valid_ret = fwd_ret.iloc[:-15]
    aligned_mkt = mkt_bull.reindex(valid_hist.index).fillna(False)

    mask = (valid_hist["pattern_code"] == target_pattern) & valid_ret.notna()
    if use_mkt_filter:
        mask = mask & aligned_mkt

    matched = valid_ret[mask]
    if len(matched) == 0:
        return {"win_rate": 0.0, "avg_ret": 0.0, "p25_ret": 0.0, "samples": 0}

    return {
        "win_rate": round(float((matched > 0).mean() * 100), 1),
        "avg_ret": round(float(matched.mean() * 100), 2),
        "p25_ret": round(float(np.percentile(matched * 100, 25)), 2),
        "samples": int(len(matched)),
    }


@st.cache_data(ttl=1800, show_spinner=False)
def load_batch(symbols: list[str], period: str) -> dict[str, pd.DataFrame]:
    result = {}
    try:
        raw_all = yf.download(symbols, period=period, auto_adjust=True, progress=False, group_by="ticker", threads=True)
    except Exception:
        raw_all = pd.DataFrame()

    for sym in symbols:
        try:
            if isinstance(raw_all.columns, pd.MultiIndex) and sym in raw_all.columns.get_level_values(0):
                sub = raw_all[sym]
            else:
                sub = yf.download(sym, period=period, auto_adjust=True, progress=False, threads=False)
            df = compute_indicators(sub)
            if not df.empty:
                result[sym] = df
        except Exception:
            continue
    return result


def row_lamps_html(row: pd.Series) -> str:
    specs = [
        ("l1_trend", "gray"), ("l2_momentum", "gray"), ("l3_volume", "gray"),
        ("l4_structure", "gray"), ("l5_adx", "red"), ("l6_bias", "red"),
    ]
    return "".join(lamp_html("green" if bool(row.get(c, False)) else off, size=14) for c, off in specs)


with st.sidebar:
    min_lights = st.slider("最低亮燈數門檻", min_value=3, max_value=6, value=4)
    min_samples = st.slider("精準組合最低歷史樣本數", min_value=5, max_value=30, value=12)
    use_mkt_filter = st.checkbox("大盤多頭濾網（僅統計 0050 站上 20MA 期間）", value=True)
    use_rs_filter = st.checkbox("強勢股濾網（近 20 日漲幅贏過 0050）", value=True)
    exclude_spike = st.checkbox("防炒作過濾（剔除異常爆量/大振幅）", value=True)
    period = st.selectbox("歷史統計回溯區間", ["3y", "5y"], index=1)

symbols = list(TW50_ALL.keys())
with st.spinner("正在計算台灣 50 精準燈號組合與大盤濾網勝率..."):
    loaded_dfs = load_batch(symbols, period)

mkt_df = loaded_dfs.get("0050.TW", pd.DataFrame())
if not mkt_df.empty:
    mkt_bull = mkt_df["l1_trend"]
    mkt_ret20 = float(mkt_df["ret20"].iloc[-1])
    mkt_is_bull_now = bool(mkt_bull.iloc[-1])
else:
    mkt_bull = pd.Series(dtype=bool)
    mkt_ret20 = 0.0
    mkt_is_bull_now = True

if mkt_is_bull_now:
    st.info(f"大盤環境（0050）：**多頭趨勢（站上 20MA）**｜近 20 日報酬：**{mkt_ret20*100:+.2f}%**")
else:
    st.warning(f"大盤環境（0050）：**非多頭（跌破或月線下彎）**｜近 20 日報酬：**{mkt_ret20*100:+.2f}%**（建議縮減部位）")

records = []
for sym, df in loaded_dfs.items():
    if sym == "0050.TW":
        continue
    latest = df.iloc[-1]
    if exclude_spike and bool(latest.get("is_manipulated", False)):
        continue
    lights = int(latest.get("lights_on", 0))
    if lights < min_lights:
        continue

    stock_ret20 = float(latest.get("ret20", 0.0))
    if use_rs_filter and stock_ret20 <= mkt_ret20:
        continue

    pattern = str(latest["pattern_code"])
    stats = forward_15d_exact(
        df,
        mkt_bull=mkt_bull,
        target_pattern=pattern,
        use_mkt_filter=use_mkt_filter,
        round_trip_cost=0.0038,
    )
    if stats["samples"] < min_samples:
        continue

    close_val = float(latest["Close"])
    records.append(
        {
            "sym": sym,
            "name": TW50_ALL.get(sym, sym),
            "lights": lights,
            "pattern": pattern,
            "lamps": row_lamps_html(latest),
            "close": close_val,
            "stop": close_val * 0.93,
            "win_rate": stats["win_rate"],
            "avg_ret": stats["avg_ret"],
            "p25_ret": stats["p25_ret"],
            "samples": stats["samples"],
            "rs_diff": round((stock_ret20 - mkt_ret20) * 100, 1),
        }
    )

records.sort(key=lambda r: (-r["win_rate"], -r["p25_ret"], -r["avg_ret"]))
top10 = records[:10]

rows_html = []
for idx, r in enumerate(top10, start=1):
    rows_html.append(
        f"<tr style='border-bottom:1px solid #2d2d2d;'>"
        f"<td style='padding:8px;'><b>#{idx}</b></td>"
        f"<td style='padding:8px;'><b>{r['name']}</b><br><span style='font-size:12px;color:#9ca3af;'>{r['sym']} (強於大盤 {r['rs_diff']:+.1f}%)</span></td>"
        f"<td style='padding:8px;'><b style='color:#4ade80;font-size:15px;'>{r['win_rate']:.1f}%</b><br><span style='font-size:12px;color:#9ca3af;'>({r['samples']}次精準同型)</span></td>"
        f"<td style='padding:8px;'>均 <b>{r['avg_ret']:+.2f}%</b><br><span style='font-size:12px;color:#facc15;'>P25下限 {r['p25_ret']:+.2f}%</span></td>"
        f"<td style='padding:8px;'>{r['lamps']} <b>{r['lights']}/6</b></td>"
        f"<td style='padding:8px;'>{r['close']:.2f} / <b>{r['stop']:.2f}</b></td>"
        "</tr>"
    )

st.subheader(f"精準燈號組合＋大盤濾網：未來 15 日勝率前 {len(top10)} 大")
if rows_html:
    table_html = (
        "<div style='overflow-x:auto;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:14px;'>"
        "<thead><tr style='border-bottom:2px solid #555;text-align:left;'>"
        "<th style='padding:8px;'>排名</th>"
        "<th style='padding:8px;'>名稱 / 相對強弱</th>"
        "<th style='padding:8px;'>精準勝率</th>"
        "<th style='padding:8px;'>15日平均 / P25</th>"
        "<th style='padding:8px;'>今日精準燈號</th>"
        "<th style='padding:8px;'>收盤 / -7%停損</th>"
        "</tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)
else:
    st.warning("在目前嚴格濾網下無符合個股，可點左上角 `>>` 適度放寬「強勢股濾網」或降低「最低樣本數」。")
