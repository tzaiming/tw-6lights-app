import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="台股 6 燈號未來 15 日勝率前 10 大", layout="wide")
st.title("台股 6 燈號：未來 15 交易日上漲機率前 10 大")
st.caption("聲明：本系統依「今日相同亮燈數」回溯近 3 年歷史第 15 個交易日之正報酬機率進行統計排序，僅供量化研究參考，不構成任何投資買賣建議。")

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
        lvl0 = df.columns.get_level_values(0)
        df.columns = lvl0 if "Close" in lvl0 else df.columns.get_level_values(-1)

    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in df.columns for col in needed):
        return pd.DataFrame()

    df = df[needed].apply(pd.to_numeric, errors="coerce").dropna().copy()
    if len(df) < 50:
        return pd.DataFrame()

    close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]
    df["ma5"] = close.rolling(5).mean()
    df["ma20"] = close.rolling(20).mean()
    vol_ma20 = vol.rolling(20).mean()

    # 1. 趨勢燈：收盤站上 20MA 且 20MA 上彎
    l1_trend = (close > df["ma20"]) & (df["ma20"] > df["ma20"].shift(1))

    # 2. 動能燈：MACD 柱狀體 > 0 或 RSI(14) >= 50
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    hist = dif - dif.ewm(span=9, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi14 = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))
    l2_momentum = (hist > 0) | (rsi14 >= 50)

    # 3. 量能燈：成交量 > 20 日均量 1.5 倍
    l3_volume = vol > (vol_ma20 * 1.5)

    # 4. 結構燈：底底高且收盤創 10 日高
    recent_low = low.shift(1).rolling(10).min()
    prev_low = low.shift(11).rolling(10).min()
    recent_high = high.shift(1).rolling(10).max()
    l4_structure = (recent_low > prev_low) & (close > recent_high)

    # 5. 環境燈：ADX(14) >= 20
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

    # 6. 風控燈：20MA 正乖離 < 10%
    bias20 = (close - df["ma20"]) / df["ma20"].replace(0, np.nan)
    l6_bias = bias20 < 0.10

    # 防炒作異常波動過濾（近5日單日漲幅>8%且量增3倍，或單日振幅>9.5%）
    daily_ret = close.pct_change()
    vol_ratio = vol / vol.shift(1).rolling(5).mean().replace(0, np.nan)
    amp = (high - low) / close.shift(1).replace(0, np.nan)
    spike = ((daily_ret > 0.08) & (vol_ratio > 3.0)) | (amp > 0.095)
    df["is_manipulated"] = spike.rolling(5).max().fillna(0).astype(bool)

    vote_sum = (
        l1_trend.fillna(False).astype(int)
        + l2_momentum.fillna(False).astype(int)
        + l3_volume.fillna(False).astype(int)
        + l4_structure.fillna(False).astype(int)
    )

    df["l1_trend"] = l1_trend.fillna(False)
    df["l2_momentum"] = l2_momentum.fillna(False)
    df["l3_volume"] = l3_volume.fillna(False)
    df["l4_structure"] = l4_structure.fillna(False)
    df["l5_adx"] = l5_adx.fillna(False)
    df["l6_bias"] = l6_bias.fillna(False)
    df["vote_sum"] = vote_sum
    df["lights_on"] = vote_sum + df["l5_adx"].astype(int) + df["l6_bias"].astype(int)
    df["entry_signal"] = (vote_sum >= 3) & df["l5_adx"] & df["l6_bias"]
    return df


def forward_15d_stats(df: pd.DataFrame, target_lights: int, round_trip_cost: float = 0.0038) -> dict:
    """統計過去出現相同亮燈數後，未來第 15 個交易日的正報酬機率與平均報酬"""
    n = len(df)
    if n < 40:
        return {"win_rate": 0.0, "avg_ret": 0.0, "samples": 0}

    # 以隔日開盤買進、第 15 個交易日收盤賣出計算淨報酬（扣交易成本）
    entry_open = df["Open"].shift(-1)
    exit_close_15 = df["Close"].shift(-15)
    fwd_ret = (exit_close_15 / entry_open - 1.0) - round_trip_cost

    # 排除最近 15 個交易日（尚未走完 15 天）
    valid_hist = df.iloc[:-15].copy()
    valid_ret = fwd_ret.iloc[:-15]

    mask = (valid_hist["lights_on"] == target_lights) & valid_ret.notna()
    matched = valid_ret[mask]

    if len(matched) == 0:
        return {"win_rate": 0.0, "avg_ret": 0.0, "samples": 0}

    return {
        "win_rate": round(float((matched > 0).mean() * 100), 1),
        "avg_ret": round(float(matched.mean() * 100), 2),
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
    min_lights = st.slider("最低亮燈數門檻（建議 ≥ 4 燈）", min_value=3, max_value=6, value=4)
    min_samples = st.slider("歷史最低樣本次數（避免偶發巧合）", min_value=3, max_value=20, value=5)
    exclude_spike = st.checkbox("開啟防炒作過濾（剔除近5日異常爆量/大振幅）", value=True)
    period = st.selectbox("歷史統計回溯區間", ["2y", "3y", "5y"], index=1)
    extra_raw = st.text_input("額外加入自選代號（逗號分隔）", value="")

extra = [s.strip().upper() for s in extra_raw.split(",") if s.strip()]
symbols = list(dict.fromkeys(list(TW50_ALL.keys()) + extra))

with st.spinner("正在掃描台灣 50 成分股並計算同燈號未來 15 日勝率..."):
    loaded_dfs = load_batch(symbols, period)

records = []
for sym, df in loaded_dfs.items():
    latest = df.iloc[-1]
    if exclude_spike and bool(latest.get("is_manipulated", False)):
        continue

    lights = int(latest.get("lights_on", 0))
    if lights < min_lights:
        continue

    cost = 0.0018 if sym.startswith("00") else 0.0038
    stats = forward_15d_stats(df, target_lights=lights, round_trip_cost=cost)
    if stats["samples"] < min_samples:
        continue

    close_val = float(latest["Close"])
    stop_val = close_val * 0.93
    name = TW50_ALL.get(sym, sym.replace(".TW", ""))

    records.append(
        {
            "sym": sym,
            "name": name,
            "lights": lights,
            "lamps": row_lamps_html(latest),
            "close": close_val,
            "stop": stop_val,
            "win_rate": stats["win_rate"],
            "avg_ret": stats["avg_ret"],
            "samples": stats["samples"],
            "qualified": bool(latest.get("entry_signal", False)),
        }
    )

# 直接依「未來 15 日歷史勝率」由高到低排序，取前 10 名
records.sort(key=lambda r: (-r["win_rate"], -r["avg_ret"], -r["lights"]))
top10 = records[:10]

if top10:
    top_names = "、".join(f"**{r['name']} ({r['win_rate']}%)**" for r in top10[:5])
    st.success(f"符合條件（≥{min_lights}燈且樣本≥{min_samples}次）依勝率排序前 5 強：{top_names}")
else:
    st.warning("目前門檻下無符合股票，請點左上角 `>>` 把「最低亮燈數門檻」調降至 3 燈試試。")

rows_html = []
for idx, r in enumerate(top10, start=1):
    tag = "🟢 策略全達標" if r["qualified"] else "🟡 亮燈達標"
    bg = "background:rgba(22,163,74,0.14);" if r["qualified"] else ""
    rows_html.append(
        f"<tr style='border-bottom:1px solid #2d2d2d;{bg}'>"
        f"<td style='padding:8px;'><b>#{idx}</b></td>"
        f"<td style='padding:8px;'><b>{r['name']}</b><br><span style='font-size:12px;color:#9ca3af;'>{r['sym']}</span></td>"
        f"<td style='padding:8px;'><b style='color:#4ade80;font-size:15px;'>{r['win_rate']:.1f}%</b><br><span style='font-size:12px;color:#9ca3af;'>({r['samples']}次樣本)</span></td>"
        f"<td style='padding:8px;'><b>{r['avg_ret']:+.2f}%</b></td>"
        f"<td style='padding:8px;'>{r['lamps']} <b>{r['lights']}/6</b><br><span style='font-size:12px;'>{tag}</span></td>"
        f"<td style='padding:8px;'>{r['close']:.2f} / <b>{r['stop']:.2f}</b></td>"
        "</tr>"
    )

st.subheader(f"未來 15 個交易日上漲機率前 {len(top10)} 大（依勝率排序）")
if rows_html:
    table_html = (
        "<div style='overflow-x:auto;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:14px;'>"
        "<thead><tr style='border-bottom:2px solid #555;text-align:left;'>"
        "<th style='padding:8px;'>排名</th>"
        "<th style='padding:8px;'>名稱 / 代號</th>"
        "<th style='padding:8px;'>15日上漲機率</th>"
        "<th style='padding:8px;'>15日平均報酬</th>"
        "<th style='padding:8px;'>今日 6 燈號</th>"
        "<th style='padding:8px;'>收盤 / -7%停損</th>"
        "</tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)

if loaded_dfs:
    st.markdown("---")
    detail_options = [r["sym"] for r in top10] if top10 else list(loaded_dfs.keys())
    detail_sym = st.selectbox(
        "檢視個股 6 燈號明細",
        detail_options,
        format_func=lambda s: f"{TW50_ALL.get(s, '')} ({s})",
    )
    df_d = loaded_dfs[detail_sym]
    latest_d = df_d.iloc[-1]
    st.subheader(f"{TW50_ALL.get(detail_sym, '')} ({detail_sym}) 燈號狀態（{df_d.index[-1].strftime('%Y-%m-%d')}）")

    labels = [
        ("1. 趨勢", "l1_trend", "gray"), ("2. 動能", "l2_momentum", "gray"),
        ("3. 量能", "l3_volume", "gray"), ("4. 結構", "l4_structure", "gray"),
        ("5. ADX趨勢", "l5_adx", "red"), ("6. 乖離風控", "l6_bias", "red"),
    ]
    cols = st.columns(6)
    for col, (title, key, off_color) in zip(cols, labels):
        on = bool(latest_d.get(key, False))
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
