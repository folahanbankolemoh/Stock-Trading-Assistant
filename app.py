import io
import datetime as dt
from datetime import timedelta

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

# Optional: yfinance (for ticker info + OHLC)
try:
    import yfinance as yf
    YF_OK = True
except ModuleNotFoundError:
    YF_OK = False

# Optional: Altair for nicer charts (with markers)
try:
    import altair as alt
    ALTAIR_OK = True
except ModuleNotFoundError:
    ALTAIR_OK = False

# Optional: drawable canvas to click highs/lows on a screenshot
try:
    from streamlit_drawable_canvas import st_canvas
    CANVAS_OK = True
except ModuleNotFoundError:
    CANVAS_OK = False

st.set_page_config(page_title="TradeWins AI", page_icon="📈", layout="wide")
st.title("TradeWins AI")
st.caption("Educational tool. Heuristics only. Not trading advice.")

with st.expander("Disclaimer"):
    st.warning("Educational prototype. Heuristics only. Not trading advice.")

st.write(
    "Upload up to five chart screenshots and enter a ticker. "
    "TradeWins AI will analyze screenshot bias, detect 4H FVGs, compute premarket high and low, "
    "and let you ask questions in a chat box (news, earnings, screenshots, FVGs, premarket levels)."
)

# -------------------------------
# Sidebar parameters (screenshot classifier)
# -------------------------------
st.sidebar.header("Screenshot Heuristic Settings")
downsample = st.sidebar.slider("Downsample factor", 2, 12, 6, 1)
brightness_floor = st.sidebar.slider("Brightness floor", 0, 255, 40, 5)
diff_margin = st.sidebar.slider("Red/Green dominance margin", 0, 255, 35, 5)
neutral_band = st.sidebar.slider("Neutral band %", 0, 50, 10, 1)

# -------------------------------
# Helpers
# -------------------------------
def classify_image(
    img: Image.Image,
    downsample_factor: int = 6,
    brightness_floor: int = 40,
    diff_margin: int = 35,
    neutral_band_pct: int = 10,
    crop_top_pct: float = 0.10,
    crop_bottom_pct: float = 0.10,
):
    """
    Color-dominance heuristic.
    Crops top/bottom to reduce chart UI text impact.
    """
    if img.mode != "RGB":
        img = img.convert("RGB")

    w, h = img.size
    top = int(h * crop_top_pct)
    bottom = int(h * (1.0 - crop_bottom_pct))
    if bottom > top + 10:
        img = img.crop((0, top, w, bottom))

    w, h = img.size
    new_size = (max(1, w // downsample_factor), max(1, h // downsample_factor))
    small = img.resize(new_size, Image.BILINEAR)
    arr = np.asarray(small, dtype=np.int16)

    R, G, B = arr[..., 0], arr[..., 1], arr[..., 2]
    bright = (R > brightness_floor) | (G > brightness_floor) | (B > brightness_floor)

    red_mask = bright & (R - G >= diff_margin) & (R > G)
    green_mask = bright & (G - R >= diff_margin) & (G > R)

    red = int(np.count_nonzero(red_mask))
    green = int(np.count_nonzero(green_mask))
    total = red + green

    verdict = "Neutral"
    confidence = 0.0
    if total > 0:
        diff = abs(green - red)
        pct_diff = 100.0 * diff / max(green, red)
        if pct_diff < neutral_band_pct:
            verdict = "Neutral"
            confidence = 1.0 - (pct_diff / max(1, neutral_band_pct))
        else:
            verdict = "Bullish" if green > red else "Bearish"
            confidence = min(0.99, pct_diff / 100.0)

    details = {
        "red_pixels": red,
        "green_pixels": green,
        "pct_green": (100.0 * green / total) if total else 0.0,
    }
    return verdict, confidence, details, small

def detect_fvgs_4h(df4h: pd.DataFrame, lookback: int = 300):
    """
    Simple 3-candle FVG heuristic:
    - Bullish FVG if c1.high < c3.low and middle candle body > 0.5 * ATR(14)
    - Bearish FVG if c1.low  > c3.high and middle candle body > 0.5 * ATR(14)
    """
    out = []
    if df4h is None or len(df4h) < 30:
        return out

    d = df4h.tail(lookback).copy()

    tr = np.maximum.reduce([
        d["High"] - d["Low"],
        (d["High"] - d["Close"].shift()).abs(),
        (d["Low"] - d["Close"].shift()).abs(),
    ])
    atr = pd.Series(tr).rolling(14, min_periods=1).mean().values

    opens = d["Open"].values
    closes = d["Close"].values
    highs = d["High"].values
    lows = d["Low"].values
    idx = d.index.to_list()

    for i in range(2, len(d)):
        h1, l1 = highs[i - 2], lows[i - 2]
        h3, l3 = highs[i], lows[i]
        body2 = abs(closes[i - 1] - opens[i - 1])
        atr2 = atr[i - 1] if i - 1 < len(atr) else body2
        big_middle = body2 > 0.5 * atr2
        if not big_middle:
            continue

        if h1 < l3:
            out.append({
                "kind": "bullish",
                "gap_top": float(l3),
                "gap_bottom": float(h1),
                "middle_time": idx[i - 1],
            })
        if l1 > h3:
            out.append({
                "kind": "bearish",
                "gap_top": float(l1),
                "gap_bottom": float(h3),
                "middle_time": idx[i - 1],
            })
    return out

def alignment(biases):
    vals = [b for b in biases if b in ("Bullish", "Bearish")]
    if len(vals) < len(biases):
        return "Mixed/Neutral"
    if len(set(vals)) == 1:
        return vals[0]
    return "Mixed/Neutral"

def normalize_ohlc_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    df = df.copy()

    if hasattr(df.columns, "levels") and len(getattr(df.columns, "levels", [])) > 1:
        flat = []
        for c in df.columns:
            if isinstance(c, tuple):
                flat.append(str(c[-1]))
            else:
                flat.append(str(c))
        df.columns = flat

    df.columns = [str(c).strip().title() for c in df.columns]

    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert(None)
    return df

def fetch_4h_and_fvg(ticker: str):
    df4h, fvg_info = None, []
    if not YF_OK:
        return df4h, fvg_info, "Install yfinance to enable 4H FVG detection."

    try:
        end = dt.datetime.now()
        start = end - dt.timedelta(days=120)
        df = yf.download(
            ticker,
            start=start,
            end=end,
            interval="60m",
            prepost=True,
            auto_adjust=False,
            actions=False,
            group_by="column",
            progress=False,
            threads=False,
        )
        if df is None or df.empty:
            return None, [], "No data returned from Yahoo."

        df = normalize_ohlc_columns(df)
        required = {"Open", "High", "Low", "Close", "Volume"}
        if not required.issubset(df.columns):
            aliases = {c.lower(): c for c in df.columns}
            missing = [k for k in ["open", "high", "low", "close", "volume"] if k not in aliases]
            if missing:
                return None, [], f"Yahoo returned unexpected columns. Got: {set(df.columns)}"

        df4h = (
            df.resample("4H")
            .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
            .dropna()
        )
        fvg_info = detect_fvgs_4h(df4h)
        return df4h, fvg_info, None
    except Exception as e:
        return None, [], f"Yahoo data fetch failed: {e}"

def last_trading_day_premarket_hl(ticker: str):
    if not YF_OK:
        return None, None, None, None, "Install yfinance to enable premarket HL."

    try:
        end = dt.datetime.now()
        start = end - timedelta(days=7)
        df5 = yf.download(
            ticker,
            start=start,
            end=end,
            interval="5m",
            prepost=True,
            auto_adjust=False,
            actions=False,
            group_by="column",
            progress=False,
            threads=False,
        )
        if df5 is None or df5.empty:
            return None, None, None, None, "No intraday data returned."

        df5 = normalize_ohlc_columns(df5)

        idx = pd.to_datetime(df5.index)
        if getattr(idx, "tz", None) is None:
            idx = idx.tz_localize("UTC")
        idx_ny = idx.tz_convert("America/New_York")
        df5.index = idx_ny

        last_day = df5.index.date.max()

        day_mask = df5.index.date == last_day
        time_mask = (df5.index.time >= dt.time(4, 0)) & (df5.index.time <= dt.time(9, 30))
        pre = df5.loc[day_mask & time_mask]

        if pre.empty:
            prev_day = last_day - timedelta(days=1)
            day_mask = df5.index.date == prev_day
            pre = df5.loc[day_mask & time_mask]
            if pre.empty:
                return df5, last_day, None, None, "No premarket window found in the last two sessions."

        pre_hi = float(pre["High"].max())
        pre_lo = float(pre["Low"].min())
        the_day = pre.index.date.max()
        return df5, the_day, pre_hi, pre_lo, None
    except Exception as e:
        return None, None, None, None, f"Intraday fetch failed: {e}"

def get_news(ticker: str, limit: int = 8):
    if not YF_OK:
        return []
    try:
        t = yf.Ticker(ticker)
        raw = t.news or []
        items = []
        for x in raw[:limit]:
            items.append({
                "title": x.get("title"),
                "publisher": x.get("publisher"),
                "link": x.get("link"),
                "published": x.get("providerPublishTime"),
            })
        return items
    except Exception:
        return []

def get_earnings_dates(ticker: str, limit: int = 6):
    if not YF_OK:
        return []
    try:
        t = yf.Ticker(ticker)
        df = t.get_earnings_dates(limit=limit)
        if df is None or df.empty:
            return []
        return df.reset_index().to_dict(orient="records")
    except Exception:
        return []

# -------------------------------
# Inputs
# -------------------------------
ticker = st.text_input("Enter stock ticker (e.g., AAPL, NVDA):").strip().upper()
labels = ["Premarket", "4H", "1H", "15M", "5M"]

colu = st.columns(5)
uploads = []
for i, lab in enumerate(labels):
    with colu[i]:
        uploads.append(st.file_uploader(f"{lab} screenshot", type=["png", "jpg", "jpeg", "webp"], key=f"up_{i}"))

# -------------------------------
# Fetch 4H data & FVGs
# -------------------------------
fvg_info = []
df4h = None
warn_4h = None
if ticker:
    df4h, fvg_info, warn_4h = fetch_4h_and_fvg(ticker)
    if warn_4h:
        st.info(warn_4h)

# -------------------------------
# Process screenshots
# -------------------------------
results = []
premarket_img_for_canvas = None

if any(uploads):
    st.subheader("Screenshot analysis")
    grid = st.columns(5)
    for i, uf in enumerate(uploads):
        if uf is None:
            results.append({"label": labels[i], "bias": "Missing", "confidence": 0.0, "reason": "No image provided."})
            continue

        uploaded_img = Image.open(uf)
        bias, conf, details, _small = classify_image(
            uploaded_img,
            downsample_factor=downsample,
            brightness_floor=brightness_floor,
            diff_margin=diff_margin,
            neutral_band_pct=neutral_band,
        )
        reason = {
            "Bullish": "More green than red.",
            "Bearish": "More red than green.",
            "Neutral": "Greens and reds are balanced.",
        }[bias]

        results.append({
            "label": labels[i],
            "bias": bias,
            "confidence": float(conf),
            "details": details,
            "reason": reason,
        })

        with grid[i]:
            st.image(uploaded_img, caption=f"{labels[i]}: {bias} ({conf:.2f})", use_container_width=True)
            st.write(reason)

        if i == 0:
            premarket_img_for_canvas = uploaded_img

# -------------------------------
# 4H FVG + swings chart
# -------------------------------
st.subheader("4H Fair Value Gaps (Yahoo Finance)")
if ticker and df4h is not None and len(df4h) > 0:
    d4 = df4h.copy().reset_index().rename(columns={"index": "Datetime"})
    win = 5
    d4["is_high"] = d4["High"] == d4["High"].rolling(win, center=True).max()
    d4["is_low"] = d4["Low"] == d4["Low"].rolling(win, center=True).min()

    if ALTAIR_OK:
        base = alt.Chart(d4).mark_line().encode(
            x="Datetime:T",
            y="Close:Q",
            tooltip=["Datetime:T", "Open:Q", "High:Q", "Low:Q", "Close:Q", "Volume:Q"],
        )
        highs = alt.Chart(d4[d4["is_high"] == True]).mark_point(size=60, shape="triangle-up").encode(
            x="Datetime:T", y="High:Q", tooltip=["Datetime:T", "High:Q"]
        )
        lows = alt.Chart(d4[d4["is_low"] == True]).mark_point(size=60, shape="triangle-down").encode(
            x="Datetime:T", y="Low:Q", tooltip=["Datetime:T", "Low:Q"]
        )
        st.altair_chart(base + highs + lows, use_container_width=True)
    else:
        st.line_chart(df4h["Close"])
        st.caption("Install altair for swing markers.")

    if fvg_info:
        st.write("Recent FVGs:")
        for f in fvg_info[-3:]:
            st.write(f"- {f['kind']} gap [{f['gap_bottom']:.2f}, {f['gap_top']:.2f}] near {f['middle_time']}")
    else:
        st.write("No large middle-candle FVGs detected (by this heuristic).")
elif ticker:
    st.write("No 4H data to analyze.")

# -------------------------------
# Premarket High/Low (auto)
# -------------------------------
st.subheader("Premarket High/Low")
if ticker:
    df5, day_ny, pre_hi, pre_lo, warn_pre = last_trading_day_premarket_hl(ticker)
    if warn_pre:
        st.info(warn_pre)
    if df5 is not None and day_ny is not None:
        d5 = df5.copy().reset_index().rename(columns={"index": "Datetime"})
        mask_day = d5["Datetime"].dt.date == day_ny

        if ALTAIR_OK and not d5.loc[mask_day].empty:
            base = alt.Chart(d5.loc[mask_day]).mark_line().encode(
                x=alt.X("Datetime:T", title=f"{day_ny} (America/New_York)"),
                y=alt.Y("Close:Q"),
                tooltip=["Datetime:T", "Open:Q", "High:Q", "Low:Q", "Close:Q", "Volume:Q"],
            )
            layers = base
            if pre_hi is not None and pre_lo is not None:
                hi_rule = alt.Chart(pd.DataFrame({"y": [pre_hi]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")
                lo_rule = alt.Chart(pd.DataFrame({"y": [pre_lo]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")
                lbl = alt.Chart(pd.DataFrame({
                    "y": [pre_hi, pre_lo],
                    "label": [f"Premarket High {pre_hi:.2f}", f"Premarket Low {pre_lo:.2f}"],
                })).mark_text(dy=-8).encode(y="y:Q", text="label:N")
                layers = base + hi_rule + lo_rule + lbl
            st.altair_chart(layers, use_container_width=True)
        elif not d5.loc[mask_day].empty:
            st.line_chart(d5.loc[mask_day].set_index("Datetime")["Close"])
            if pre_hi is not None and pre_lo is not None:
                st.write(f"Premarket High: {pre_hi:.2f}  Premarket Low: {pre_lo:.2f}")

# -------------------------------
# Manual markup (optional)
# -------------------------------
if premarket_img_for_canvas is not None:
    st.subheader("Premarket Screenshot Markup (Manual)")
    if not CANVAS_OK:
        st.info("Install streamlit-drawable-canvas: pip install streamlit-drawable-canvas")
    else:
        st.write("Click two points on the premarket screenshot: High then Low.")
        canvas_result = st_canvas(
            fill_color="rgba(255, 165, 0, 0.3)",
            stroke_width=3,
            stroke_color="#00AAFF",
            background_image=premarket_img_for_canvas,
            update_streamlit=True,
            height=premarket_img_for_canvas.height,
            width=premarket_img_for_canvas.width,
            drawing_mode="point",
            point_display_radius=6,
            key="premarket_canvas",
        )
        clicks = []
        if canvas_result.json_data is not None:
            for obj in canvas_result.json_data.get("objects", []):
                if obj.get("type") == "circle":
                    clicks.append((obj.get("left", 0), obj.get("top", 0)))

        if len(clicks) >= 2:
            hi_xy, lo_xy = clicks[0], clicks[1]
            st.success(f"Marked points: High (x={int(hi_xy[0])}, y={int(hi_xy[1])}), Low (x={int(lo_xy[0])}, y={int(lo_xy[1])})")
            st.caption("These are pixel markers, not price values.")

# -------------------------------
# Bias alignment
# -------------------------------
if results:
    st.subheader("Bias Alignment")
    row = pd.DataFrame(results)
    st.dataframe(row[["label", "bias", "confidence", "reason"]], hide_index=True)
    biases = [r["bias"] for r in results if r["bias"] != "Missing"]
    final = alignment(biases)
    if final in ("Bullish", "Bearish"):
        st.success(f"All provided screenshots align: {final}")
    else:
        st.info("Screenshots do not fully align or some are missing or neutral.")

# -------------------------------
# Chat box
# -------------------------------
st.subheader("Ask TradeWins AI")

if "chat" not in st.session_state:
    st.session_state.chat = [
        {"role": "assistant", "content": "Ask about news, earnings, screenshots, FVGs, or premarket levels."}
    ]

for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        st.write(m["content"])

user_msg = st.chat_input("Example: get news, next earnings, summarize screenshots, latest FVGs")
if user_msg:
    st.session_state.chat.append({"role": "user", "content": user_msg})

    text = user_msg.lower()
    lines = []

    if not ticker and ("news" in text or "earn" in text or "premarket" in text or "fvg" in text):
        lines.append("Enter a ticker first.")
    else:
        if "news" in text or "headline" in text:
            items = get_news(ticker)
            if not items:
                lines.append("No headlines returned.")
            else:
                lines.append("Recent headlines:")
                for x in items:
                    title = x.get("title") or "Untitled"
                    pub = x.get("publisher") or "Unknown"
                    lines.append(f"- {title} (source: {pub})")

        if "earn" in text or "earnings" in text or "report" in text:
            dates = get_earnings_dates(ticker)
            if not dates:
                lines.append("No earnings dates returned.")
            else:
                lines.append("Earnings entries:")
                for d in dates[:3]:
                    lines.append(f"- {d}")

        if "screenshot" in text or "images" in text or "summarize" in text:
            if not results:
                lines.append("No screenshot results yet. Upload images first.")
            else:
                lines.append("Screenshot summary:")
                for r in results:
                    if r["bias"] == "Missing":
                        continue
                    lines.append(f"- {r['label']}: {r['bias']} ({r['confidence']:.2f})")

        if "fvg" in text:
            if not fvg_info:
                lines.append("No recent 4H FVGs detected by this heuristic.")
            else:
                lines.append("Recent 4H FVGs:")
                for f in fvg_info[-3:]:
                    lines.append(f"- {f['kind']} gap [{f['gap_bottom']:.2f}, {f['gap_top']:.2f}] near {f['middle_time']}")

        if "premarket" in text or "pre-market" in text:
            _df5, day_ny, pre_hi, pre_lo, warn_pre = last_trading_day_premarket_hl(ticker)
            if warn_pre:
                lines.append(warn_pre)
            elif pre_hi is not None and pre_lo is not None:
                lines.append(f"Premarket levels for {day_ny}: high {pre_hi:.2f}, low {pre_lo:.2f}")

    if not lines:
        lines.append("Ask for news, earnings, screenshots, FVGs, or premarket levels.")

    st.session_state.chat.append({"role": "assistant", "content": "\n".join(lines)})
    st.rerun()

st.caption("TradeWins AI prototype")
