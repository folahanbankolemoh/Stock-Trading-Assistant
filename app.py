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
except Exception:
    YF_OK = False

# Optional: Altair for nicer charts (with markers)
try:
    import altair as alt
    ALTAIR_OK = True
except Exception:
    ALTAIR_OK = False

# Optional: drawable canvas to click highs/lows on a screenshot
try:
    from streamlit_drawable_canvas import st_canvas
    CANVAS_OK = True
except Exception:
    CANVAS_OK = False

st.set_page_config(page_title="Bias & FVG Trade Helper", page_icon="📊", layout="wide")
st.title("📊 Bias & FVG Trade Helper (Prototype)")

st.write("""
This **prototype** asks for a stock ticker and five chart screenshots, then:
1) Pulls **4H** data and detects **FVGs**; shows **swing highs/lows** on the 4H chart.
2) Classifies each uploaded screenshot as **bullish / bearish / neutral** (and explains why).
3) Pulls **5-minute** intraday to auto-mark **premarket High/Low** (04:00–09:30 ET).  
   Or, lets you **click High/Low on your premarket screenshot** for a visual mark.
""")

with st.expander("Disclaimer"):
    st.warning("Educational prototype. Heuristics only — not trading advice. Screenshots must use clear red/green candles.")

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
def classify_image(img: Image.Image,
                   downsample_factor: int = 6,
                   brightness_floor: int = 40,
                   diff_margin: int = 35,
                   neutral_band_pct: int = 10):
    """Very simple color-dominance heuristic over a downsampled image."""
    if img.mode != "RGB":
        img = img.convert("RGB")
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
        "pct_green": (100 * green / total) if total else 0
    }
    return verdict, confidence, details, small

def detect_fvgs_4h(df4h: pd.DataFrame, lookback=300):
    """
    Very simple FVG heuristic over triplets (c1, c2, c3):
    - Bullish FVG if c1.high < c3.low and middle candle is large body (|close-open| > 0.5 * ATR)
    - Bearish FVG if c1.low > c3.high and middle candle is large body
    Returns list of dicts with kind ('bullish'/'bearish'), gap_top, gap_bottom, middle_time.
    """
    out = []
    if df4h is None or len(df4h) < 30:
        return out

    d = df4h.tail(lookback).copy()

    # Compute simple ATR(14)
    tr = np.maximum.reduce([
        d['High'] - d['Low'],
        (d['High'] - d['Close'].shift()).abs(),
        (d['Low'] - d['Close'].shift()).abs()
    ])
    atr = pd.Series(tr).rolling(14, min_periods=1).mean().values

    opens = d['Open'].values
    closes = d['Close'].values
    highs = d['High'].values
    lows = d['Low'].values
    idx = d.index.to_list()

    for i in range(2, len(d)):
        h1, l1 = highs[i-2], lows[i-2]
        h2, l2 = highs[i-1], lows[i-1]
        h3, l3 = highs[i], lows[i]
        body2 = abs(closes[i-1] - opens[i-1])
        atr2 = atr[i-1] if i-1 < len(atr) else body2
        big_middle = body2 > 0.5 * atr2  # heuristic threshold
        if not big_middle:
            continue
        # Bullish FVG: gap between c1.high and c3.low
        if h1 < l3:
            out.append({"kind": "bullish", "gap_top": float(l3), "gap_bottom": float(h1), "middle_time": idx[i-1]})
        # Bearish FVG: gap between c3.high and c1.low
        if l1 > h3:
            out.append({"kind": "bearish", "gap_top": float(l1), "gap_bottom": float(h3), "middle_time": idx[i-1]})
    return out

def alignment(biases):
    vals = [b for b in biases if b in ("Bullish", "Bearish")]
    if len(vals) < len(biases):  # some neutral
        return "Mixed/Neutral"
    if len(set(vals)) == 1:
        return vals[0]
    return "Mixed/Neutral"

def normalize_ohlc_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce yfinance output to single-level OHLCV with tz-naive index."""
    if df is None or df.empty:
        return df
    df = df.copy()

    # If columns are MultiIndex (e.g., ('AAPL','Open')), flatten to last element like 'Open'
    if hasattr(df.columns, "levels") and len(getattr(df.columns, "levels", [])) > 1:
        flat = []
        for c in df.columns:
            if isinstance(c, tuple):
                flat.append(str(c[-1]))
            else:
                flat.append(str(c))
        df.columns = flat

    # Normalize case and trim
    df.columns = [str(c).strip().title() for c in df.columns]

    # Ensure datetime index and drop timezone (resample needs tz-naive)
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert(None)
    return df

def fetch_4h_and_fvg(ticker: str):
    """Download 60m, force flat columns, resample to 4H, compute FVGs."""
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
            actions=False,          # avoid dividend/split extra cols
            group_by="column",      # force flat columns (no MultiIndex)
            progress=False,
            threads=False,          # more deterministic
        )
        if df is None or df.empty:
            return None, [], "No data returned from Yahoo."

        df = normalize_ohlc_columns(df)
        required = {"Open", "High", "Low", "Close", "Volume"}
        if not required.issubset(df.columns):
            # as a last resort, attempt a lowercase map check
            aliases = {c.lower(): c for c in df.columns}
            missing = [k for k in ["open","high","low","close","volume"] if k not in aliases]
            if missing:
                return None, [], f"Yahoo returned unexpected columns; need {required}, got {set(df.columns)}"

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
    """
    Pull 5-minute data for the last few days and compute the last trading day's
    premarket (04:00–09:30 America/New_York) high/low. Returns (df5, day, pre_hi, pre_lo, warn).
    """
    if not YF_OK:
        return None, None, None, None, "Install yfinance to enable premarket HL."
    try:
        # Pull ~7 days of 5-minute data to be safe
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

        # Convert index to America/New_York for accurate premarket filtering
        idx = pd.to_datetime(df5.index)
        if getattr(idx, "tz", None) is None:
            idx = idx.tz_localize("UTC")
        idx_ny = idx.tz_convert("America/New_York")
        df5.index = idx_ny

        # Determine the last trading day in data (NY date)
        last_day = df5.index.date.max()

        # Premarket window 04:00–09:30 of that day
        day_mask = df5.index.date == last_day
        time_mask = (df5.index.time >= dt.time(4, 0)) & (df5.index.time <= dt.time(9, 30))
        pre = df5.loc[day_mask & time_mask]

        if pre.empty:
            # Try previous day (e.g., if last_day is weekend/holiday)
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

# -------------------------------
# Inputs
# -------------------------------
ticker = st.text_input("Enter stock ticker (e.g., AAPL, NVDA):").strip().upper()
colu = st.columns(5)
labels = ["Premarket (screenshot)", "4H (screenshot)", "1H (screenshot)", "15M (screenshot)", "5M (screenshot)"]
uploads = []
for i, lab in enumerate(labels):
    with colu[i % 5]:
        uploads.append(st.file_uploader(lab, type=["png","jpg","jpeg","webp"], key=f"up_{i}"))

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
# Process screenshots (+ reasons)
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

        img = Image.open(uf)
        bias, conf, details, small = classify_image(
            img,
            downsample_factor=downsample,
            brightness_floor=brightness_floor,
            diff_margin=diff_margin,
            neutral_band_pct=neutral_band
        )
        reason = {
            "Bullish": "More green pixels than red → buyers dominant.",
            "Bearish": "More red pixels than green → sellers dominant.",
            "Neutral": "Greens and reds are balanced."
        }[bias]

        results.append({
            "label": labels[i],
            "bias": bias,
            "confidence": conf,
            "details": details,
            "reason": reason
        })

        with grid[i % 5]:
            st.image(img, caption=f"{labels[i]} — {bias} ({conf:.2f})", use_container_width=True)
            st.write(reason)

        if i == 0:
            premarket_img_for_canvas = img

    st.caption("Quick defs: **Bullish** = buyers push price up (green > red). **Bearish** = sellers push price down (red > green).")

# -------------------------------
# 4H Fair Value Gaps + swing highs/lows chart
# -------------------------------
st.subheader("4H Fair Value Gaps (from Yahoo Finance)")
if ticker and df4h is not None and len(df4h) > 0:
    d4 = df4h.copy().reset_index().rename(columns={"index": "Datetime"})
    # Local swing pivots using a centered window
    win = 5
    d4["is_high"] = d4["High"] == d4["High"].rolling(win, center=True).max()
    d4["is_low"]  = d4["Low"]  == d4["Low"].rolling(win, center=True).min()

    if ALTAIR_OK:
        base = alt.Chart(d4).mark_line().encode(
            x="Datetime:T",
            y="Close:Q",
            tooltip=["Datetime:T", "Open:Q", "High:Q", "Low:Q", "Close:Q", "Volume:Q"]
        )
        highs = alt.Chart(d4[d4["is_high"] == True]).mark_point(size=60, shape="triangle-up").encode(
            x="Datetime:T", y="High:Q", tooltip=["Datetime:T","High:Q"]
        )
        lows = alt.Chart(d4[d4["is_low"] == True]).mark_point(size=60, shape="triangle-down").encode(
            x="Datetime:T", y="Low:Q", tooltip=["Datetime:T","Low:Q"]
        )
        st.altair_chart(base + highs + lows, use_container_width=True)
    else:
        st.line_chart(df4h["Close"])
        st.caption("(Install altair for highs/lows markers.)")

    if fvg_info:
        recent = fvg_info[-3:]
        for f in recent:
            st.write(f"- **{f['kind'].title()} FVG** around `{f['middle_time']}`: gap ≈ [{f['gap_bottom']:.2f}, {f['gap_top']:.2f}]")
    else:
        st.write("No large middle-candle FVGs detected in the recent 4H data (by this heuristic).")
elif ticker:
    st.write("No 4H data to analyze.")

# -------------------------------
# Premarket H/L — Option A: auto from intraday data (recommended)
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
                tooltip=["Datetime:T", "Open:Q", "High:Q", "Low:Q", "Close:Q", "Volume:Q"]
            )
            layers = base
            if pre_hi is not None and pre_lo is not None:
                hi_rule = alt.Chart(pd.DataFrame({"y":[pre_hi]})).mark_rule(strokeDash=[4,4]).encode(y="y:Q")
                lo_rule = alt.Chart(pd.DataFrame({"y":[pre_lo]})).mark_rule(strokeDash=[4,4]).encode(y="y:Q")
                labels = alt.Chart(pd.DataFrame({
                    "y":[pre_hi, pre_lo],
                    "label":[f"Premkt High {pre_hi:.2f}", f"Premkt Low {pre_lo:.2f}"]
                })).mark_text(dy=-8).encode(y="y:Q", text="label:N")
                layers = base + hi_rule + lo_rule + labels
            st.altair_chart(layers, use_container_width=True)
        elif not d5.loc[mask_day].empty:
            st.line_chart(d5.loc[mask_day].set_index("Datetime")["Close"])
            if pre_hi is not None and pre_lo is not None:
                st.write(f"Premarket High: **{pre_hi:.2f}**, Low: **{pre_lo:.2f}**")
        else:
            st.write("No intraday data for the last session day.")

# -------------------------------
# Premarket H/L — Option B: manual marking on your screenshot
# -------------------------------
if premarket_img_for_canvas is not None:
    st.subheader("Premarket Screenshot Markup (Manual)")
    if not CANVAS_OK:
        st.info("Install `streamlit-drawable-canvas` to mark highs/lows on the image: `pip install streamlit-drawable-canvas`")
    else:
        st.write("Click **two points** on your premarket screenshot: the **High** and the **Low** (in that order).")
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
                if obj.get("type") == "circle":  # points are circles
                    clicks.append((obj.get("left", 0), obj.get("top", 0)))
        if len(clicks) >= 2:
            hi_xy, lo_xy = clicks[0], clicks[1]
            st.success(f"Marked points → High @ (x={int(hi_xy[0])}, y={int(hi_xy[1])}), Low @ (x={int(lo_xy[0])}, y={int(lo_xy[1])})")
            st.caption("These are **visual markers** on the image (pixels), not price values. Use the auto mode above for numeric H/L.")

# -------------------------------
# Decision helper
# -------------------------------
if results:
    st.subheader("Bias Alignment")
    row = pd.DataFrame(results)
    st.dataframe(row[["label","bias","confidence","reason"]], hide_index=True)
    biases = [r["bias"] for r in results if r["bias"] != "Missing"]
    final = alignment(biases)
    if final in ("Bullish", "Bearish"):
        st.success(f"All provided screenshots align: **{final}**. Consider the setup if it matches your plan.")
    else:
        st.info("Screenshots do **not** fully align or some are missing/neutral. No trade suggestion.")

st.caption("Prototype v0.5 • Heuristics only • yfinance used for FVG + premarket H/L (5m)")
