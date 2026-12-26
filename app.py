"""Irrigation advisor. Run with:  streamlit run app.py
Needs dataset_with_crop.csv, plus lstm_model.keras and sarima_model.pkl (from claude_1.ipynb) in the same folder.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

HERE = Path(__file__).parent
HORIZONS = [6, 12, 24, 48]
LOOKBACK, HISTORY, SCALE = 72, 7 * 24, 3.0
LOG = HERE / "irrigation_log.csv"  # every irrigation you confirm is saved here
SOAK = pd.Timedelta(hours=2)  # readings sooner than this after watering may not show it yet
COLS = ["Soil_Moisture", "Soil_Temp", "Atmospheric_Temp", "Humidity", "Dew_Point"]
MODEL_CROPS = ["Chickpea", "Cotton", "Maize", "Mustard", "Rice", "Wheat"]
CROPS = {  # root depth (mm), p = share of available water usable without stress
    "Wheat": (600, 0.55), "Maize": (600, 0.55),
    "Tomato": (500, 0.40), "Potato": (400, 0.35),
}

st.set_page_config(page_title="Irrigation advisor", page_icon="💧", layout="wide")


@st.cache_resource
def load_models():
    with open(HERE / "sarima_model.pkl", "rb") as f:  # only open a pickle you made yourself
        saved = pickle.load(f)
    return keras.models.load_model(HERE / "lstm_model.keras"), saved


@st.cache_data
def load_data(source):
    df = pd.read_csv(source)
    df["Time"] = pd.to_datetime(df["Time"])
    return df.dropna(subset=["Time"] + COLS).sort_values("Time").reset_index(drop=True)


def forecast(window, crop):
    """Soil moisture 6, 12, 24 and 48 hours after the last row of `window`."""
    lstm, saved = load_models()
    f = window[COLS].copy()
    hour, day = window["Time"].dt.hour, window["Time"].dt.dayofyear
    f["Moisture_Change"] = window["Soil_Moisture"].diff().fillna(0)
    f["Hour_sin"], f["Hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    f["Year_sin"], f["Year_cos"] = np.sin(2 * np.pi * day / 365), np.cos(2 * np.pi * day / 365)

    for name in MODEL_CROPS:  # one 0/1 column per crop, as in the notebook
        f[f"Crop_{name}"] = float(name == crop)
    f = f[saved["mean"].index]  # same column order as in training

    X = ((f - saved["mean"]) / saved["std"]).values[-LOOKBACK:].astype("float32")
    now = window["Soil_Moisture"].iloc[-1]
    from_lstm = now + lstm.predict(X[None], verbose=0)[0] * SCALE

    recent = window["Soil_Moisture"].values[-HISTORY:]
    steps = np.asarray(saved["sarima"].apply(recent).forecast(48))
    from_sarima = np.array([steps[h - 1] for h in HORIZONS])

    w = saved["weights"]
    return w * from_lstm + (1 - w) * from_sarima


def load_log():
    if LOG.exists():
        return pd.read_csv(LOG, parse_dates=["Time"])
    return pd.DataFrame(columns=["Time", "Crop", "Before", "After", "Depth_mm", "Litres"])


def record_irrigation(crop, before, after, depth, litres):
    row = pd.DataFrame([{"Time": pd.Timestamp.now(), "Crop": crop, "Before": round(before, 1),
                         "After": round(after, 1), "Depth_mm": round(depth, 1), "Litres": round(litres)}])
    row.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)


def undo_irrigation(index):
    load_log().drop(index).to_csv(LOG, index=False)


def local_time(t):
    """Drop the time zone, converting to this computer's local time first."""
    if t.tzinfo is None:
        return t
    return pd.Timestamp(t.to_pydatetime().astimezone()).tz_localize(None)


st.title("Irrigation advisor")

with st.sidebar:
    upload = st.file_uploader("Newer sensor readings (CSV, same columns)", type="csv")

df = None
if upload is not None or (HERE / "dataset_with_crop.csv").exists():
    df = load_data(upload if upload is not None else HERE / "dataset_with_crop.csv")
latest = 18.0 if df is None or df.empty else float(df["Soil_Moisture"].iloc[-1])

with st.container(border=True):
    st.header("1. Field details")
    # start on the crop in the latest reading, if the data has one
    last = str(df["Crop"].iloc[-1]).strip().title() if df is not None and len(df) and "Crop" in df else ""
    options = MODEL_CROPS + ["Other"]
    crop = st.selectbox("Crop", options, index=options.index(last) if last in options else MODEL_CROPS.index("Wheat"))
    if crop == "Other":
        crop = st.text_input("Crop name", placeholder="e.g. Tomato, potato").strip().title()
    mode = st.radio("How do you want to enter your land measurement?",
                    ["Total area", "Length × width"], horizontal=True)
    if mode == "Total area":
        left, right = st.columns([2, 1])
        size = left.number_input("Land area", 0.01, value=1000.0)
        units = {"Square feet (ft²)": 0.092903, "Square metres (m²)": 1.0,
                 "Acres": 4046.86, "Hectares": 10000.0}
        area = size * units[right.selectbox("Area unit", list(units))]
    else:
        c1, c2, c3 = st.columns(3)
        length = c1.number_input("Length", 0.1, value=50.0)
        width = c2.number_input("Width", 0.1, value=20.0)
        unit = c3.selectbox("Length unit", ["Feet", "Metres"])
        area = length * width * (0.092903 if unit == "Feet" else 1.0)

    st.divider()
    st.header("2. Soil and irrigation details")
    use_model = st.checkbox("Use the next 24-hour soil-moisture forecast from my model",
                            help="Uses the SARIMA + LSTM forecast from your notebook.",
                            disabled=crop not in MODEL_CROPS) and crop in MODEL_CROPS
    if crop not in MODEL_CROPS:
        st.caption("The forecast is only available for the six crops the model was trained on.")
    # Has this crop been watered since the latest sensor reading?
    log = load_log()
    mine = log[log["Crop"] == crop]
    done = None if mine.empty else mine.iloc[-1]
    newer_data = (done is not None and df is not None and len(df) > 0
                  and local_time(df["Time"].iloc[-1]) >= done["Time"] + SOAK)
    use_log = done is not None and not newer_data
    now = st.number_input("Current soil moisture (%)", 0.0, 100.0,
                          float(done["After"]) if use_log else latest,
                          key=f"moisture_{crop}_{done['Time'] if use_log else 'data'}",
                          help="Starts at the estimate after your last irrigation, or the latest sensor reading if newer.")
    if done is not None:
        st.info(f"Last irrigation: {done['Time']:%d %b, %I:%M %p}, {done['Litres']:,.0f} litres.")
        st.button("Undo this irrigation", on_click=undo_irrigation, args=(mine.index[-1],))

    # Suggested trigger and depth for crops in the notebook; editable
    known = CROPS.get(crop)
    trigger0 = round(30 - known[1] * (30 - 12), 1) if known else 20.0
    depth0 = float(known[0]) if known else 300.0
    a, b, c = st.columns(3)
    trigger = a.number_input("Irrigation trigger (%)", 0.0, 100.0, trigger0, key=f"trigger_{crop}",
                             help="Irrigate when moisture falls below this.")
    target = b.number_input("Target soil moisture (%)", 0.0, 100.0, 30.0,
                            help="Usually the field capacity of your soil.")
    root = c.number_input("Effective root-zone depth (mm)", 10.0, 3000.0, depth0, key=f"root_{crop}",
                          help="Depth of soil the roots draw water from.")
    if crop and not known:
        st.caption(f"No preset for {crop}. Check the trigger and root depth for this crop.")

    st.divider()
    st.header("3. Water supply")
    d, e = st.columns(2)
    method = d.radio("Irrigation method", ["Sprinkler", "Drip"], horizontal=True)
    pump = e.number_input("Pump flow (litres per minute, 0 if unknown)", 0.0, value=0.0)

if target <= trigger:
    st.error("Target soil moisture must be higher than the irrigation trigger.")
    st.stop()

# A day after watering with no newer reading, the estimate is too old to advise from
if use_log and pd.Timestamp.now() - done["Time"] > pd.Timedelta(hours=24):
    st.warning("It's been over 24 hours since you irrigated and there is no newer sensor reading. "
               "Upload new data, or measure the soil and enter the moisture above.")
    if not st.checkbox("The moisture above is a reading I just took", key=f"confirm_{crop}_{done['Time']}"):
        st.stop()

curve = None
if use_model:
    missing = [n for n in ("lstm_model.keras", "sarima_model.pkl") if not (HERE / n).exists()]
    if missing or df is None or len(df) < HISTORY:
        st.error("The forecast needs both model files and at least 7 days of hourly data.")
        st.stop()
    if "Crop_Wheat" not in load_models()[1]["mean"].index:
        st.error("These model files are from the older notebook. Run claude_1.ipynb and copy the new ones here.")
        st.stop()
    window = df.iloc[-HISTORY:]
    if not (window["Time"].diff().dropna() == pd.Timedelta(hours=1)).all():
        st.error("The last 7 days of data have gaps or repeated hours.")
        st.stop()
    when = window["Time"].iloc[-1]
    if (pd.Timestamp.now(tz=when.tz) - when).days > 0:
        st.warning(f"The forecast data ends on {when:%d %b %Y}. Upload current readings before using it.")
    # apply the predicted change to the moisture entered above
    values = now + forecast(window, crop) - window["Soil_Moisture"].iloc[-1]
    curve = np.interp(np.arange(25), [0] + HORIZONS[:3], [now] + list(values[:3]))

level = None
if now < trigger:
    st.error("## Irrigate now")
    level = now
elif curve is not None and (curve < trigger).any():
    st.warning(f"## Irrigate in about {np.argmax(curve < trigger)} hours")
    level = trigger
elif min(now, now if curve is None else curve.min()) < trigger + 1:
    st.warning("## Check the field soon\nMoisture is close to the trigger.")
else:
    st.success("## No irrigation needed" + (" for 24 hours" if use_model else " now"))

depth = 0.0 if level is None else (target - level) / 100 * root / (0.75 if method == "Sprinkler" else 0.9)
litres = depth * area  # 1 mm over 1 m² is 1 litre

x, y, z = st.columns(3)
x.metric("Water depth", f"{depth:.1f} mm")
y.metric("Water needed", f"{litres:,.0f} litres")
z.metric("Pump time", f"{litres / pump:.0f} min" if pump > 0 else "Set pump flow")

if depth > 0:
    efficiency = 0.75 if method == "Sprinkler" else 0.9
    after = min(target, now + depth * efficiency / root * 100)
    st.button("Irrigation done", type="primary", on_click=record_irrigation,
              args=(crop, now, after, depth, litres),
              help="Tap after you have applied the amount shown above.")

if curve is not None:
    st.subheader("Next 24 hours")
    st.line_chart(pd.DataFrame({"Hours from now": np.arange(25), "Forecast": curve,
                                "Trigger": trigger}),
                  x="Hours from now", y=["Forecast", "Trigger"], y_label="Soil moisture (%)")

if not mine.empty:
    with st.expander("Irrigation history"):
        st.dataframe(mine.iloc[::-1], hide_index=True)

st.caption("Rain is not included, so check the weather before irrigating.")
