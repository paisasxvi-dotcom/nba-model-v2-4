import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="NBA Model v2.4", page_icon="🏀", layout="centered")

st.title("🏀 NBA Model v2.4")
st.caption("FanDuel spread projections · Market-only model")
st.info("PAPER TESTING ONLY — no real-money recommendations.")

MODEL_PATHS = [
    Path("nba_v2.4_market_only.joblib"),
    Path("models/nba_v2.4_market_only.joblib"),
]

model_path = next((path for path in MODEL_PATHS if path.is_file()), None)
if model_path is None:
    st.error("Market-only model file not found. Check the repository model file.")
    st.stop()

@st.cache_resource
def load_model(path_string: str):
    return joblib.load(path_string)

try:
    model = load_model(str(model_path))
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

expected_features = list(getattr(model, "feature_names_in_", []))
if expected_features != ["home_spread"]:
    st.error("Model input check failed. This app requires the v2.4 market-only model with exactly one input: home_spread.")
    st.stop()

st.success("Market-only model loaded and input check passed.")

st.subheader("Game information")
game = st.text_input("Matchup", placeholder="Example: Lakers @ Celtics")
home_spread = st.number_input(
    "FanDuel HOME spread",
    value=0.0,
    step=0.5,
    format="%.1f",
    help="Enter the home team's sportsbook spread, including its sign."
)

if st.button("PROJECT GAME", type="primary", use_container_width=True):
    if not game.strip():
        st.warning("Enter the matchup first.")
    else:
        try:
            inputs = pd.DataFrame({"home_spread": [float(home_spread)]})
            prediction = float(model.predict(inputs)[0])
            st.subheader(game.strip())
            st.metric("Projected ATS Margin", f"{prediction:+.2f} points")
            if prediction >= 4.0:
                st.success("PAPER QUALIFIER: HOME")
            elif prediction <= -4.0:
                st.success("PAPER QUALIFIER: AWAY")
            else:
                st.warning("NO BET — below the 4.0-point threshold")
        except Exception as exc:
            st.error(f"Projection failed: {exc}")

st.caption("NBA v2.4 market-only · 4.0-point paper threshold · Market-aware model not connected.")
