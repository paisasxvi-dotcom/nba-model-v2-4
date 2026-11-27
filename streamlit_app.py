
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="NBA Model v2.4", page_icon="🏀")

st.title("🏀 NBA Model v2.4")
st.write("FanDuel spread projections")

model_path = Path("nba_v2.4_market_only.joblib")

if not model_path.exists():
    model_path = Path("models/nba_v2.4_market_only.joblib")

if not model_path.exists():
    st.error("NBA model file not found.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(model_path)

model = load_model()

st.success("NBA model loaded!")

st.subheader("Game information")

game = st.text_input("Matchup (example: Lakers @ Celtics)")

home_spread = st.number_input(
    "FanDuel HOME spread",
    value=0.0,
    step=0.5,
    format="%.1f"
)

if st.button("PROJECT GAME"):
    if not game.strip():
        st.warning("Enter the matchup first.")
    else:
        games = pd.DataFrame({"home_spread": [home_spread]})
        prediction = float(model.predict(games)[0])

        st.subheader(game)
        st.metric("Projected ATS Margin", f"{prediction:+.2f}")

        if prediction >= 4.0:
            st.success("QUALIFYING PICK: HOME")
        elif prediction <= -4.0:
            st.success("QUALIFYING PICK: AWAY")
        else:
            st.warning("NO BET — below 4-point threshold")

st.caption("NBA Model v2.4 | 4.0-point qualifying threshold")
