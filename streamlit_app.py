import streamlit as st
import pandas as pd
import joblib
import requests
from datetime import date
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
    st.error("Market-only model file not found.")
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
    st.error("Model input check failed: expected exactly one feature, home_spread.")
    st.stop()
st.success("Market-only model loaded and input check passed.")

@st.cache_data(ttl=300)
def fetch_nba_schedule(game_date: date):
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
    response = requests.get(
        url,
        params={"dates": game_date.strftime("%Y%m%d"), "limit": 100},
        timeout=20,
        headers={"User-Agent": "Mozilla/5.0"}
    )
    response.raise_for_status()
    payload = response.json()
    games = []
    for event in payload.get("events", []):
        competitions = event.get("competitions", [])
        if not competitions:
            continue
        competition = competitions[0]
        status = competition.get("status", {}).get("type", {})
        # Only future, not-yet-started games are eligible for projection.
        if status.get("state") != "pre":
            continue
        competitors = competition.get("competitors", [])
        home = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home or not away:
            continue
        home_name = home.get("team", {}).get("displayName", "Home")
        away_name = away.get("team", {}).get("displayName", "Away")
        games.append({
            "label": f"{away_name} at {home_name}",
            "home": home_name,
            "away": away_name,
            "event_id": event.get("id"),
            "start": event.get("date", "")
        })
    return games

st.subheader("1. Upcoming NBA games")
selected_date = st.date_input("Game date", value=date.today())
try:
    schedule = fetch_nba_schedule(selected_date)
except requests.RequestException as exc:
    st.error(f"Could not retrieve the NBA schedule right now: {exc}")
    st.stop()
except (ValueError, KeyError) as exc:
    st.error(f"The schedule response could not be read: {exc}")
    st.stop()

if not schedule:
    st.warning("No not-yet-started NBA games were returned for this date.")
    st.caption("Schedule source: ESPN scoreboard. Schedule refreshes every 5 minutes.")
    st.stop()

labels = [game["label"] for game in schedule]
selected_label = st.selectbox("Select a matchup", labels)
selected_game = next(game for game in schedule if game["label"] == selected_label)

st.subheader("2. FanDuel line")
st.caption("The schedule is automatic. Enter the current FanDuel HOME spread manually; live sportsbook odds are not connected yet.")
home_spread = st.number_input(
    "FanDuel HOME spread",
    value=0.0,
    step=0.5,
    format="%.1f",
    help="Enter the home team's listed spread, including its sign."
)

if st.button("PROJECT GAME", type="primary", use_container_width=True):
    try:
        inputs = pd.DataFrame({"home_spread": [float(home_spread)]})
        prediction = float(model.predict(inputs)[0])
        st.subheader(selected_game["label"])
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
