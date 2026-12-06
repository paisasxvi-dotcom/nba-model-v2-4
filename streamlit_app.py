import streamlit as st
import pandas as pd
import joblib
import requests
import base64
import json
from datetime import date
from pathlib import Path

st.set_page_config(page_title="NBA Model v2.4", page_icon="🏀", layout="centered")

st.title("🏀 NBA Model v2.4")
st.caption("FanDuel spread projections · Market-only model")
st.info("PAPER TESTING ONLY — no real-money recommendations.")

GITHUB_REPO = "paisasxvi-dotcom/nba-model-v2-4"
GITHUB_LEDGER_PATH = "data/nba_v2_4_paper_ledger.json"

def github_headers(token):
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28"
    }

def load_permanent_ledger(token):
    url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{GITHUB_LEDGER_PATH}"
    response = requests.get(url, headers=github_headers(token), timeout=20)
    if response.status_code == 404:
        return []
    response.raise_for_status()
    payload = response.json()
    raw = base64.b64decode(payload["content"]).decode("utf-8")
    return json.loads(raw)

def save_permanent_ledger(token, records):
    url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{GITHUB_LEDGER_PATH}"
    current = requests.get(url, headers=github_headers(token), timeout=20)
    sha = None
    if current.status_code == 200:
        sha = current.json()["sha"]
    elif current.status_code != 404:
        current.raise_for_status()
    body = {
        "message": "Update NBA v2.4 paper ledger",
        "content": base64.b64encode(
            json.dumps(records, indent=2).encode("utf-8")
        ).decode("ascii"),
        "branch": "main"
    }
    if sha:
        body["sha"] = sha
    response = requests.put(url, headers=github_headers(token), json=body, timeout=20)
    response.raise_for_status()
    return True

try:
    github_token = st.secrets["GITHUB_TOKEN"]
except Exception:
    github_token = ""

if "paper_ledger" not in st.session_state:
    st.session_state.paper_ledger = []
    if github_token:
        try:
            st.session_state.paper_ledger = load_permanent_ledger(github_token)
        except Exception as exc:
            st.warning(f"Could not load permanent paper records from GitHub: {exc}")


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

@st.cache_data(ttl=120)
def fetch_fanduel_spreads(api_key: str):
    url = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"
    response = requests.get(
        url,
        params={
            "apiKey": api_key,
            "regions": "us",
            "markets": "spreads",
            "bookmakers": "fanduel",
            "oddsFormat": "american",
            "dateFormat": "iso",
        },
        timeout=20,
    )
    response.raise_for_status()
    return response.json()

def find_fanduel_home_spread(odds_events, home_team, away_team):
    norm = lambda value: " ".join(str(value).lower().replace(".", "").split())
    for event in odds_events:
        if norm(event.get("home_team")) != norm(home_team):
            continue
        if norm(event.get("away_team")) != norm(away_team):
            continue
        bookmaker = next(
            (b for b in event.get("bookmakers", []) if b.get("key") == "fanduel"),
            None
        )
        if not bookmaker:
            continue
        market = next(
            (m for m in bookmaker.get("markets", []) if m.get("key") == "spreads"),
            None
        )
        if not market:
            continue
        outcome = next(
            (o for o in market.get("outcomes", []) if norm(o.get("name")) == norm(home_team)),
            None
        )
        if outcome and outcome.get("point") is not None:
            return float(outcome["point"]), bookmaker.get("last_update")
    return None, None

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

selected_label = st.selectbox("Select a matchup", [game["label"] for game in schedule])
selected_game = next(game for game in schedule if game["label"] == selected_label)

st.subheader("2. FanDuel HOME spread")
try:
    api_key = st.secrets["ODDS_API_KEY"]
except Exception:
    api_key = ""
live_spread = None
odds_updated = None

if api_key:
    try:
        odds_events = fetch_fanduel_spreads(api_key)
        live_spread, odds_updated = find_fanduel_home_spread(
            odds_events, selected_game["home"], selected_game["away"]
        )
    except requests.RequestException as exc:
        st.warning(f"FanDuel odds feed is temporarily unavailable: {exc}")
    except (ValueError, KeyError) as exc:
        st.warning(f"FanDuel odds response could not be read: {exc}")

if live_spread is not None:
    st.success(f"FanDuel spread retrieved: HOME {live_spread:+.1f}")
    if odds_updated:
        st.caption(f"Bookmaker last updated: {odds_updated}")
    home_spread = live_spread
    use_manual = st.checkbox("Override with a manually entered FanDuel line")
    if use_manual:
        home_spread = st.number_input(
            "Manual FanDuel HOME spread",
            value=float(live_spread),
            step=0.5,
            format="%.1f"
        )
else:
    if not api_key:
        st.warning("Automatic FanDuel lines are ready to connect, but an Odds API key has not been added to Streamlit Secrets yet.")
    else:
        st.warning("No matching FanDuel spread was returned for this game. Enter the line manually if you have verified it in FanDuel.")
    home_spread = st.number_input(
        "Manually verified FanDuel HOME spread",
        value=0.0,
        step=0.5,
        format="%.1f"
    )

if st.button("PROJECT GAME", type="primary", use_container_width=True):
    try:
        inputs = pd.DataFrame({"home_spread": [float(home_spread)]})
        prediction = float(model.predict(inputs)[0])
        if prediction >= 4.0:
            decision = "HOME"
            st.success("PAPER QUALIFIER: HOME")
        elif prediction <= -4.0:
            decision = "AWAY"
            st.success("PAPER QUALIFIER: AWAY")
        else:
            decision = "NO BET"
            st.warning("NO BET — below the 4.0-point threshold")
        st.subheader(selected_game["label"])
        st.metric("Projected ATS Margin", f"{prediction:+.2f} points")
        record = {
            "game_date": selected_date.isoformat(),
            "matchup": selected_game["label"],
            "home_team": selected_game["home"],
            "away_team": selected_game["away"],
            "fanduel_home_spread": float(home_spread),
            "projected_ats_margin": round(prediction, 4),
            "decision": decision,
            "model": "NBA v2.4 market-only"
        }
        key = (record["game_date"], record["matchup"])
        st.session_state.paper_ledger = [
            row for row in st.session_state.paper_ledger
            if (row["game_date"], row["matchup"]) != key
        ]
        st.session_state.paper_ledger.append(record)
        if github_token:
            try:
                save_permanent_ledger(github_token, st.session_state.paper_ledger)
                st.success("Projection saved permanently to GitHub paper records.")
            except Exception as exc:
                st.error(f"Projection is in this session, but permanent GitHub save failed: {exc}")
        else:
            st.warning("Projection saved only for this session. Add GITHUB_TOKEN to Streamlit Secrets for permanent storage.")
    except Exception as exc:
        st.error(f"Projection failed: {exc}")

st.subheader("3. Paper ledger")
if st.session_state.paper_ledger:
    ledger_df = pd.DataFrame(st.session_state.paper_ledger)
    st.dataframe(ledger_df, use_container_width=True, hide_index=True)
    st.download_button(
        "DOWNLOAD PAPER LEDGER (CSV)",
        data=ledger_df.to_csv(index=False).encode("utf-8"),
        file_name="nba_v2_4_paper_ledger.csv",
        mime="text/csv",
        use_container_width=True
    )
    st.caption("Permanent GitHub storage is active." if github_token else "Download the CSV to preserve a copy; permanent GitHub storage is not connected yet.")
else:
    st.caption("No projections saved in this app session yet.")

st.caption("NBA v2.4 market-only · 4.0-point paper threshold · Market-aware model not connected.")
