
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Utility
# -----------------------------
def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)

def save_show(fig, filepath: str):
    fig.tight_layout()
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.show()

def read_csv_safe(filename: str) -> pd.DataFrame:
    if not os.path.exists(filename):
        print(f"[ERROR] File not found: {filename}")
        print("Place 'matches.csv' and 'deliveries.csv' in the same folder as this script.")
        sys.exit(1)
    return pd.read_csv(filename)

# -----------------------------
# Load Data
# -----------------------------
OUTDIR = "output_charts"
ensure_dir(OUTDIR)

matches = read_csv_safe("matches.csv")
deliveries = read_csv_safe("deliveries.csv")

# Basic cleaning & types
if "date" in matches.columns:
    try:
        matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
    except Exception:
        pass

# Normalize team names (strip spaces)
for col in ["team1", "team2", "toss_winner", "winner"]:
    if col in matches.columns:
        matches[col] = matches[col].astype(str).str.strip()

for col in ["batting_team", "bowling_team"]:
    if col in deliveries.columns:
        deliveries[col] = deliveries[col].astype(str).str.strip()

# Join season into deliveries
if "match_id" in deliveries.columns and "id" in matches.columns:
    deliveries = deliveries.merge(matches[["id", "season", "venue", "city", "winner"]]
                                  .rename(columns={"id": "match_id"}),
                                  on="match_id", how="left")

print("[INFO] Data loaded.")
print(f"Matches: {matches.shape}, Deliveries: {deliveries.shape}")

# -----------------------------
# Helper computations
# -----------------------------
# Safe value_counts for top N
def topn(series: pd.Series, n=10):
    return series.value_counts().dropna().head(n)

# Aggregate batter runs and balls
def batter_agg(df: pd.DataFrame):
    balls = df.groupby("batsman")["ball"].count() if "ball" in df.columns else df.groupby("batsman")["over"].count()
    runs = df.groupby("batsman")["batsman_runs"].sum()
    fours = (df["batsman_runs"] == 4).groupby(df["batsman"]).sum()
    sixes = (df["batsman_runs"] == 6).groupby(df["batsman"]).sum()
    out = pd.DataFrame({"runs": runs, "balls": balls, "fours": fours, "sixes": sixes}).fillna(0)
    out["strike_rate"] = np.where(out["balls"] > 0, out["runs"] / out["balls"] * 100.0, np.nan)
    return out.sort_values("runs", ascending=False)

# Aggregate bowler wickets & economy
def bowler_agg(df: pd.DataFrame):
    # legal deliveries for economy (exclude wides and no-balls from balls count)
    legal = df[(df["wide_runs"] == 0) & (df["noball_runs"] == 0)]
    balls = legal.groupby("bowler")["ball"].count()
    runs_conceded = df.groupby("bowler")["total_runs"].sum()
    # wickets (exclude run-outs; common practice)
    wicket_mask = df["dismissal_kind"].isin(["bowled", "caught", "lbw", "stumped", "caught and bowled", "hit wicket"])
    wickets = df[wicket_mask].groupby("bowler")["player_dismissed"].count()
    out = pd.DataFrame({
        "balls": balls,
        "runs_conceded": runs_conceded,
        "wickets": wickets
    }).fillna(0)
    out["overs"] = out["balls"] / 6.0
    out["economy"] = np.where(out["overs"] > 0, out["runs_conceded"] / out["overs"], np.nan)
    return out.sort_values(["wickets", "economy"], ascending=[False, True])

# -----------------------------
# CHART 1: Matches per season
# -----------------------------
fig1 = plt.figure(figsize=(10, 5))
counts = matches["season"].value_counts().sort_index()
counts.plot(kind="bar")
plt.title("Matches per Season")
plt.xlabel("Season")
plt.ylabel("Matches")
save_show(fig1, os.path.join(OUTDIR, "01_matches_per_season.png"))

# -----------------------------
# CHART 2: Most successful teams (wins)
# -----------------------------
fig2 = plt.figure(figsize=(10, 6))
wins = matches["winner"].dropna()
wins.value_counts().plot(kind="barh")
plt.title("Most Successful Teams (Total Wins)")
plt.xlabel("Wins")
plt.ylabel("Team")
save_show(fig2, os.path.join(OUTDIR, "02_team_wins.png"))

# -----------------------------
# CHART 3: Player of the Match - Top 10
# -----------------------------
fig3 = plt.figure(figsize=(10, 6))
pom = topn(matches["player_of_match"].dropna(), 10)[::-1]
pom.plot(kind="barh")
plt.title("Top 10 Player of the Match Awardees")
plt.xlabel("Awards")
plt.ylabel("Player")
save_show(fig3, os.path.join(OUTDIR, "03_pom_top10.png"))

# -----------------------------
# CHART 4: Toss decision distribution
# -----------------------------
fig4 = plt.figure(figsize=(7, 7))
td = matches["toss_decision"].dropna().value_counts()
td.plot(kind="pie", autopct="%1.1f%%")
plt.title("Toss Decision Distribution")
plt.ylabel("")
save_show(fig4, os.path.join(OUTDIR, "04_toss_decision_pie.png"))

# -----------------------------
# CHART 5: Toss winner also wins match
# -----------------------------
fig5 = plt.figure(figsize=(6, 5))
toss_match_win = (matches["toss_winner"] == matches["winner"]).value_counts()
toss_match_win.index = ["Yes", "No"]
toss_match_win.plot(kind="bar")
plt.title("Does Toss Winner Also Win the Match?")
plt.xlabel("Outcome")
plt.ylabel("Count")
save_show(fig5, os.path.join(OUTDIR, "05_toss_win_vs_match_win.png"))

# -----------------------------
# Prepare batter and bowler aggregates
# -----------------------------
batters = batter_agg(deliveries)
bowlers = bowler_agg(deliveries)

# -----------------------------
# CHART 6: Top 10 run scorers
# -----------------------------
fig6 = plt.figure(figsize=(10, 6))
batters.head(10)["runs"][::-1].plot(kind="barh")
plt.title("Top 10 Run Scorers")
plt.xlabel("Runs")
plt.ylabel("Batsman")
save_show(fig6, os.path.join(OUTDIR, "06_top_run_scorers.png"))

# -----------------------------
# CHART 7: Top 10 strike rates (min 500 balls)
# -----------------------------
fig7 = plt.figure(figsize=(10, 6))
sr = batters[batters["balls"] >= 500].sort_values("strike_rate", ascending=False).head(10)
sr["strike_rate"][::-1].plot(kind="barh")
plt.title("Top 10 Strike Rates (min 500 balls)")
plt.xlabel("Strike Rate")
plt.ylabel("Batsman")
save_show(fig7, os.path.join(OUTDIR, "07_top_strike_rates.png"))

# -----------------------------
# CHART 8: Top 10 wicket takers
# -----------------------------
fig8 = plt.figure(figsize=(10, 6))
bowlers.head(10)["wickets"][::-1].plot(kind="barh")
plt.title("Top 10 Wicket Takers")
plt.xlabel("Wickets")
plt.ylabel("Bowler")
save_show(fig8, os.path.join(OUTDIR, "08_top_wicket_takers.png"))

# -----------------------------
# CHART 9: Best economy rates (min 200 overs = 1200 balls)
# -----------------------------
fig9 = plt.figure(figsize=(10, 6))
economy = bowlers[bowlers["balls"] >= 1200].sort_values("economy", ascending=True).head(10)
economy["economy"][::-1].plot(kind="barh")
plt.title("Best Economy Rates (min 200 overs)")
plt.xlabel("Economy")
plt.ylabel("Bowler")
save_show(fig9, os.path.join(OUTDIR, "09_best_economy.png"))

# -----------------------------
# CHART 10: Fours by batsmen - Top 10
# -----------------------------
fig10 = plt.figure(figsize=(10, 6))
batters.sort_values("fours", ascending=False).head(10)["fours"][::-1].plot(kind="barh")
plt.title("Most Fours (Top 10 Batsmen)")
plt.xlabel("Fours")
plt.ylabel("Batsman")
save_show(fig10, os.path.join(OUTDIR, "10_most_fours_batsmen.png"))

# -----------------------------
# CHART 11: Sixes by batsmen - Top 10
# -----------------------------
fig11 = plt.figure(figsize=(10, 6))
batters.sort_values("sixes", ascending=False).head(10)["sixes"][::-1].plot(kind="barh")
plt.title("Most Sixes (Top 10 Batsmen)")
plt.xlabel("Sixes")
plt.ylabel("Batsman")
save_show(fig11, os.path.join(OUTDIR, "11_most_sixes_batsmen.png"))

# -----------------------------
# CHART 12: Dismissal kinds distribution
# -----------------------------
fig12 = plt.figure(figsize=(10, 5))
dismissals = deliveries["dismissal_kind"].dropna().replace("", np.nan).dropna()
dismissals.value_counts().plot(kind="bar")
plt.title("Dismissal Kinds Distribution")
plt.xlabel("Dismissal Kind")
plt.ylabel("Count")
plt.xticks(rotation=45, ha="right")
save_show(fig12, os.path.join(OUTDIR, "12_dismissal_kinds.png"))

# -----------------------------
# CHART 13: Matches by city (Top 10)
# -----------------------------
fig13 = plt.figure(figsize=(10, 6))
city_counts = matches["city"].dropna().value_counts().head(10)[::-1]
city_counts.plot(kind="barh")
plt.title("Matches by City (Top 10)")
plt.xlabel("Matches")
plt.ylabel("City")
save_show(fig13, os.path.join(OUTDIR, "13_matches_by_city_top10.png"))

# -----------------------------
# CHART 14: Lucky stadium for most successful team
# -----------------------------
most_successful_team = wins.value_counts().index[0] if len(wins.value_counts()) else None
if most_successful_team:
    fig14 = plt.figure(figsize=(10, 6))
    venues = matches[matches["winner"] == most_successful_team]["venue"].value_counts().head(10)[::-1]
    venues.plot(kind="barh")
    plt.title(f"Lucky Venues for {most_successful_team} (Top 10 by Wins)")
    plt.xlabel("Wins at Venue")
    plt.ylabel("Venue")
    save_show(fig14, os.path.join(OUTDIR, "14_lucky_venues_top_team.png"))
else:
    print("[WARN] Could not determine most successful team for Chart 14.")

# -----------------------------
# CHART 15: Over-wise average run rate (both innings combined)
# -----------------------------
fig15 = plt.figure(figsize=(10, 6))
if "over" in deliveries.columns and "total_runs" in deliveries.columns:
    rr = deliveries.groupby("over")["total_runs"].mean()
    rr.plot(kind="line", marker="o")
    plt.title("Average Runs per Over")
    plt.xlabel("Over")
    plt.ylabel("Average Runs")
    save_show(fig15, os.path.join(OUTDIR, "15_avg_runs_per_over.png"))
else:
    print("[WARN] Missing 'over' or 'total_runs' for Chart 15.")

# -----------------------------
# Quick console summaries
# -----------------------------
print("\n===== QUICK SUMMARIES =====")
print("Top 5 Teams by Wins:\n", wins.value_counts().head(5))
print("\nTop 5 Players by Player of the Match:\n", topn(matches["player_of_match"].dropna(), 5))
print("\nTop 5 Run Scorers:\n", batters.head(5)[["runs", "balls", "strike_rate"]])
print("\nTop 5 Wicket Takers:\n", bowlers.head(5)[["wickets", "economy"]])
print("\nToss win => Match win ratio:\n", (matches["toss_winner"] == matches["winner"]).mean())
print("\nCharts saved to:", os.path.abspath(OUTDIR))
