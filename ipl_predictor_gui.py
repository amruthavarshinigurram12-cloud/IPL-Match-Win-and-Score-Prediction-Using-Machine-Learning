"""
IPL Win + 1st-innings Score Predictor (Tkinter GUI)

Run:  python ipl_predictor_gui.py
Needs ipl_win_model.joblib in the same folder (created by save_model_cell.py).
"""
import os
import tkinter as tk
from tkinter import ttk, messagebox

import joblib
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ipl_win_model.joblib")


# ----------------------------------------------------------------------
# Feature builder: turns the match situation into the exact row the model saw in training
# ----------------------------------------------------------------------
def parse_overs(text):
    """'12.3' -> 12 overs + 3 balls -> 75 legal balls bowled."""
    text = text.strip()
    if "." in text:
        whole_s, ball_s = text.split(".", 1)
        whole, balls = int(whole_s or 0), int(ball_s or 0)
    else:
        whole, balls = int(text), 0
    if not (0 <= balls <= 5):
        raise ValueError("In overs like 12.3, the part after the dot must be 0-5 (balls).")
    total = whole * 6 + balls
    if not (0 <= total <= 120):
        raise ValueError("Overs must be between 0.0 and 20.0.")
    return total


def build_features(art, batting, bowling, venue, innings, score, wickets, balls_bowled,
                   first_total, toss_winner, toss_decision, match_type):
    columns = art["columns"]
    row = pd.DataFrame(0.0, index=[0], columns=columns)

    if innings == 2:
        target_runs, target_overs = first_total + 1, 20
        runs_needed = target_runs - score
        balls_remaining = max(target_overs * 6 - balls_bowled, 0)
        if balls_remaining > 0 and runs_needed > 0:
            rrr = min(runs_needed / (balls_remaining / 6), 36)
        else:
            rrr = 0.0
    else:
        target_runs = target_overs = runs_needed = balls_remaining = 0
        rrr = 0.0

    last = max(balls_bowled - 1, 0)       # position of the last delivery (0-indexed over, ball 1-6)
    numeric = {
        "inning": innings,
        "over": last // 6,
        "ball": last % 6 + 1,
        "batsman_runs": 0, "extra_runs": 0, "total_runs": 0, "is_wicket": 0,
        "target_runs": target_runs, "target_overs": target_overs,
        "current_score": score, "current_wickets": wickets,
        "is_legal": 1, "balls_bowled": balls_bowled,
        "current_run_rate": score / (max(balls_bowled, 1) / 6),
        "runs_needed": runs_needed, "balls_remaining": balls_remaining,
        "required_run_rate": rrr,
        "is_batting_team_toss_winner": int(toss_winner == batting),
        "is_batting_team_team1": 1,
    }
    for k, v in numeric.items():
        if k in row.columns:
            row.at[0, k] = v

    city = art["venue_to_city"].get(venue, "")
    one_hot = {
        "batting_team": batting, "bowling_team": bowling, "venue": venue, "city": city,
        "toss_winner": toss_winner, "toss_decision": toss_decision,
        "team1": batting, "team2": bowling, "match_type": match_type,
    }
    for col, val in one_hot.items():
        key = f"{col}_{val}"
        if key in row.columns:
            row.at[0, key] = 1.0
    return row


def shrunk_mean(values, prior, k=3):
    values = list(values)
    return (sum(values) + k * prior) / (len(values) + k)


def build_reg_features(art, bat, bowl, venue, toss_winner, toss_decision, season):
    """Same features as the notebook's first-innings regression, from the full match history."""
    reg = art["reg"]
    h = reg["hist"]
    prior = sum(h["all_scores"]) / len(h["all_scores"]) if h["all_scores"] else 160.0
    pair = frozenset([bat, bowl])
    vh = h["venue_hist"].get(venue, [])
    wins = h["h2h_winners"].get(pair, [])
    feats = {
        "season_year": season,
        "bat_team_avg": shrunk_mean(h["bat_hist"].get(bat, []), prior),
        "bat_team_last5": shrunk_mean(h["bat_hist"].get(bat, [])[-5:], prior, k=1),
        "opp_conceded_avg": shrunk_mean(h["conceded_hist"].get(bowl, []), prior),
        "venue_avg": shrunk_mean(vh, prior),
        "venue_max": max(vh) if vh else prior,
        "venue_matches": len(vh),
        "h2h_matches": len(wins),
        "h2h_bat_winrate": shrunk_mean([int(w == bat) for w in wins], 0.5),
        "h2h_bat_avg_score": shrunk_mean(h["h2h_score"].get((bat, bowl), []), prior),
        "bat_form_last5": shrunk_mean(h["results_hist"].get(bat, [])[-5:], 0.5, k=1),
        "opp_form_last5": shrunk_mean(h["results_hist"].get(bowl, [])[-5:], 0.5, k=1),
        "bat_team_won_toss": int(toss_winner == bat),
        "toss_decision_field": int(toss_decision == "field"),
    }
    return pd.DataFrame([feats])[reg["feat_cols"]]


# ----------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self, art):
        super().__init__()
        self.art = art
        self.title("IPL Win + Score Predictor")
        self.resizable(False, False)
        self.configure(padx=18, pady=14)

        teams, venues = art["teams"], art["venues"]
        self.v_batting = tk.StringVar(value=teams[0])
        self.v_bowling = tk.StringVar(value=teams[1])
        self.v_venue = tk.StringVar(value=venues[0])
        self.v_toss_winner = tk.StringVar(value=teams[0])
        self.v_toss_dec = tk.StringVar(value="field")
        mt = art["match_types"]
        self.v_mtype = tk.StringVar(value="League" if "League" in mt else mt[0])
        self.v_innings = tk.IntVar(value=2)
        self.v_score = tk.StringVar(value="80")
        self.v_wkts = tk.StringVar(value="3")
        self.v_overs = tk.StringVar(value="10.0")
        self.v_first = tk.StringVar(value="170")
        self.has_reg = "reg" in art
        self.v_season = tk.StringVar(value=str(art["reg"]["last_season"]) if self.has_reg else "")

        ttk.Label(self, text="IPL Predictor", font=("Segoe UI", 16, "bold")).grid(
            row=0, column=0, columnspan=2, pady=(0, 10))

        # ---- shared match set-up ----
        r = 1
        r = self._combo(self, "Batting team (1st innings: team batting first)", self.v_batting, teams, r, self._refresh_toss)
        r = self._combo(self, "Bowling team", self.v_bowling, teams, r, self._refresh_toss)
        r = self._combo(self, "Venue", self.v_venue, venues, r)
        ttk.Label(self, text="Toss winner").grid(row=r, column=0, sticky="w", pady=4)
        self.toss_combo = ttk.Combobox(self, textvariable=self.v_toss_winner, state="readonly",
                                       width=32, values=[self.v_batting.get(), self.v_bowling.get()])
        self.toss_combo.grid(row=r, column=1, pady=4)
        r += 1
        r = self._combo(self, "Toss decision", self.v_toss_dec, ["bat", "field"], r)
        r = self._combo(self, "Match type", self.v_mtype, mt, r)

        tabs = ttk.Notebook(self)
        tabs.grid(row=r, column=0, columnspan=2, pady=(10, 0), sticky="ew")
        self._build_win_tab(tabs)
        if self.has_reg:
            self._build_score_tab(tabs)

        self._toggle_first()
        self._refresh_toss()

    # ---- tab 1: live win prediction ----
    def _build_win_tab(self, tabs):
        t = ttk.Frame(tabs, padding=10)
        tabs.add(t, text="Live win prediction")
        r = 0
        ttk.Label(t, text="Innings").grid(row=r, column=0, sticky="w", pady=4)
        f = ttk.Frame(t)
        f.grid(row=r, column=1, sticky="w")
        ttk.Radiobutton(f, text="1st", variable=self.v_innings, value=1,
                        command=self._toggle_first).pack(side="left", padx=(0, 12))
        ttk.Radiobutton(f, text="2nd (chasing)", variable=self.v_innings, value=2,
                        command=self._toggle_first).pack(side="left")
        r += 1
        r = self._entry(t, "Current score (runs)", self.v_score, r)
        r = self._entry(t, "Wickets fallen (0-10)", self.v_wkts, r)
        r = self._entry(t, "Overs bowled (e.g. 12.3)", self.v_overs, r)
        ttk.Label(t, text="1st innings total").grid(row=r, column=0, sticky="w", pady=4)
        self.first_entry = ttk.Entry(t, textvariable=self.v_first, width=34)
        self.first_entry.grid(row=r, column=1, pady=4)
        r += 1
        ttk.Button(t, text="Predict winner", command=self.predict).grid(
            row=r, column=0, columnspan=2, pady=(10, 6), ipadx=20, ipady=4)
        r += 1
        self.result = ttk.Label(t, text="", font=("Segoe UI", 14, "bold"), foreground="#1a5fb4",
                                wraplength=420, justify="center")
        self.result.grid(row=r, column=0, columnspan=2, pady=(4, 2))
        r += 1
        self.bar = ttk.Progressbar(t, length=380, maximum=100)
        self.bar.grid(row=r, column=0, columnspan=2, pady=4)
        r += 1
        self.detail = ttk.Label(t, text="", justify="center")
        self.detail.grid(row=r, column=0, columnspan=2)
        r += 1
        self.note = ttk.Label(t, text="", foreground="#666666", wraplength=400, justify="center")
        self.note.grid(row=r, column=0, columnspan=2, pady=(6, 0))

    # ---- tab 2: first-innings total (regression) ----
    def _build_score_tab(self, tabs):
        t = ttk.Frame(tabs, padding=10)
        tabs.add(t, text="1st-innings total")
        ttk.Label(t, text="Predicts the total the BATTING team will make in the 1st innings,\n"
                          "before a ball is bowled (uses team, venue, form, head-to-head, toss).",
                  justify="center", foreground="#444444").grid(row=0, column=0, columnspan=2, pady=(0, 6))
        r = self._entry(t, "Season (year)", self.v_season, 1)
        ttk.Button(t, text="Predict 1st-innings total", command=self.predict_score).grid(
            row=r, column=0, columnspan=2, pady=(10, 6), ipadx=20, ipady=4)
        r += 1
        self.score_result = ttk.Label(t, text="", font=("Segoe UI", 14, "bold"), foreground="#1a5fb4")
        self.score_result.grid(row=r, column=0, columnspan=2, pady=(4, 2))
        r += 1
        self.score_note = ttk.Label(t, text="", foreground="#666666", wraplength=400, justify="center")
        self.score_note.grid(row=r, column=0, columnspan=2, pady=(4, 0))

    # ---- small widget helpers ----
    def _combo(self, parent, label, var, values, row, callback=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        cb = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=32)
        cb.grid(row=row, column=1, pady=4)
        if callback:
            cb.bind("<<ComboboxSelected>>", lambda e: callback())
        return row + 1

    def _entry(self, parent, label, var, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(parent, textvariable=var, width=34).grid(row=row, column=1, pady=4)
        return row + 1

    def _toggle_first(self):
        self.first_entry.configure(state="normal" if self.v_innings.get() == 2 else "disabled")

    def _refresh_toss(self):
        pair = [self.v_batting.get(), self.v_bowling.get()]
        self.toss_combo.configure(values=pair)
        if self.v_toss_winner.get() not in pair:
            self.v_toss_winner.set(pair[0])

    def _teams_ok(self):
        batting, bowling = self.v_batting.get(), self.v_bowling.get()
        if batting == bowling:
            raise ValueError("Batting and bowling team must be different.")
        return batting, bowling

    # ---- prediction: first-innings total ----
    def predict_score(self):
        try:
            batting, bowling = self._teams_ok()
            season = int(self.v_season.get())
        except ValueError as e:
            messagebox.showerror("Invalid input", str(e) if "team" in str(e) else "Season must be a year, e.g. 2024.")
            return
        reg = self.art["reg"]
        X = build_reg_features(self.art, batting, bowling, self.v_venue.get(),
                               self.v_toss_winner.get(), self.v_toss_dec.get(), season)
        total = float(reg["model"].predict(X)[0])
        mae = reg["mae"]
        self.score_result.configure(text=f"{batting}: about {total:.0f} runs")
        self.score_note.configure(text=(f"Typical error is about +/-{mae:.0f} runs (model: {reg['name']}), "
                                        f"so expect roughly {total - mae:.0f}-{total + mae:.0f}. "
                                        "T20 totals are hard to predict before the innings starts."))

    # ---- prediction: live win probability ----
    def predict(self):
        try:
            batting, bowling = self._teams_ok()
            innings = self.v_innings.get()
            score = int(self.v_score.get())
            wickets = int(self.v_wkts.get())
            balls = parse_overs(self.v_overs.get())
            if score < 0:
                raise ValueError("Score cannot be negative.")
            if not (0 <= wickets <= 10):
                raise ValueError("Wickets must be between 0 and 10.")
            first_total = int(self.v_first.get()) if innings == 2 else 0
            if innings == 2 and first_total <= 0:
                raise ValueError("Enter the first innings total.")
        except ValueError as e:
            messagebox.showerror("Invalid input", str(e))
            return

        row = build_features(self.art, batting, bowling, self.v_venue.get(), innings, score,
                             wickets, balls, first_total, self.v_toss_winner.get(),
                             self.v_toss_dec.get(), self.v_mtype.get())
        p_bat = float(self.art["model"].predict_proba(row)[0, 1])
        p_bowl = 1 - p_bat
        winner = batting if p_bat >= 0.5 else bowling

        self.result.configure(text=f"Predicted winner: {winner}")
        self.bar["value"] = p_bat * 100
        self.detail.configure(text=f"{batting}: {p_bat*100:.1f}%     |     {bowling}: {p_bowl*100:.1f}%")

        if innings == 2:
            need = first_total + 1 - score
            left = max(120 - balls, 0)
            self.note.configure(text=(f"Chase: needs {max(need, 0)} runs from {left} balls."
                                      if need > 0 else "Target already reached."))
        else:
            self.note.configure(text="1st-innings predictions are less reliable "
                                     "(model accuracy ~62% vs ~78% in the chase).")


def main():
    if not os.path.exists(MODEL_PATH):
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Model not found",
                             "ipl_win_model.joblib not found next to this script.\n"
                             "Run the save cell (save_model_cell.py) at the end of the notebook first.")
        return
    App(joblib.load(MODEL_PATH)).mainloop()


if __name__ == "__main__":
    main()
