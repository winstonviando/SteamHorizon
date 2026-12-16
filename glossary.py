"""Plain-language glossary shown at the bottom of every tab."""
import streamlit as st

TERMS = {
    # --- game & data basics
    "ccu": ("CCU (Concurrent Users)",
            "How many people are playing your game at the same time. In this app it is the average for a month."),
    "m": ("M1, M2 ... M6",
          "The average CCU in Month 1, Month 2 ... Month 6 after launch. M1 is the first month, M6 is the sixth."),
    "m6hat": ("Predicted M6 (M6-hat)",
              "The number of players the model guesses your game will have in Month 6."),
    "median": ("Median",
               "The middle value when you line everything up from smallest to biggest. Half of the games are above it, "
               "half are below it."),
    "genre": ("Genre",
              "The type of game, for example Action Roguelike or Casual Sandbox. Each game is compared with games of "
              "the same type."),
    "tier": ("Tier (High / Low volume)",
             "High = the game had at least as many players in Month 1 as the middle (median) game of its genre. "
             "Low = fewer. This stops small games and big hits from being mixed up."),
    "indie": ("Indie game", "A game made by a small, independent team without a big publisher."),
    "csv": ("CSV", "A simple table file you can open in Excel. One row per game, one column per detail."),
    "synthetic": ("Synthetic data",
                  "Made-up practice data created by this app so you can test it. Do not use it for real decisions."),
    "dlc": ("DLC", "Downloadable Content: extra content such as new levels or characters that players can add to a game."),
    "update": ("Update / Patch / Hotfix",
               "An update adds or changes things in the game. A patch is another word for an update. "
               "A hotfix is a quick patch that fixes a serious problem."),
    "posrev": ("Positive review %",
               "The share of Steam reviews that say the game is good. 70% or more is a healthy sign."),
    "drop": ("Drop-off %",
             "How many of your Month 1 players are gone by Month 6. Example: 500 players in Month 1 and 100 in Month 6 "
             "is an 80% drop-off. A negative number means your player count grew."),
    "pctchange": ("Change % (month to month)",
                  "How much the player count moved from one month to the next, in percent. "
                  "Example: 400 to 300 players is -25%."),
    "decel": ("Slowing down / speeding up",
              "If the fall in players gets smaller each month, the decline is slowing down (good). "
              "If it gets bigger, the decline is speeding up (a warning sign)."),
    # --- forecasting
    "horizon": ("Horizon (H1, H2, H3)",
                "How much early data the model may see. H1 = Month 1 only. H2 = Months 1 and 2. "
                "H3 = Months 1, 2 and 3. More months usually means better guesses."),
    "model": ("Model", "A computer method that learns from past games so it can guess numbers for new games."),
    "xgb": ("XGBoost",
            "A model that builds many small decision trees one after another. Each new tree fixes the mistakes of the last."),
    "lgbm": ("LightGBM", "Similar to XGBoost, but built to run faster on large data."),
    "rf": ("Random Forest",
           "A model that builds many decision trees and averages their answers, like asking many people and taking the average."),
    "mlp": ("MLP (Multi-Layer Perceptron)",
            "A simple neural network: layers of connected 'neurons' that learn patterns."),
    "log": ("Log scale",
            "A way to draw numbers that go from very small to very huge. On a log chart, each step along the axis "
            "multiplies the value by 10, so small games are not squashed by big hits. The model also learns from the "
            "log of player counts for the same reason."),
    "mae": ("MAE (Mean Absolute Error)", "On average, how many players the guess is off by. Lower is better."),
    "rmse": ("RMSE (Root Mean Squared Error)", "Like MAE, but big mistakes count extra. Lower is better."),
    "mape": ("MAPE (Mean Absolute Percentage Error)",
             "On average, how far off the guess is in percent. 20% means the guess is usually about 20% away from "
             "the real number. Lower is better."),
    "acc": ("Accuracy %", "100% minus the median percentage error (the typical game's miss). Higher is better. "
            "The median is used because a few tiny games (0-5 players) make plain MAPE explode."),
    "medape": ("Median APE", "The typical game's percentage error. Half the games are closer than this. Lower is better."),
    "wmape": ("wMAPE", "Total error divided by total real players, so big games count more. Lower is better."),
    "logr2": ("Log R2", "How much of the up-and-down in log player counts the model explains. 1.0 is perfect, 0 is no better than guessing the average."),
    "da": ("dA % (accuracy gain)",
           "How many percentage points the accuracy goes up when one more month of data is added "
           "(H2 compared with H1, H3 compared with H2)."),
    "split": ("Test split",
              "Part of the games is hidden from the model while it learns. We test on those hidden games so the score is honest."),
    "seed": ("Random seed", "A number that fixes the 'randomness', so you get the same results every time you run the app."),
    # --- survival
    "survival": ("Survival analysis",
                 "A way to study how long something lasts. Here: how long a game keeps enough players before it counts as inactive."),
    "tau": ("Cutoff (τ, tau)",
            "The minimum number of players a game needs to count as 'alive': 10 players or 5% of its Month 1 players, "
            "whichever is larger."),
    "event": ("Inactive event", "The moment a game's players fall below the cutoff."),
    "censored": ("Right-censored",
                 "A game that never fell below the cutoff in 6 months. We only know it lasted at least 6 months."),
    "surv_t": ("surv_T and surv_event",
               "surv_T = the month when the game first fell below the cutoff (or 6 if it never did). "
               "surv_event = 1 if it fell below the cutoff, 0 if it did not."),
    "st": ("S(t) / survival probability",
           "The chance that the game is still 'alive' (above the cutoff) at month t. 100% = surely alive, 0% = surely inactive."),
    "km": ("Kaplan-Meier (KM)",
           "A simple method that draws the survival curve straight from what really happened to games in your data."),
    "cox": ("Cox PH (Cox Proportional Hazards)",
            "A method that shows which factors (price, reviews, updates ...) make a game more or less likely to become inactive."),
    "hr": ("Hazard Ratio (HR)",
           "Above 1 = raises the risk of becoming inactive. Below 1 = lowers the risk. Example: 1.25 means about 25% higher risk."),
    "pval": ("p-value",
             "How likely a result is just luck. Below 0.05 usually means the effect is real."),
    "ci": ("95% CI (confidence interval)",
           "The range where the true value probably lies. If the range of a hazard ratio includes 1, the factor may "
           "have no real effect."),
    "sd": ("Per +1 SD",
           "SD (standard deviation) is one 'typical step' for that number. 'Per +1 SD' means: compare a game that is "
           "one typical step higher on that number."),
    "cindex": ("C-index",
               "How well the model ranks games from riskiest to safest. 0.5 = guessing, 1.0 = perfect."),
    "rsf": ("RSF (Random Survival Forest)",
            "Like a Random Forest, but for survival: many trees vote on how long a game will last."),
    "ibs": ("IBS (Integrated Brier Score)",
            "The average error of the survival-chance guesses over time. Closer to 0 is better."),
    "tstar": ("Stagnancy horizon (t*)",
              "The first month when the fall in players has slowed so much that the player count looks stable "
              "(fall of less than 5% in a month, or less than 2% of Month 1 players)."),
    "box": ("Boxplot",
            "The box holds the middle half of the games, the line inside is the median, and the lines reaching out show "
            "the usual range. Dots are unusual games."),
    # --- advisor
    "typical": ("Typical for genre", "The median value of games of the same genre in your dataset."),
    "status": ("🟢 Good / 🟡 Watch / 🔴 Risk",
               "A traffic light for each check. Good = fine. Watch = keep an eye on it. Risk = needs action."),
    "priority": ("Priority", "How urgent the advice is: High = act now, Medium = plan it soon, Low = keep an eye on it."),
    "sale": ("Seasonal sale",
             "Big discount events on Steam (for example the Summer or Winter Sale) when many players shop."),
    "liveops": ("Live-ops",
                "The ongoing work after launch: updates, events, patch notes and talking with your players."),
    "roadmap": ("Roadmap", "A public plan that tells players which updates are coming and roughly when."),
    "steamworks": ("Steamworks",
                   "Valve's dashboard where developers see sales, wishlists and player numbers for their game."),
    "panel": ("Game x month panel",
              "A table with one row for every month of every game. It lets us compare a game with itself before and after "
              "a patch or a sale, instead of only comparing different games."),
    "cumeffect": ("Effect after an event",
                  "How much higher (or lower) the player count is, in percent, compared with the same game if the event had "
                  "not happened. 'Same month' counts the event month, '+1 month' the month after, and so on."),
    "pretrend": ("Pre-trend check",
                 "A fairness test. If next month's patch or sale already 'explains' this month's player change, the developer "
                 "is timing events to what players do, and the effect is overstated."),
    "baseline": ("Do nothing",
                 "The forecast if you release no patch and run no sale in the next 3 months. Your plan is compared with this."),
    "range80": ("80% range",
                "The band where the real player count has landed about 8 times out of 10 for games the model had not seen. "
                "A wider band means less certainty."),
    "bump": ("Bump",
             "The short rise in players after a patch or a sale. It fades back to normal within about 3 months."),
    "cadence": ("Update cadence",
                "How regularly a game is patched, for example every month versus once a year."),
    "minplayers": ("Your minimum",
                   "The monthly average player count below which the game is no longer worth running. You set it; the planner "
                   "checks how long each routine stays above it."),
    "devweek": ("Dev-week",
                "One week of development work. You enter how many weeks a patch or a sale costs you, so routines can be compared by effort."),
    "playermonths": ("Player-months",
                     "Players added up over time. 1,000 players for 3 months is 3,000 player-months."),
    "wishlist": ("Wishlist",
                 "Players who saved your game to buy it later. Steam notifies them about updates and sales."),
}

TAB_TERMS = {
    "data": ["ccu", "m", "median", "genre", "tier", "indie", "csv", "synthetic", "dlc", "update", "posrev",
             "drop", "tau", "event", "surv_t", "tstar"],
    "forecast": ["m", "ccu", "m6hat", "horizon", "model", "xgb", "lgbm", "rf", "mlp", "log", "mae", "rmse", "mape",
                 "acc", "da", "split", "seed", "tier"],
    "survival": ["survival", "tau", "event", "censored", "st", "km", "cox", "hr", "pval", "ci", "sd", "cindex",
                 "rsf", "ibs", "tstar", "box", "tier", "genre", "split", "seed"],
    "panel": ["ccu", "panel", "cumeffect", "ci", "pretrend", "update", "sale", "genre", "dlc", "tier"],
    "planner": ["ccu", "baseline", "range80", "medape", "update", "sale", "genre", "pctchange", "split"],
    "sustain": ["ccu", "bump", "cadence", "minplayers", "devweek", "playermonths", "update", "sale", "genre", "ci", "median"],
    "advisor": ["ccu", "m", "m6hat", "drop", "pctchange", "decel", "tier", "typical", "status", "priority", "st",
                "tau", "dlc", "update", "posrev", "sale", "liveops", "roadmap", "steamworks", "wishlist",
                "cox"],
}


def render_glossary(tab: str) -> None:
    """Show the glossary for one tab, in two columns, in simple words."""
    st.divider()
    with st.expander("📖 Glossary: what do these words and abbreviations mean?", expanded=True):
        keys = TAB_TERMS[tab]
        left, right = st.columns(2)
        half = (len(keys) + 1) // 2
        for col, group in ((left, keys[:half]), (right, keys[half:])):
            with col:
                for k in group:
                    term, meaning = TERMS[k]
                    st.markdown(f"**{term}**  \n{meaning}")