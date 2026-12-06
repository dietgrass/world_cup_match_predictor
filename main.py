import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

results_df = pd.read_csv("results.csv", encoding = "latin-1")
rankings_df = pd.read_csv("fifa_ranking.csv")


results_df["date"] = pd.to_datetime(results_df["date"])
rankings_df["rank_date"] = pd.to_datetime(rankings_df["rank_date"])


results_df = results_df[
    (results_df["tournament"] == "FIFA World Cup") &
    (results_df["date"].dt.year >= 2010) &
    (results_df["date"].dt.year <= 2018)
]

team_name_map = {
    "Cote d'Ivoire": "Côte d'Ivoire",
    "Aotearoa New Zealand": "New Zealand"
}

def get_rank(team, match_date):

    if team in team_name_map:
        team = team_name_map[team]

    team_rankings = rankings_df[rankings_df["country_full"] == team]
    team_rankings = team_rankings[team_rankings["rank_date"] <= match_date]
    
    if team_rankings.empty:
        return None
    
    return team_rankings.iloc[-1]["rank"]

results_df["home_rank"] = results_df.apply(
    lambda row: get_rank(row["home_team"], row["date"]),
    axis=1
)

results_df["away_rank"] = results_df.apply(
    lambda row: get_rank(row["away_team"], row["date"]),
    axis=1
)

def get_result(row):
    if row["home_score"] > row["away_score"]:
        return "Win"
    elif row["home_score"] < row["away_score"]:
        return "Loss"
    else:
        return "Draw"

results_df["result"] = results_df.apply(get_result, axis=1)

X = results_df[
    [
        "home_rank",
        "away_rank"
    ]
]

y = results_df["result"]

encoder = LabelEncoder()

y = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = MinMaxScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


knn = KNeighborsClassifier(
    n_neighbors=5
)

knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n\nKNN Accuracy:", accuracy)

print("\n"+classification_report(
    y_test,
    y_pred,
    target_names=encoder.classes_
))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=encoder.classes_,
    cmap= "Blues"
)

plt.show()


print("Number of matches:", len(results_df))

print(results_df["result"].value_counts())