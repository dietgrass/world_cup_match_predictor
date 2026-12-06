# FIFA World Cup Match Outcome Prediction (KNN)

Predicts the outcome (Win / Loss / Draw) of 2010-2018 FIFA World Cup matches from each team's FIFA ranking, using a K-Nearest Neighbors classifier.

## Results
- 61.5% accuracy on a held-out test set of 39 matches
- Always guessing the most common outcome in the test set (Loss) would score about 46%
- The model never predicts draws, since two ranking values aren't enough to separate them. Adding more features (recent form, goal difference) would be the next step.

## Requirements
Python 3, pandas, scikit-learn, matplotlib

```
python -m pip install pandas scikit-learn matplotlib
```

## Data
Download these and put them in the same folder as `main.py`:

- `results.csv`: https://www.kaggle.com/datasets/aissaouihamda/international-football-matches-1872-present

- `fifa_ranking.csv`: https://www.kaggle.com/datasets/tadhgfitzgerald/fifa-international-soccer-mens-ranking-1993now

## How to run
1. Run `python main.py`
2. Wait about 20 seconds (the first run takes the longest)
3. The output is the KNN accuracy, a classification report, and a confusion matrix pop-up