import pandas as pd

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import train_test_split

fullData = pd.read_csv("train.csv")
trainData = fullData.drop(['log_hours', 'hours_bucket'], axis = 1)
depth = int(input("depth: >"))
# testData = pd.read_csv("test.csv")
cols = ["num_commits", "active_commit_days", "project_span_days", "pct_commits_weekend", "pct_commits_late_night", "lines_added_total", "lines_deleted_total", "churn_ratio", "lines_of_code", "readme_word_count"]
x = fullData[cols].fillna(0)
y = fullData["hours_spent"].fillna(0)

X_train, X_val, y_train, y_val = train_test_split(
    x, y, test_size=0.2, random_state=42
)
model = DecisionTreeRegressor(max_depth=depth, random_state=42)
model.fit(X_train, y_train)

guesses = model.predict(X_val)
print("Score (lower is better):", root_mean_squared_log_error(y_val, guesses))
