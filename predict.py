import pandas as pd

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import train_test_split

fullData = pd.read_csv("train.csv")
trainData = fullData.drop(['log_hours', 'hours_bucket'], axis = 1)

# testData = pd.read_csv("test.csv")
cols = ["num_commits", "active_commit_days", "project_span_days", "pct_commits_weekend", "pct_commits_late_night", "lines_added_total", "lines_deleted_total", "churn_ratio", "readme_word_count", "median_lines_per_commit", "max_lines_in_one_commit", "pct_code_in_first_commit", "num_commit_authors", "avg_commit_msg_length", "pct_generic_commit_msgs", "num_branches", "num_merge_commits", "lines_of_code", "num_source_files", "comment_line_ratio"]
x = fullData[cols].fillna(0)
y = fullData["hours_spent"].fillna(0)


bestScore = 1
bestDepth = 2

i = 1
while i < 30:
    i += 1
    X_train, X_val, y_train, y_val = train_test_split(x, y, test_size=0.2, random_state=67)
    model = DecisionTreeRegressor(max_depth=i, random_state=67, min_samples_leaf=10)
    model.fit(X_train, y_train)
    guesses = model.predict(X_val)
    score = root_mean_squared_log_error(y_val, guesses)
    if bestScore > score:
        bestScore = score
        bestDepth = i



print(f"best score: {bestScore}, best depth: {bestDepth}")
