from pandas.core.frame import DataFrame
from scipy.stats import false_discovery_control
import pandas as pd
import numpy
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import train_test_split

# apparrently the best depth is NOT 6 :(
print("hello from HourQC!")

fullData: DataFrame = pd.read_csv("train.csv")
testData: DataFrame = pd.read_csv("test.csv")


cols: list[str] = [
    "num_commits", 
    "active_commit_days", 
    "project_span_days", 
    "pct_commits_weekend", 
    "pct_commits_late_night", 
    # "commit_cadence" is a string :(
    "lines_added_total", 
    "lines_deleted_total", 
    "churn_ratio",  
    "median_lines_per_commit", 
    "max_lines_in_one_commit", 
    "pct_code_in_first_commit", 
    "num_commit_authors", 
    "avg_commit_msg_length", 
    "pct_generic_commit_msgs", 
    "num_branches", 
    "num_merge_commits", 
    "lines_of_code", 
    "num_source_files", 
    "num_directories",
    "max_dir_depth",
    "num_languages",
    # "primary_language", is a string :(
    "pct_primary_language",
    "num_dependencies",
    # "framework", is a string too D:
    # "uses_game_engine", is a string :(
    "has_tests", 
    "num_test_files",
    "has_ci_config", 
    "has_dockerfile", 
    "has_backend",
    "has_database", 
    "avg_file_length",
    "comment_line_ratio",
    "num_image_files",
    "num_audio_files",
    "num_3d_model_files",
    "num_font_files",
    "asset_size_mb",
    "has_custom_art",
    "readme_word_count",
    "readme_num_headings",
    "readme_num_images",
    "readme_num_code_blocks",
    "readme_has_install_instructions",
    "has_license",
    "has_docs_folder",
    "url_is_live",
    # "hosting_type", is a stringy :(
    "page_weight_kb", 
    "num_js_files_loaded",
    "num_internal_pages",
    "is_mobile_responsive",
    "has_custom_domain",
    "load_time_ms",
    "description_word_count",
    # "project_category",is a string :(
    "is_multiplayer",
    "mentions_ai_api",
    "is_clone_or_tutorial",
    "stars",
    "forks",
    "num_issues",
    "num_pull_requests",
    #"num_releases", is a string :(
    "is_forked_from_template",
    # "author_prior_projects" is a string :(
    # "author_account_age_years" stringy :(
]

print("Converting Bools...")

for column in ["is_multiplayer", "mentions_ai_api", "is_clone_or_tutorial", "is_mobile_responsive", "has_custom_domain", "url_is_live", "has_docs_folder", "has_license", "readme_has_install_instructions", "has_custom_art", "has_database", "has_backend", "has_dockerfile", "has_ci_config", "has_tests"]:
    fullData[column] = fullData[column].fillna(False).astype(int)

for column in ["is_multiplayer", "mentions_ai_api", "is_clone_or_tutorial", "is_mobile_responsive", "has_custom_domain", "url_is_live", "has_docs_folder", "has_license", "readme_has_install_instructions", "has_custom_art", "has_database", "has_backend", "has_dockerfile", "has_ci_config", "has_tests"]:
    testData[column] = testData[column].fillna(False).astype(int)

testData = testData[cols].fillna(0)

x: DataFrame = fullData[cols].fillna(0)
y = fullData["hours_spent"].fillna(0)

X_train, X_val, y_train, y_val = train_test_split(
    x, y, test_size=0.1, random_state=67
)

print("running ze model...")

model = RandomForestRegressor(n_estimators= 100, max_depth=10, random_state=67, min_samples_leaf=15, max_features=0.8, n_jobs=1)
model.fit(X_train, y_train)


guesses = model.predict(X_val)
score: float = root_mean_squared_log_error(y_val, guesses)
print("testScore:", root_mean_squared_log_error(y_val, guesses))

testGuesses = numpy.clip(model.predict(testData), 0, 150)


output = pd.DataFrame({
    "project_id": testData["project_id"],
    "hours_spent": guesses,
})

output.to_csv("predictions.csv", index=False)
