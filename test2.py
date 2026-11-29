#testing with multiple different models all combined via weights (in progress) :3

import pandas as pd
import lightgbm
import numpy
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import train_test_split

fullData = pd.read_csv("train.csv")


cols = [
    "num_commits", 
    "active_commit_days", 
    "project_span_days", 
    "pct_commits_weekend", 
    "pct_commits_late_night", 
    "commit_cadence",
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
    "primary_language",
    "pct_primary_language",
    "num_dependencies",
    "framework",
    "uses_game_engine",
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
    "hosting_type",
    "page_weight_kb", 
    "num_js_files_loaded",
    "num_internal_pages",
    "is_mobile_responsive",
    "has_custom_domain",
    "load_time_ms",
    "description_word_count",
    "project_category",
    "is_multiplayer",
    "mentions_ai_api",
    "is_clone_or_tutorial",
    "stars",
    "forks",
    "num_issues",
    "num_pull_requests",
    "num_releases",
    "is_forked_from_template",
    "author_prior_projects",
    "author_account_age_years"
]

print("Converting Bools...")
for column in ["is_multiplayer", "mentions_ai_api", "is_clone_or_tutorial", "is_mobile_responsive", "has_custom_domain", "url_is_live", "has_docs_folder", "has_license", "readme_has_install_instructions", "has_custom_art", "has_database", "has_backend", "has_dockerfile", "has_ci_config", "has_tests"]:
    fullData[column] = fullData[column].fillna(False).astype(int)
    
stringKeys: dict[str, list[str]] = {}
 
print("Converting Strings...")
for column in ["author_prior_projects", "author_account_age_years", "num_releases", "project_category", "hosting_type", "uses_game_engine", "framework", "primary_language","commit_cadence"]:
    if column in cols:
        colSlotNum = 0
        encoded: list[int] = []
        for colSlotData in fullData[column]:
            if not column in stringKeys:
                stringKeys[column] = []
            if not colSlotData in stringKeys[column]:
                stringKeys[column].append(fullData[column][colSlotNum])
            #fullData.loc[colSlotNum, column] = stringKeys[column].index(fullData[column][colSlotNum])
            colSlotNum += 1
            encoded.append(stringKeys[column].index(colSlotData))
        fullData[column] = pd.Series(encoded, index=fullData.index, dtype="int64")


x = fullData[cols].fillna(0)
y = fullData["hours_spent"].fillna(0)

X_train, X_val, y_train_log, y_val_log, y_train_raw, y_val_raw = train_test_split(
    x, numpy.log1p(y), y, test_size=0.05, random_state=67
)

def getModels(seed: int = 67):
    return {
        "lgbm": lightgbm.LGBMRegressor(
            verbosity=-1,
            n_estimators= 275, 
            learning_rate=0.03, 
            max_depth=9, 
            random_state=67, 
            num_leaves=32, 
            colsample_bytree=0.50,
            subsample=0.85,
            subsample_freq=1,
            min_child_samples=30,
            objective="regression",
            min_split_gain=0.03
        ),
        "hgbr": HistGradientBoostingRegressor(
            max_iter = 200,
            learning_rate = 0.039, 
            max_leaf_nodes = 31,
            max_depth = 8, 
            max_bins = 41,
            random_state = seed, 
            min_samples_leaf = 18, 
            max_features = 0.61, 
            loss = "squared_error"  
        )
    }

weights: dict[str, int] = {
    "lgbm": 0.5,
    "hgbr": 0.5
}

scoreAVGs: dict[str, float] = {
    "lgbm": 0,
    "hgbr": 0
}

mergedScore: dict[int, float] = {
    1: 0,
    2: 0,
    3: 0,
    4: 0,
    5: 0
}
i = 0
while i < 5:
    i += 1
    print("iter ", i)
    for key, model in getModels(i).items():
        model.fit(X_train, y_train_log)
        score: float = root_mean_squared_log_error(y_val_raw, numpy.expm1(numpy.clip(model.predict(X_val), 0, None))) 
        scoreAVGs[key] += score * 0.2
        mergedScore[i] += score * weights[key]
print("LightGBM: ", scoreAVGs["lgbm"])
print("HistGBR: ", scoreAVGs["hgbr"])
print("Merged 1: ", mergedScore[1])
print("Merged 2: ", mergedScore[2])
print("Merged 3: ", mergedScore[3])
print("Merged 4: ", mergedScore[4])
print("Merged 5: ", mergedScore[5])
print("Merged AVG: ", (mergedScore[1] + mergedScore[2] + mergedScore[3] + mergedScore[4] + mergedScore[5]) / 5)