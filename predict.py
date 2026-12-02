
import lightgbm
from pandas.core.frame import DataFrame
import lightgbm as lgbm
import catboost
import pandas as pd
import numpy
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import KFold

# apparrently the best depth is NOT 6 :(
print("hello from HourQC!")

fullData: DataFrame = pd.read_csv("train.csv")
realTestData: DataFrame = pd.read_csv("test.csv")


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
testData = realTestData.copy()
print("Converting Bools...")
for column in ["is_multiplayer", "mentions_ai_api", "is_clone_or_tutorial", "is_mobile_responsive", "has_custom_domain", "url_is_live", "has_docs_folder", "has_license", "readme_has_install_instructions", "has_custom_art", "has_database", "has_backend", "has_dockerfile", "has_ci_config", "has_tests"]:
    fullData[column] = fullData[column].fillna(False).astype(int)
    testData[column] = testData[column].fillna(False).astype(int)
 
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
            encoded.append(stringKeys[column].index(colSlotData))
            colSlotNum += 1
        fullData[column] = pd.Series(encoded, index=fullData.index, dtype="int64")
for column in ["author_prior_projects", "author_account_age_years", "num_releases", "project_category", "hosting_type", "uses_game_engine", "framework", "primary_language","commit_cadence"]:
    if column in cols:
        encoded: list[int] = []
        for colSlotData in testData[column]:
            if not colSlotData in stringKeys[column]:
                encoded.append(-1)
            else:
                encoded.append(stringKeys[column].index(colSlotData))
        testData[column] = pd.Series(encoded, index=testData.index, dtype="int64")


testData = testData[cols].fillna(0)

x = fullData[cols].fillna(0)
y = fullData["hours_spent"].fillna(0)

y_log = numpy.log1p(y)

print("training ze model...")

def to_hours(log_preds):
  return numpy.clip(numpy.expm1(numpy.clip(log_preds, 0, None)), 0, 150)

def getModels(seed: int = 67):
    return {
        "lgbm": lightgbm.LGBMRegressor(
            verbosity=-1,
            n_estimators= 275, 
            learning_rate=0.03, 
            max_depth=9, 
            random_state=seed, 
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
        ),
        "catb": catboost.CatBoostRegressor(
            iterations = 400,
            learning_rate = 0.08,
            depth = 5,
            random_seed = seed,
            loss_function = "RMSE",
            verbose = 0,
            l2_leaf_reg = 3.0,
        )
    }

weights: dict[str, float] = {
    "lgbm": 0.4,
    "hgbr": 0.3,
    "catb": 0.3
}

kf = KFold(n_splits=5, shuffle=True, random_state=67)
oof: dict[str, numpy.ndarray] = {key: numpy.zeros(len(x)) for key in weights}

test_preds_log = {
    key: numpy.zeros(len(testData)) for key in weights
}

for fold, (train_idx, val_idx) in enumerate(kf.split(x), start=1):
    x_train, y_train = x.iloc[train_idx], y_log.iloc[train_idx]
    x_val = x.iloc[val_idx]
    for key, model in getModels(seed=67+fold).items():
        if weights[key] == 0:
            continue
        model.fit(x_train, y_train)
        oof[key][val_idx] = model.predict(x_val)
        test_preds_log[key] += model.predict(testData) / kf.n_splits


print("running ze model...")

for key in weights:
  print(f"{key} Score: {root_mean_squared_log_error(y, to_hours(oof[key]))}")

blended_oof = sum(weights[key] * oof[key] for key in weights)
print(f"Blended Score: {root_mean_squared_log_error(y, to_hours(blended_oof)):.5f}     :3")

blended_test_log = sum(
    weights[key] * test_preds_log[key] for key in weights if weights[key] > 0
)
testGuesses = to_hours(blended_test_log)

output = pd.DataFrame({
    "project_id": realTestData["project_id"],
    "hours_spent": testGuesses,
})

output.to_csv("predictions.csv", index=False)