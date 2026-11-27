import pandas as pd
import numpy
from wakepy import keep
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import train_test_split

trainData = {
    "n_estimators": 200,
    "learning_rate": 0.03,
    "max_depth": 7,
    "min_samples_leaf": 20,
    "subsample": 0.69,
    "max_features": 0.7
}
changeRate = {
    "n_estimators": 15,
    "learning_rate": 0.005,
    "max_depth": 1,
    "min_samples_leaf": 1,
    "subsample": 0.01,
    "max_features": 0.01
}
direction = {
    "n_estimators": 0,
    "learning_rate": 0,
    "max_depth": 0,
    "min_samples_leaf": 0,
    "subsample": 0,
    "max_features": 0
}
testStatus = {
    "n_estimators": False,
    "learning_rate": False,
    "max_depth": False,
    "min_samples_leaf": False,
    "subsample": False,
    "max_features": False
}

order: list[str] = [
    "n_estimators",
    "learning_rate",
    "max_depth",
    "subsample",
    "max_features",
    "min_samples_leaf"
]

print("welcome to OptimalFinder for HourQC :3")

print("Converting Bools...")



fullData = pd.read_csv("train.csv")
cols = ["num_commits", 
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

for column in ["is_multiplayer", "mentions_ai_api", "is_clone_or_tutorial", "is_mobile_responsive", "has_custom_domain", "url_is_live", "has_docs_folder", "has_license", "readme_has_install_instructions", "has_custom_art", "has_database", "has_backend", "has_dockerfile", "has_ci_config", "has_tests"]:
    fullData[column] = fullData[column].fillna(False).astype(int)

print("Converting Strings...")

for column in ["author_prior_projects", "author_account_age_years", "num_releases", "project_category", "hosting_type", "uses_game_engine", "framework", "primary_language","commit_cadence"]:
    fullData[column] = fullData[column].astype(str).astype("category").cat.codes

x = fullData[cols].fillna(0)
y = fullData["hours_spent"].fillna(0)

X_train, X_val, y_train_log, y_val_log, y_train_raw, y_val_raw = train_test_split(
    x, numpy.log1p(y), y, test_size=0.1, random_state=67
)

currOrderItem = 0

def evaluate(random_state):
    model = GradientBoostingRegressor(
        n_estimators= trainData["n_estimators"], 
        learning_rate= trainData["learning_rate"], 
        max_depth= trainData["max_depth"], 
        random_state= random_state, 
        min_samples_leaf= trainData["min_samples_leaf"], 
        max_features= trainData["max_features"], 
        subsample= trainData["subsample"],
        loss="squared_error"
    )
    model.fit(X_train, y_train_log)
    guesses = numpy.expm1(numpy.clip(model.predict(X_val), 0, None))
    score = root_mean_squared_log_error(y_val_raw, guesses)
    print(f"scr: {score}, stat: nest{trainData['n_estimators']}, lrnr{trainData['learning_rate']}, maxd{trainData['max_depth']}, msl{trainData['min_samples_leaf']}, mf{trainData['max_features']}, subs{trainData['subsample']}")
    return score

passes = 6

lastScore = 0
bestScore = 1000000000
bestStats = None
with keep.running():
    while True:
        if testStatus[order[currOrderItem]] == False: # this runs on the first iter, then never again.
            print("running the startup block")
            testStatus[order[currOrderItem]] = True
            score1 = evaluate(1) # some different random_states for consistancy
            score2 = evaluate(2) 
            score3 = evaluate(3)
            score4 = evaluate(4)
            score5 = evaluate(67) # my normal random_state
            avgScore = (score1 + score2 + score3 + score4 + score5) / 5
            print("avg: ", avgScore) 
            print("-----------------------------------------------------")
            lastScore = avgScore
            trainData[order[currOrderItem]] += changeRate[order[currOrderItem]]
            score1 = evaluate(1) # some different random_states for consistancy
            score2 = evaluate(2) 
            score3 = evaluate(3)
            score4 = evaluate(4)
            score5 = evaluate(67) # my normal random_state
            avgScore = (score1 + score2 + score3 + score4 + score5) / 5
            print("avg: ", avgScore)
            print("-----------------------------------------------------")
            if lastScore > avgScore:
                direction[order[currOrderItem]] = 1 # good! :3
            else:
                trainData[order[currOrderItem]] = round(trainData[order[currOrderItem]] - changeRate[order[currOrderItem]], 3)
                direction[order[currOrderItem]] = -1 # not good :(
            lastScore = avgScore
            bestScore = avgScore
            bestStats = trainData.copy()
        elif direction[order[currOrderItem]] == 0:
            trainData[order[currOrderItem]] = round(trainData[order[currOrderItem]] + changeRate[order[currOrderItem]], 3)
            score1 = evaluate(1) # some different random_states for consistancy
            score2 = evaluate(2) 
            score3 = evaluate(3)
            score4 = evaluate(4)
            score5 = evaluate(67) # my normal random_state
            avgScore = (score1 + score2 + score3 + score4 + score5) / 5
            print("avg: ", avgScore) 
            print("-----------------------------------------------------")
            if lastScore > avgScore:
                direction[order[currOrderItem]] = 1 # good! :3
            else:
                trainData[order[currOrderItem]] = round(trainData[order[currOrderItem]] - changeRate[order[currOrderItem]], 3)
                direction[order[currOrderItem]] = -1 # not good :(
            if avgScore < bestScore:
                bestScore = avgScore
                bestStats = trainData.copy()
            lastScore = avgScore
        trainData[order[currOrderItem]] = round(trainData[order[currOrderItem]] + (changeRate[order[currOrderItem]] * direction[order[currOrderItem]]), 3)
        score1 = evaluate(1) # some different random_states for consistancy
        score2 = evaluate(2) 
        score3 = evaluate(3)
        score4 = evaluate(4)
        score5 = evaluate(67) # my normal random_state
        avgScore = (score1 + score2 + score3 + score4 + score5) / 5
        print("avg: ", avgScore) 
        print("-----------------------------------------------------")
        if avgScore > lastScore:
            trainData[order[currOrderItem]] = round(trainData[order[currOrderItem]] - (changeRate[order[currOrderItem]] * direction[order[currOrderItem]]), 3)
            direction[order[currOrderItem]] = 0
            testStatus[order[currOrderItem]] = False
            print(f"just finished {order[currOrderItem]}!")
            currOrderItem += 1
            if currOrderItem == len(order):
                passes -= 1
                if passes == 0:
                    break
                    print("done with loop!")
                currOrderItem = 0
                print("finished a pass!")
                order.append(order.pop(0))
            testStatus[order[currOrderItem]] = True
        elif avgScore < bestScore:
            bestScore = avgScore
            bestStats = trainData.copy()
        lastScore = avgScore

print(f"------- BEST SCORE: -------{bestScore}\nSTATS: \nnest: {bestStats['n_estimators']} \nlrnr: {bestStats['learning_rate']} \nmaxd: {bestStats['max_depth']} \nmsl: {bestStats['min_samples_leaf']}\n mf: {bestStats['max_features']} \nsubs: {bestStats['subsample']}")



        


