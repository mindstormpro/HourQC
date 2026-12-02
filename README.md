# HourQC!
HourQC is a ~~simple-ish~~ prediction bot for week 1 of [Hack Club Haggle!](https://haggle.hackclub.com)
It uses CatBoost's regressor, LightBGM's regressor, and Sci-kit Learn's HistGradientBoostingRegressor :3  
It encodes strings into integers so that all catagories are accounted for :3
Current Best Score: 0.66468 with 
```python
{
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
weights = {
    "lgbm": 0.4,
    "hgbr": 0.3,
    "catb": 0.3
}```


Just run the file `predict.py` like any other python file, it'll read the `test.csv` and `train.csv` in the current working directory (realistically the same directory the script is in), and it'll put it's predictions in `predictions.csv`!

Made by Elio :3

AI Disclosure:
I used AI to help me understand the KFold concept and how to put two models together via weights, but all the code was hand-typed and created by me except for this chunk:
```python
test_preds_log = {
    key: numpy.zeros(len(testData)) for key in weights
}
```
