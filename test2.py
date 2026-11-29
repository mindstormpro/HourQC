#testing with multiple different models all combined via weights (in progress) :3

import pandas as pd
import lightgbm
import numpy
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import train_test_split

def getModels(seed: int = 67):
    return {
        "lgbm": lightgbm.LGBMRegressor(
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
    "lgbm": 50,
    "hgbr": 50
}

