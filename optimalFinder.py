import pandas as pd
import numpy
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import train_test_split

starting = {
    "n_estimators": 200,
    "earning_rate": 0.05,
    "max_depth": 7,
    "min_samples_leaf": 25,
    "subsample": 0.65,
    "max_features": 0.66
}
changeRate = {
    "n_estimators": 15,
    "earning_rate": 0.005,
    "max_depth": 1,
    "min_samples_leaf": 1,
    "subsample": 0.01,
    "max_features": 0.01
}
direction = {
    "n_estimators": 1,
    "earning_rate": -1,
    "max_depth": -1,
    "min_samples_leaf": -1,
    "subsample": 1,
    "max_features": 1
}
testStatus = {
    "n_estimators": True,
    "earning_rate": True,
    "max_depth": True,
    "min_samples_leaf": True,
    "subsample": True,
    "max_features": True
}