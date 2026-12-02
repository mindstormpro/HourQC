# HourQC!
HourQC is a simple prediction bot for week 1 of [Hack Club Haggle!](https://haggle.hackclub.com)
It uses `sklearn` with it's `RandomForestRegressor` to take it's best guess on how many hours a project actually took based on some project info.  
Right now it completely ignores string inputs, and only processes numbers and booleans, but it still works well!  
Current Best Score: 0.6607037393938242 with:
    n_estimators= 215, 
    learning_rate=0.039, 
    max_depth=7, 
    random_state=67, 
    min_samples_leaf=20, 
    max_features=0.69, 
    subsample=0.8,
    loss="squared_error"

Just run the file `predict.py` like any other python file, it'll read the `test.csv` and `train.csv` in the current working directory (realistically the same directory the script is in), and it'll put it's predictions in `predictions.csv`!

Made by Elio :3

AI Disclosure:
I used AI to help me understand the KFold concept and how to put two models together via weights, but all the code was hand-typed and created by me except for this chunk:
```python
test_preds_log = {
    key: numpy.zeros(len(testData)) for key in weights
}
```
