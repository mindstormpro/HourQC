# HourQC!
HourQC is a simple prediction bot for week 1 of [Hack Club Haggle!](https://haggle.hackclub.com)
It uses `sklearn` with it's `RandomForestRegressor` to take it's best guess on how many hours a project actually took based on some project info.  
Right now it completely ignores string inputs, and only processes numbers and booleans, but it still works well!  
Current Best Score: 0.7103226931707727

Just run the file `predict.py` like any other python file, it'll read the `test.csv` and `train.csv` in the current working directory (realistically the same directory the script is in), and it'll put it's predictions in `predictions.csv`!

Made by Elio :3
