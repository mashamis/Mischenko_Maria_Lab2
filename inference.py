import numpy as np
import pandas as pd
import os
import joblib
from pathlib import Path
import argparse
from modules.data_utils import apply_dtypes
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

MODEL_PATH = Path("models/final_model.joblib")
#TEST_FILENAME = "rent_v17"
TARGET = "rent_rub"
TEST_DATA_DIR = "data/raw"
TO_SAVE_DIR = "data/interim"

def parse_args():
    parser = argparse.ArgumentParser(description="Инференс на тесте")
    parser.add_argument(
        "--test-path",
        type=str,
        required=True,
        help="Путь к файлу с сырой тестовой выборкой"
    )
    return parser.parse_args()

def main():
    args = parse_args()

    print("Loading test data")
    if not os.path.exists(args.test_path):
        raise FileNotFoundError(f"No file found at path {args.test_path}")

    test_dir = os.path.dirname(args.test_path)
    test_basename = os.path.basename(args.test_path)
    test_filename, _ = os.path.splitext(test_basename)

    predicts_path = os.path.join(test_dir, f"{test_filename}_predicts.csv")
    metrics_path = os.path.join(test_dir, f"{test_filename}_metrics.txt")
    
    test_df = pd.read_csv(args.test_path, sep=';')
    test_df = apply_dtypes(test_df)

    # загрузка итоговой модели
    print("Loading model")
    model = joblib.load(MODEL_PATH)

    # получение предсказаний
    X_test, y_test = test_df.drop(columns=[TARGET]), test_df[TARGET]
    preds = model.predict(X_test)

    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)
    metrics_line = f"R2={r2}|MAE={mae}|RMSE={rmse}"
    with open(metrics_path, "w", encoding="utf-8")as f:
        f.write(metrics_line)

    print("Metrics were saved!")

    # сохраняем итоговый датасет
    result_df = test_df.copy()
    result_df["predict"] = preds
    result_df.to_csv(predicts_path, index=False)

if __name__ == "__main__":
    main()