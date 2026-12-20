
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


# ==========================================
# 1. 載入模型與設定
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

# Load the preprocessing separately and use XGBoost's portable model format.
# Passing bytes also avoids native Windows path/Unicode issues.
preprocessor = joblib.load(BASE_DIR / "preprocessor.joblib")
classifier = XGBClassifier()
classifier.load_model(bytearray((BASE_DIR / "credit_classifier.json").read_bytes()))
model = Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])

with open(
    BASE_DIR / "model_info.json",
    "r",
    encoding="utf-8"
) as f:
    model_info = json.load(f)

FEATURES = model_info["features"]
THRESHOLD = float(model_info["classification_threshold"])

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

explainer = shap.TreeExplainer(classifier)

feature_names = preprocessor.get_feature_names_out()


# ==========================================
# 2. AI 信用風險預測函式
# ==========================================

def predict_credit_risk(user_data):

    if isinstance(user_data, dict):
        user_data = pd.DataFrame([user_data])

    if not isinstance(user_data, pd.DataFrame):
        raise TypeError("輸入必須是 dict 或 pandas DataFrame")

    if len(user_data) != 1:
        raise ValueError("目前僅支援單筆資料預測")

    missing = set(FEATURES) - set(user_data.columns)

    if missing:
        raise ValueError(f"缺少必要欄位：{sorted(missing)}")

    user_data = user_data[FEATURES].copy()

    # 基本輸入檢查
    income = float(user_data.iloc[0]["person_income"])
    loan_amount = float(user_data.iloc[0]["loan_amnt"])

    if not np.isfinite(income) or income <= 0:
        raise ValueError("年收入必須大於 0")

    if not np.isfinite(loan_amount) or loan_amount <= 0:
        raise ValueError("貸款金額必須大於 0")

    # 貸款收入比由系統計算，避免使用者輸入不一致
    user_data["loan_percent_income"] = loan_amount / income

    # 確認違約類別位置
    classes = list(classifier.classes_)
    default_index = classes.index(model_info["default_class"])

    probability = float(
        model.predict_proba(user_data)[0, default_index]
    )

    prediction = int(probability >= THRESHOLD)

    # SHAP 個別解釋
    processed = preprocessor.transform(user_data)
    shap_result = explainer(processed)

    shap_df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_result.values[0]
    })

    shap_df["absolute_shap"] = shap_df["shap_value"].abs()

    shap_df = shap_df.sort_values(
        "absolute_shap",
        ascending=False
    )

    return {
        "default_probability": probability,
        "prediction": prediction,
        "threshold": THRESHOLD,
        "top_factors": shap_df.head(5).to_dict(
            orient="records"
        )
    }
