"""課堂展示介面：沿用 B 組模型，不重新訓練。"""
import json
import math

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="信用風險評估", page_icon="📊", layout="wide")
from predict import predict_credit_risk, feature_names, THRESHOLD, FEATURES, model_info

PURPOSE_LABELS = {
    "PERSONAL": "個人用途", "EDUCATION": "教育", "MEDICAL": "醫療",
    "VENTURE": "創業", "HOMEIMPROVEMENT": "居家修繕",
    "DEBTCONSOLIDATION": "債務整合",
}
FEATURE_LABELS = {
    "person_income": "年收入", "person_emp_length": "就業年資",
    "loan_intent": "貸款用途", "loan_amnt": "貸款金額",
    "loan_percent_income": "貸款收入比",
    "cb_person_default_on_file": "歷史違約紀錄",
    "cb_person_cred_hist_length": "信用紀錄年資",
}

def categories(field):
    prefix = field + "_"
    return [str(n).split("__", 1)[-1][len(prefix):]
            for n in feature_names
            if str(n).split("__", 1)[-1].startswith(prefix)]

def feature_label(raw):
    raw = str(raw).split("__", 1)[-1]
    if raw in FEATURE_LABELS:
        return FEATURE_LABELS[raw]
    if raw.startswith("loan_intent_"):
        v = raw[len("loan_intent_"):]
        return "貸款用途：" + PURPOSE_LABELS.get(v, v)
    if raw.startswith("cb_person_default_on_file_"):
        v = raw[len("cb_person_default_on_file_"):]
        return "歷史違約紀錄：" + {"Y": "有", "N": "無"}.get(v, v)
    return raw

def make_payload(income, employment, purpose, amount, history, credit_years):
    if not all(math.isfinite(float(x)) for x in (income, employment, amount, credit_years)):
        raise ValueError("數值必須為有限數字。")
    if income <= 0 or amount <= 0 or employment < 0 or credit_years < 0:
        raise ValueError("年收入、貸款金額須大於零，年資不得為負數。")
    return {
        "person_income": income, "person_emp_length": employment,
        "loan_intent": purpose, "loan_amnt": amount,
        "loan_percent_income": amount / income,
        "cb_person_default_on_file": history, "cb_person_cred_hist_length": credit_years,
    }

st.title("AI 信用風險評估")
st.caption("XGBoost 預測模型 ｜ SHAP 個別解釋 ｜ 課堂研究展示")

purposes = categories("loan_intent")
histories = categories("cb_person_default_on_file")
if not purposes or not histories:
    st.error("無法讀取模型的類別欄位，請確認模型版本與前處理設定。")
    st.stop()

left, right = st.columns([0.9, 1.2], gap="large")
with left:
    st.subheader("借款資料")
    st.caption("請使用虛構測試資料；金額需與模型訓練資料的單位一致。")
    with st.form("credit_form"):
        income = st.number_input("年收入", min_value=1.0, value=60000.0, step=1000.0)
        amount = st.number_input("貸款金額", min_value=1.0, value=10000.0, step=500.0)
        employment = st.number_input("就業年資（年）", min_value=0, value=5, step=1)
        credit_years = st.number_input("信用紀錄年資（年）", min_value=0, value=4, step=1)
        purpose = st.selectbox("貸款用途", purposes,
                               format_func=lambda v: PURPOSE_LABELS.get(v, v))
        history = st.selectbox("歷史違約紀錄", histories,
                               format_func=lambda v: {"Y": "有", "N": "無"}.get(v, v))
        submitted = st.form_submit_button("開始評估", type="primary", width="stretch")
    st.caption("貸款收入比由系統自動計算，無須手動填寫。")
    if submitted:
        st.session_state.pop("result", None)
        st.session_state.pop("payload", None)
        try:
            payload = make_payload(income, employment, purpose, amount, history, credit_years)
            with st.spinner("模型分析中…"):
                result = predict_credit_risk(payload)
            st.session_state["result"] = result
            st.session_state["payload"] = payload
        except Exception as exc:
            st.error(f"預測失敗：{exc}")

with right:
    st.subheader("風險評估結果")
    result = st.session_state.get("result")
    if result is None:
        st.info("填寫左側借款資料並按下「開始評估」，即可查看模型預測及主要影響因素。")
        st.metric("研究候選門檻", f"{THRESHOLD:.0%}")
    else:
        probability = result["default_probability"]
        threshold = result["threshold"]
        reached = bool(result["prediction"])
        c1, c2 = st.columns(2)
        c1.metric("預測違約機率", f"{probability:.2%}")
        c2.metric("研究候選門檻", f"{threshold:.0%}")
        if reached:
            st.warning("達到候選風險門檻（模型分類 1）")
        else:
            st.success("未達候選風險門檻（模型分類 0）")
        st.caption(f"本次貸款收入比：{st.session_state['payload']['loan_percent_income']:.2%}")
        st.divider()
        st.subheader("前五項 SHAP 影響因素")
        factors = pd.DataFrame(result["top_factors"])
        factors["label"] = factors["feature"].map(feature_label)
        factors["direction"] = factors["shap_value"].map(
            lambda x: "提高模型風險分數" if x > 0 else ("降低模型風險分數" if x < 0 else "無影響"))
        chart = alt.Chart(factors).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("shap_value:Q", title="SHAP 值（模型原始分數）"),
            y=alt.Y("label:N", sort=factors["label"].tolist(), title=None),
            color=alt.Color("direction:N", scale=alt.Scale(
                domain=["提高模型風險分數", "降低模型風險分數", "無影響"],
                range=["#D97757", "#0F766E", "#94A3B8"]), legend=alt.Legend(title=None)),
            tooltip=[alt.Tooltip("feature:N", title="模型欄位"),
                     alt.Tooltip("shap_value:Q", title="SHAP 值", format=".6f")]
        ).properties(height=250)
        st.altair_chart(chart, width="stretch")
        st.caption("正值提高模型原始違約分數，負值降低分數；數值不是機率百分點，也不代表因果關係。")
        with st.expander("查看原始輸出（供組員一致性測試）"):
            st.json(result)
            st.json(st.session_state["payload"])
        st.download_button("下載本次測試結果 JSON", json.dumps(result, ensure_ascii=False, indent=2),
                           file_name="credit_risk_result.json", mime="application/json")

st.divider()
st.caption("模型版本 " + model_info["model_version"] + " ｜ 僅供課堂研究與展示，研究門檻不代表正式核貸標準，不得用於實際授信決策。")
