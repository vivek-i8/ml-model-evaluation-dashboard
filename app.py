import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, auc, confusion_matrix, f1_score, precision_score, recall_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


st.set_page_config(page_title="ML Model Evaluation Dashboard", layout="wide")

st.title("ML Model Evaluation Dashboard")
st.caption(
    "A clean Streamlit dashboard for comparing Logistic Regression and Decision Tree on the credit card fraud dataset."
)


def load_data():
    path = os.path.join("data", "creditcard.csv")

    if not os.path.exists(path):
        st.error("Dataset not found. Please place creditcard.csv inside the data folder.")
        st.stop()

    df = pd.read_csv(path)

    if "Class" not in df.columns:
        st.error("The dataset must contain a Class column.")
        st.stop()

    df = df.dropna(subset=["Class"]).copy()

    sample_size = 110000
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
        st.info("Large dataset detected. A random sample of 110,000 rows is being used for faster execution.")

    df["Class"] = df["Class"].astype(int)
    return df


df = load_data()

total_records = len(df)
fraud_count = int(df["Class"].sum())
genuine_count = int((df["Class"] == 0).sum())
feature_count = df.shape[1] - 1

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
lr_prob = lr_model.predict_proba(X_test_scaled)[:, 1].tolist()

dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
dt_prob = dt_model.predict_proba(X_test)[:, 1].tolist()

results = pd.DataFrame(
    [
        {
            "Model": "Logistic Regression",
            "Accuracy": accuracy_score(y_test, lr_pred),
            "Precision": precision_score(y_test, lr_pred, zero_division=0),
            "Recall": recall_score(y_test, lr_pred, zero_division=0),
            "F1 Score": f1_score(y_test, lr_pred, zero_division=0),
            "Predictions": lr_pred,
            "Probabilities": lr_prob,
        },
        {
            "Model": "Decision Tree",
            "Accuracy": accuracy_score(y_test, dt_pred),
            "Precision": precision_score(y_test, dt_pred, zero_division=0),
            "Recall": recall_score(y_test, dt_pred, zero_division=0),
            "F1 Score": f1_score(y_test, dt_pred, zero_division=0),
            "Predictions": dt_pred,
            "Probabilities": dt_prob,
        },
    ]
)

table_view = results[["Model", "Accuracy", "Precision", "Recall", "F1 Score"]].copy()
for column in ["Accuracy", "Precision", "Recall", "F1 Score"]:
    table_view[column] = table_view[column].round(4)

best_metric_model = table_view.set_index("Model").idxmax()
best_summary_model = results.sort_values(["F1 Score", "Recall", "Accuracy"], ascending=False).iloc[0]

st.subheader("Dataset Overview")
overview_container = st.container(border=True)
with overview_container:
    overview_col1, overview_col2, overview_col3, overview_col4 = st.columns(4)
    overview_col1.metric("Total Records", f"{total_records:,}")
    overview_col2.metric("Fraud Transactions", f"{fraud_count:,}")
    overview_col3.metric("Genuine Transactions", f"{genuine_count:,}")
    overview_col4.metric("Number of Features", f"{feature_count:,}")

st.divider()

table_col, summary_col = st.columns([1.6, 1])

with table_col:
    st.subheader("Model Performance Table")
    table_container = st.container(border=True)
    with table_container:
        styled_table = (
            table_view.style.format(
                {
                    "Accuracy": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1 Score": "{:.4f}",
                }
            )
            .highlight_max(subset=["Accuracy", "Precision", "Recall", "F1 Score"], color="#dbeafe")
            .set_properties(**{"text-align": "center"})
            .set_table_styles(
                [
                    {"selector": "th", "props": [("text-align", "center")]},
                    {"selector": "td", "props": [("text-align", "center")]},
                ]
            )
        )
        st.dataframe(styled_table, width="stretch", hide_index=True)

with summary_col:
    st.subheader("Performance Summary")
    summary_container = st.container(border=True)
    with summary_container:
        best_model_name = best_summary_model["Model"]
        best_recall = best_summary_model["Recall"]
        best_f1 = best_summary_model["F1 Score"]
        best_accuracy = best_summary_model["Accuracy"]

        st.metric("Best Model", best_model_name)
        st.metric("Recall", f"{best_recall:.4f}")
        st.metric("F1 Score", f"{best_f1:.4f}")
        st.metric("Accuracy", f"{best_accuracy:.4f}")

        if best_model_name == "Logistic Regression":
            reason = "Logistic Regression has the strongest balance of precision and recall in this run."
        else:
            reason = "Decision Tree has the strongest balance of precision and recall in this run."

        st.write("**Reason:**")
        st.write(reason)
        st.write("For fraud detection, recall is very important because missing fraudulent transactions is costly.")

st.divider()

st.subheader("Confusion Matrices")
cm_col1, cm_col2 = st.columns(2)

for column, row in zip([cm_col1, cm_col2], results.itertuples(index=False)):
    cm = confusion_matrix(y_test, row.Predictions)
    fig, ax = plt.subplots(figsize=(5.8, 4.8), dpi=160)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        square=True,
        linewidths=0.5,
        linecolor="white",
        annot_kws={"size": 13},
        ax=ax,
    )
    ax.set_title(str(row.Model), fontsize=14, pad=12)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_xticklabels(["Genuine", "Fraud"], fontsize=11)
    ax.set_yticklabels(["Genuine", "Fraud"], fontsize=11, rotation=0)
    plt.tight_layout()
    with column:
        st.pyplot(fig, width="stretch")

st.divider()

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("ROC Curve Comparison")
    fig, ax = plt.subplots(figsize=(7.5, 5.8), dpi=160)
    for row, color in zip(results.itertuples(index=False), ["#1f77b4", "#ff7f0e"]):
        fpr, tpr, _ = roc_curve(y_test, row.Probabilities)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2.5, color=color, label=f"{row.Model} (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.5, label="Random Chance")
    ax.set_title("ROC Curves", fontsize=14, pad=10)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.legend(fontsize=10, loc="lower right")
    plt.tight_layout()
    st.pyplot(fig, width="stretch")

with chart_col2:
    st.subheader("Model Comparison Bar Chart")
    fig, ax = plt.subplots(figsize=(7.5, 5.8), dpi=160)
    chart_data = results.set_index("Model")[["Accuracy", "Precision", "Recall", "F1 Score"]]
    chart_data.plot(kind="bar", ax=ax, width=0.78, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])
    ax.set_title("Metric Comparison by Model", fontsize=14, pad=10)
    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", labelsize=10, rotation=0)
    ax.tick_params(axis="y", labelsize=10)
    ax.legend(fontsize=9, frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig, width="stretch")

st.divider()

st.subheader("Conclusion")
conclusion_container = st.container(border=True)
with conclusion_container:
    st.write(
        f"**Best Model:** {best_model_name}  \n"
        f"**Why:** It has the better F1 Score and stronger recall for fraud detection.  \n"
        "**Takeaway:** In this project, recall matters more than raw accuracy because catching fraud is the main goal."
    )