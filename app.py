import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    AdaBoostClassifier,
    AdaBoostRegressor,
    StackingClassifier,
    StackingRegressor
)
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)
from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    r2_score,
    mean_squared_error
)

st.set_page_config(
    page_title="Stacking Dashboard",
    page_icon="🔥",
    layout="wide"
)

st.title("🔥 Stacking Classification & Regression Dashboard")

# ----------------------------
# Sidebar
# ----------------------------
st.sidebar.header("Model Settings")

task_type = st.sidebar.selectbox(
    "Task Type",
    ["Classification", "Regression"]
)

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.5,
    0.2
)

# ----------------------------
# Upload Dataset
# ----------------------------
uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # ----------------------------
    # EDA
    # ----------------------------
    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())

    st.subheader("Missing Values")

    st.write(df.isnull().sum())

    # ----------------------------
    # Missing Value Handling
    # ----------------------------
    st.subheader("Handle Missing Values")

    strategy = st.selectbox(
        "Select Strategy",
        ["Mean", "Median", "Drop Rows"]
    )

    df_clean = df.copy()

    if strategy == "Drop Rows":
        df_clean.dropna(inplace=True)

    elif strategy == "Mean":
        for col in df_clean.columns:

            if df_clean[col].dtype == "object":
                df_clean[col] = df_clean[col].fillna(
                    df_clean[col].mode()[0]
                )
            else:
                df_clean[col] = df_clean[col].fillna(
                    df_clean[col].mean()
                )

    else:
        for col in df_clean.columns:

            if df_clean[col].dtype == "object":
                df_clean[col] = df_clean[col].fillna(
                    df_clean[col].mode()[0]
                )
            else:
                df_clean[col] = df_clean[col].fillna(
                    df_clean[col].median()
                )

    # ----------------------------
    # Correlation Heatmap
    # ----------------------------
    st.subheader("Correlation Heatmap")

    numeric_df = df_clean.select_dtypes(include=np.number)

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.heatmap(
        numeric_df.corr(),
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)

    # ----------------------------
    # Target Selection
    # ----------------------------
    target = st.selectbox(
        "Select Target Column",
        df_clean.columns
    )

    X = df_clean.drop(target, axis=1)
    y = df_clean[target]

    # ----------------------------
    # Encoding
    # ----------------------------
    le = LabelEncoder()

    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = le.fit_transform(
                X[col].astype(str)
            )

    if y.dtype == "object":
        y = le.fit_transform(y)

    # ----------------------------
    # Scaling
    # ----------------------------
    scaler = StandardScaler()

    X = scaler.fit_transform(X)

    # ----------------------------
    # Train Test Split
    # ----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42
    )

    # ----------------------------
    # Base Models
    # ----------------------------
    st.subheader("Select Base Models")

    if task_type == "Classification":

        selected_models = st.multiselect(
            "Choose Models",
            [
                "Random Forest",
                "Gradient Boosting",
                "AdaBoost",
                "Decision Tree"
            ],
            default=[
                "Random Forest",
                "Gradient Boosting"
            ]
        )

        estimators = []

        if "Random Forest" in selected_models:
            estimators.append(
                ("rf", RandomForestClassifier())
            )

        if "Gradient Boosting" in selected_models:
            estimators.append(
                ("gb", GradientBoostingClassifier())
            )

        if "AdaBoost" in selected_models:
            estimators.append(
                ("ab", AdaBoostClassifier())
            )

        if "Decision Tree" in selected_models:
            estimators.append(
                ("dt", DecisionTreeClassifier())
            )

        meta_model = LogisticRegression()

    else:

        selected_models = st.multiselect(
            "Choose Models",
            [
                "Random Forest",
                "Gradient Boosting",
                "AdaBoost",
                "Decision Tree"
            ],
            default=[
                "Random Forest",
                "Gradient Boosting"
            ]
        )

        estimators = []

        if "Random Forest" in selected_models:
            estimators.append(
                ("rf", RandomForestRegressor())
            )

        if "Gradient Boosting" in selected_models:
            estimators.append(
                ("gb", GradientBoostingRegressor())
            )

        if "AdaBoost" in selected_models:
            estimators.append(
                ("ab", AdaBoostRegressor())
            )

        if "Decision Tree" in selected_models:
            estimators.append(
                ("dt", DecisionTreeRegressor())
            )

        meta_model = LinearRegression()

    # ----------------------------
    # Train Model
    # ----------------------------
    if st.button("Train Stacking Model"):

        if task_type == "Classification":

            model = StackingClassifier(
                estimators=estimators,
                final_estimator=meta_model
            )

            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)

            accuracy = accuracy_score(
                y_test,
                y_pred
            )

            st.success(
                f"Accuracy: {accuracy:.2f}"
            )

            # Confusion Matrix
            st.subheader("Confusion Matrix")

            fig, ax = plt.subplots()

            sns.heatmap(
                confusion_matrix(
                    y_test,
                    y_pred
                ),
                annot=True,
                fmt="d",
                cmap="Blues"
            )

            st.pyplot(fig)

            # Classification Report
            st.subheader(
                "Classification Report"
            )

            report = classification_report(
                y_test,
                y_pred,
                output_dict=True
            )

            st.dataframe(
                pd.DataFrame(report).transpose()
            )

        else:

            model = StackingRegressor(
                estimators=estimators,
                final_estimator=meta_model
            )

            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)

            r2 = r2_score(
                y_test,
                y_pred
            )

            mse = mean_squared_error(
                y_test,
                y_pred
            )

            rmse = np.sqrt(mse)

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "R2 Score",
                round(r2, 2)
            )

            col2.metric(
                "MSE",
                round(mse, 2)
            )

            col3.metric(
                "RMSE",
                round(rmse, 2)
            )

            # Actual vs Predicted
            st.subheader(
                "Actual vs Predicted"
            )

            fig, ax = plt.subplots()

            ax.scatter(
                y_test,
                y_pred
            )

            ax.set_xlabel(
                "Actual"
            )

            ax.set_ylabel(
                "Predicted"
            )

            st.pyplot(fig)

            # Predictions Table
            st.subheader(
                "Predictions"
            )

            results = pd.DataFrame({
                "Actual": y_test,
                "Predicted": y_pred
            })

            st.dataframe(
                results.head(10)
            )