
import streamlit as st
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

st.set_page_config(
    page_title="Employee Salary Dashboard",
    layout="wide"
)

# Load Dataset
df = pd.read_csv("employee_Salaries.csv")
df = df.dropna(subset=["Base_Salary"])

# Features and Target
X = df.drop(columns=["Base_Salary"])
y = df["Base_Salary"]

# Identify columns
categorical_cols = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numeric_cols = X.select_dtypes(
    include="number"
).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer([
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_cols),

    ("num", SimpleImputer(strategy="median"), numeric_cols)
])

# Model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

score = r2_score(y_test, predictions)

# Save Model
joblib.dump(model, "salary_model.joblib")

# Dashboard
st.title("Employee Salary Prediction Dashboard")
st.write("Linear Regression Model")

# KPI Cards
c1, c2, c3 = st.columns(3)

c1.metric("Total Employees", len(df))
c2.metric("Average Salary", f"{y.mean():,.0f}")
c3.metric("R2 Score", round(score, 3))

st.divider()

# Prediction
st.header("Predict Employee Salary")

input_values = {}

for col in categorical_cols:
    options = sorted(df[col].dropna().astype(str).unique())
    input_values[col] = st.selectbox(col, options)

for col in numeric_cols:
    input_values[col] = st.number_input(
        col,
        value=float(df[col].median())
    )

if st.button("Predict Salary"):

    input_data = pd.DataFrame([input_values])

    result = model.predict(input_data)

    st.success(
        f"Predicted Base Salary: {result[0]:,.2f}"
    )

st.divider()

# Performance
st.header("Model Performance")

st.metric("R2 Score", round(score, 3))

chart_data = pd.DataFrame({
    "Actual Salary": y_test.values[:100],
    "Predicted Salary": predictions[:100]
})

st.subheader("Actual vs Predicted Salary")

st.scatter_chart(
    chart_data,
    x="Actual Salary",
    y="Predicted Salary"
)

# Dataset
st.header("Employee Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)
