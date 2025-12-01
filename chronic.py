import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(),
    'KNN': KNeighborsClassifier(),
    'Naive Bayes': GaussianNB(),
    'XGBoost': XGBClassifier(eval_metric='logloss', use_label_encoder=False)}
df = pd.read_csv('Chronic_data2.csv')
y = df[['Diabetes', 'HeartDisease', 'Hypertension']]
X = df.drop(columns=['Diabetes', 'HeartDisease', 'Hypertension', 'BMI'])
cat_cols = ['Gender', 'PhysicalActivity', 'SmokingAlcohol', 'GeneticHistory', 'Diet']
num_cols = ['Age', 'Height', 'Weight', 'SleepHours', 'ScreenTime']
preprocessor = ColumnTransformer([('num', StandardScaler(), num_cols),('cat', OneHotEncoder(drop='first'), cat_cols)])
best_model = max(models.items(), key=lambda m: MultiOutputClassifier(m[1]).fit(
    preprocessor.fit_transform(X), y).predict(preprocessor.transform(X)).mean())[1]
pipeline = Pipeline([
    ('preprocessing', preprocessor),
    ('classifier', MultiOutputClassifier(best_model))])
pipeline.fit(X, y)
#st.title("🧠 Chronic Disease Risk Predictor")
st.markdown("""
    <h1 style='
        color: #2E4053;
        font-family: "Segoe UI", sans-serif;
        font-size: 40px;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(to right, #FF6E7F, #FFC371, #B1F3C1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding-bottom: 10px;
    '>
    💡 Chronic Disease Risk Predictor
    </h1>
""", unsafe_allow_html=True)
st.markdown("Enter your health details below to estimate your risk for **Diabetes**, **Heart Disease**, and **Hypertension**:")
age = st.slider("Age", 18, 90, 30)
gender = st.selectbox("Gender", ["Male", "Female","Other"])
height = st.slider("Height (cm)", 140, 200, 165)
weight = st.slider("Weight (kg)", 40, 120, 65)
physical = st.selectbox("Physical Activity", ["Never", "Often", "Rarely","Occasionally","Regularly"])
smoking = st.selectbox("Smoking/Alcohol", ["Never", "Rarely", "Always","Occasionally","Regularly"])
genetic = st.selectbox("Genetic History", ["Yes", "No"])
sleep = st.slider("Average Sleep (hrs)", 4, 10, 7)
screen = st.slider("Screen Time (hrs)", 1, 12, 5)
diet = st.selectbox("Diet Type", ["Fried", "Semicooked", "Boiled","Steamed","Grilled","Raw"])
input_df = pd.DataFrame([{
    'Age': age, 'Gender': gender, 'Height': height, 'Weight': weight,
    'PhysicalActivity': physical, 'SmokingAlcohol': smoking,
    'GeneticHistory': genetic, 'SleepHours': sleep,
    'ScreenTime': screen, 'Diet': diet}])
probas = pipeline.named_steps['classifier'].predict_proba(
    pipeline.named_steps['preprocessing'].transform(input_df))
risk_percentages = [round(p[0][1]*100, 2) for p in probas]
diseases = ['Diabetes', 'Heart Disease', 'Hypertension']
risk_df = pd.DataFrame({'Disease': diseases,'Risk (%)': risk_percentages})
palette = ['#3778C2', '#E24A33', '#5DA130']
fig, ax = plt.subplots(figsize=(7, 4))
barplot = sns.barplot(x='Disease', y='Risk (%)', data=risk_df, palette=palette, ax=ax)
for index, row in risk_df.iterrows():
    ax.text(index, row['Risk (%)'] + 1, f"{row['Risk (%)']}%",
            ha='center', fontsize=11, fontweight='bold', color='#1A237E')
ax.set_title('Predicted Disease Risks', fontsize=22, fontweight='bold',family='Georgia', color='#2E4053')
ax.set_xlabel('Disease', fontsize=18, fontweight='bold', family='Georgia',color='#2C6E49')
ax.set_ylabel('Risk (%)', fontsize=18, fontweight='bold', family='Georgia',color='#B71C1C')
plt.xticks(fontsize=14, fontweight='bold', family='Times New Roman', color='#1A237E')
plt.yticks(fontsize=14, fontweight='bold', family='Times New Roman', color='#B71C1C')
plt.ylim(0, 100)
st.pyplot(fig)
#st.markdown("### 🔍 Your Predicted Risk Profile")
st.markdown("""
    <h1 style='
        color: "#2C1CB7B5";
        font-family: "Segoe UI", sans-serif;
        font-size: 40px;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(to right,   #00B4DB, #0083B0, #84FAB0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding-bottom: 10px;
    '>
    🔍Your Predicted Risk Profile
    </h1>
""", unsafe_allow_html=True)
st.dataframe(risk_df.style.format({"Risk (%)": "{:.2f}"}))