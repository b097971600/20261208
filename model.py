"""Titanic 資料前處理及模型訓練。"""
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC = ['age', 'fare', 'sibsp', 'parch']
CATEGORICAL = ['pclass', 'sex', 'embarked']
FEATURES = CATEGORICAL + NUMERIC
TARGET = 'survived'


def load_data():
    # seaborn 範例資料集；初次讀取可能需要網路。
    raw = sns.load_dataset('titanic')
    df = raw[FEATURES + [TARGET]].copy()
    df = df.dropna(subset=[TARGET])
    return df


def train_model(df):
    X = df[FEATURES]
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    preprocessing = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), NUMERIC),
        ('cat', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('encode', OneHotEncoder(handle_unknown='ignore')),
        ]), CATEGORICAL),
    ])
    model = Pipeline([
        ('preprocess', preprocessing),
        ('classifier', RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=3,
            random_state=42, n_jobs=-1,
        )),
    ])
    # 只用訓練集估算填補值、編碼和訓練模型，避免測試資料洩漏。
    model.fit(X_train, y_train)
    metrics = {
        'accuracy': accuracy_score(y_test, model.predict(X_test)),
        'auc': roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        'test_size': len(y_test),
    }
    return model, metrics


def prepare_chart_data(df):
    # 視覺化使用原始觀測值；缺失年齡/票價不假造數據。
    chart = df.copy()
    chart['sex_label'] = chart['sex'].map({'male': '男性', 'female': '女性'})
    chart['class_label'] = chart['pclass'].map({1: '一等艙', 2: '二等艙', 3: '三等艙'})
    chart['age_group'] = pd.cut(chart['age'], bins=[-1, 12, 18, 35, 60, float('inf')],
                                labels=['0–12', '13–18', '19–35', '36–60', '61+'])
    chart['fare_group'] = pd.cut(chart['fare'], bins=[-1, 10, 30, 100, float('inf')],
                                 labels=['0–10', '>10–30', '>30–100', '>100'])
    return chart
