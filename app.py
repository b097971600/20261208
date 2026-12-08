import pandas as pd
import streamlit as st
from model import FEATURES, load_data, train_model, prepare_chart_data

st.set_page_config(page_title='Titanic 生存預測', page_icon='🚢', layout='wide')

@st.cache_data(show_spinner=False)
def get_data():
    return load_data()

@st.cache_resource(show_spinner=False)
def get_model(df):
    return train_model(df)

st.title('🚢 Titanic 生存預測')
st.caption('探索鐵達尼號乘客資料，使用隨機森林模型預測生存機率。')

try:
    with st.spinner('正在讀取資料及訓練模型…'):
        df = get_data()
        model, metrics = get_model(df)
except Exception as exc:
    st.error('無法讀取 Titanic 資料或訓練模型。請確認網路連線及套件是否已安裝。')
    st.exception(exc)
    st.stop()

chart = prepare_chart_data(df)
cols = st.columns(4)
cols[0].metric('資料筆數', f'{len(df):,}')
cols[1].metric('整體生存率', f'{df.survived.mean():.1%}')
cols[2].metric('測試集準確率', f'{metrics["accuracy"]:.1%}')
cols[3].metric('測試集 ROC-AUC', f'{metrics["auc"]:.3f}')
st.caption(f'固定亂數種子；80% 訓練、20% 測試（{metrics["test_size"]} 筆）。準確率並非個別預測的可信度。')

st.header('01｜乘客資料視覺化')

def rate_chart(column, order):
    rates = (chart.groupby(column, observed=True)['survived'].mean()
             .reindex(order).dropna().mul(100).rename('生存率 (%)'))
    st.bar_chart(rates, horizontal=False)

left, right = st.columns(2)
with left:
    st.subheader('不同性別的生存率')
    rate_chart('sex_label', ['女性', '男性'])
    st.subheader('不同年齡區間的生存率')
    rate_chart('age_group', ['0–12', '13–18', '19–35', '36–60', '61+'])
with right:
    st.subheader('不同艙等的生存率')
    rate_chart('class_label', ['一等艙', '二等艙', '三等艙'])
    st.subheader('不同票價區間的生存率（英鎊）')
    rate_chart('fare_group', ['0–10', '>10–30', '>30–100', '>100'])
st.caption('圖表為各組已觀測資料的生存比例；缺失年齡或票價的乘客不列入對應圖表。')

with st.expander('查看選取後的原始資料與缺失值'):
    st.dataframe(df, use_container_width=True)
    st.dataframe(df.isna().sum().rename('缺失筆數').to_frame(), use_container_width=True)
    st.caption('模型的數值缺失值以訓練集中位數填補，類別缺失值以眾數填補。')

st.divider()
st.header('02｜輸入乘客資料，預測生存結果')
st.write('填寫以下七個欄位，再按下「開始預測」。')

with st.form('passenger_form'):
    c1, c2 = st.columns(2)
    with c1:
        sex = st.selectbox('性別', ['male', 'female'], format_func=lambda v: {'male':'男性','female':'女性'}[v])
        age = st.number_input('年齡（歲）', min_value=0.0, max_value=100.0, value=25.0, step=1.0)
        pclass = st.selectbox('艙等', [1, 2, 3], index=2, format_func=lambda v: {1:'一等艙',2:'二等艙',3:'三等艙'}[v])
        fare = st.number_input('票價（英鎊）', min_value=0.0, max_value=600.0, value=15.0, step=1.0)
    with c2:
        sibsp = st.number_input('同行兄弟姊妹及配偶人數', min_value=0, max_value=8, value=0)
        parch = st.number_input('同行父母及子女人數', min_value=0, max_value=9, value=0)
        embarked = st.selectbox('登船港口', ['S', 'C', 'Q'], format_func=lambda v: {'S':'Southampton（南安普敦）','C':'Cherbourg（瑟堡）','Q':'Queenstown（昆士敦）'}[v])
    submitted = st.form_submit_button('開始預測', type='primary', use_container_width=True)

if submitted:
    passenger = pd.DataFrame([dict(pclass=pclass, sex=sex, age=age, fare=fare,
                                   sibsp=sibsp, parch=parch, embarked=embarked)], columns=FEATURES)
    probability = float(model.predict_proba(passenger)[0, 1])
    prediction = int(model.predict(passenger)[0])
    if prediction == 1:
        st.success('模型預測：生存')
    else:
        st.error('模型預測：未生存')
    a, b = st.columns(2)
    a.metric('模型估計生存機率', f'{probability:.1%}')
    b.metric('模型估計未生存機率', f'{1-probability:.1%}')
    st.progress(probability)
    st.caption('以上是模型根據歷史資料估計的分類機率，未經機率校準，並非真實個人命運或保證。')

st.divider()
st.caption('資料來源：Seaborn Titanic 範例資料集｜教育用途｜Python · pandas · seaborn · scikit-learn · Streamlit')
