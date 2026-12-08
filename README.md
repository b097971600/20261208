# Titanic 生存預測專案

透過 Seaborn Titanic 資料集、Random Forest 和 Streamlit 建立互動式生存預測網頁。

## 本機執行（建議 Python 3.11 或 3.12）

在 VS Code 開啟此資料夾，使用終端機：

```bash
python -m venv .venv
```

Windows PowerShell：` .\.venv\Scripts\Activate.ps1 `（若受執行原則限制，可直接使用 `.\.venv\Scripts\python.exe` 取代下列 `python`）。
macOS / Linux：`source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

瀏覽器開啟 http://localhost:8501 。首次載入 seaborn 範例資料需要網路或既有快取。

## Streamlit Community Cloud

1. 建立 GitHub repository 並上傳 `app.py`、`model.py`、`requirements.txt`、`README.md`。
2. 進入 https://share.streamlit.io/ 並登入。
3. Create app，選擇 GitHub repository、分支和 main file `app.py`。
4. Advanced settings 選擇與本機相同的 Python 版本（建議 3.11 或 3.12），按 Deploy。

## 模型說明

- 目標：`survived`（0=未生存，1=生存）。
- 特徵：艙等、性別、年齡、票價、同行兄弟姊妹及配偶人數、同行父母及子女人數、登船港口。
- 避免使用 `alive` 等直接包含答案的欄位。
- 80% 訓練、20% 測試，固定亂數種子，依生存標籤分層抽樣。
- 數值缺失值以訓練集中位數填補，類別缺失值以眾數填補，類別採 One-Hot Encoding。
- Random Forest 分類，顯示測試集 Accuracy 與 ROC-AUC。
- 網頁上半部顯示性別、艙等、年齡、票價與生存率，下半部輸入資料並預測。
- 機率未校準，僅供教育展示。圖表顯示歷史樣本相關性，不代表因果。
