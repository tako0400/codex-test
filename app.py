import datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

TWSE_STOCK_LIST_URL = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
DEFAULT_MAX_STOCKS = 150


def load_twse_stock_list() -> pd.DataFrame:
    """載入台股上市股票清單與最新成交量。"""
    response = requests.get(TWSE_STOCK_LIST_URL, timeout=30)
    response.raise_for_status()
    raw = pd.DataFrame(response.json())

    if raw.empty:
        return raw

    raw = raw.rename(
        columns={
            "Code": "code",
            "Name": "name",
            "TradeVolume": "volume",
            "ClosingPrice": "close",
        }
    )
    raw = raw[["code", "name", "volume", "close"]].copy()
    raw["volume"] = (
        raw["volume"].astype(str).str.replace(",", "", regex=False).replace("--", np.nan)
    )
    raw["close"] = (
        raw["close"].astype(str).str.replace(",", "", regex=False).replace("--", np.nan)
    )
    raw["volume"] = pd.to_numeric(raw["volume"], errors="coerce")
    raw["close"] = pd.to_numeric(raw["close"], errors="coerce")
    raw = raw.dropna(subset=["volume", "close"])
    raw = raw[raw["code"].str.len() == 4]
    return raw.sort_values("volume", ascending=False).reset_index(drop=True)


def compute_technical_metrics(symbol: str, code: str, name: str) -> dict | None:
    """計算均線多頭排列與籌碼/量價指標。"""
    end = dt.date.today()
    start = end - dt.timedelta(days=450)

    try:
        history = yf.download(
            symbol,
            start=start.isoformat(),
            end=(end + dt.timedelta(days=1)).isoformat(),
            progress=False,
            auto_adjust=False,
            threads=False,
        )
    except Exception:
        return None

    if history.empty or len(history) < 260:
        return None

    close = history["Close"].dropna()
    volume = history["Volume"].fillna(0)
    if len(close) < 260:
        return None

    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    ma120 = close.rolling(120).mean()
    ma240 = close.rolling(240).mean()
    vol20 = volume.rolling(20).mean()

    c = close.iloc[-1]
    v = volume.iloc[-1]

    ma20v = ma20.iloc[-1]
    ma60v = ma60.iloc[-1]
    ma120v = ma120.iloc[-1]
    ma240v = ma240.iloc[-1]
    vol20v = vol20.iloc[-1]

    values = [ma20v, ma60v, ma120v, ma240v, vol20v]
    if any(pd.isna(x) for x in values):
        return None

    # 多頭排列分數：均線順序 + 乖離程度 + 短中期均線斜率
    order_ok = ma20v > ma60v > ma120v > ma240v
    near_order = (ma20v > ma60v > ma120v) and (ma120v >= ma240v * 0.985)

    slope20 = (ma20.iloc[-1] - ma20.iloc[-6]) / ma20.iloc[-6] if ma20.iloc[-6] else 0
    slope60 = (ma60.iloc[-1] - ma60.iloc[-6]) / ma60.iloc[-6] if ma60.iloc[-6] else 0

    spread = (ma20v / ma240v) - 1 if ma240v else 0
    spread_score = min(max(spread * 100, 0), 12)

    score = 0.0
    score += 55 if order_ok else 35 if near_order else 0
    score += 15 if c > ma20v else 0
    score += 10 if slope20 > 0 else 0
    score += 8 if slope60 > 0 else 0
    score += spread_score

    # 籌碼近似觀察：OBV 20 日斜率 + 成交量放大比
    direction = np.where(close.diff().fillna(0) >= 0, 1, -1)
    obv = (volume * direction).cumsum()
    obv_slope = (obv.iloc[-1] - obv.iloc[-21]) / (abs(obv.iloc[-21]) + 1e-9)

    vol_ratio = (v / vol20v) if vol20v else 0
    chip_score = min(max((obv_slope * 100) + (vol_ratio - 1) * 15, -100), 100)

    return {
        "股票代碼": code,
        "股票名稱": name,
        "最新收盤": round(float(c), 2),
        "最新成交量": int(v),
        "20日均量": int(vol20v),
        "量比": round(float(vol_ratio), 2),
        "MA20": round(float(ma20v), 2),
        "MA60": round(float(ma60v), 2),
        "MA120": round(float(ma120v), 2),
        "MA240": round(float(ma240v), 2),
        "線形評分": round(float(score), 1),
        "籌碼強度(近似)": round(float(chip_score), 1),
        "型態": "已多頭排列" if order_ok else "接近多頭排列" if near_order else "未達標",
    }


def scan_stocks(stock_df: pd.DataFrame, min_volume: int, min_score: float) -> pd.DataFrame:
    candidates = stock_df[stock_df["volume"] >= min_volume].copy()

    # 限制掃描數量，避免查詢過久
    candidates = candidates.head(DEFAULT_MAX_STOCKS)

    jobs = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        for row in candidates.itertuples(index=False):
            symbol = f"{row.code}.TW"
            jobs.append(executor.submit(compute_technical_metrics, symbol, row.code, row.name))

        rows = []
        for job in as_completed(jobs):
            item = job.result()
            if item:
                rows.append(item)

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    result = result[(result["線形評分"] >= min_score) & (result["型態"] != "未達標")]
    result = result.sort_values(["線形評分", "籌碼強度(近似)", "量比"], ascending=False)
    return result.reset_index(drop=True)


def main() -> None:
    st.set_page_config(page_title="台股多頭排列掃描器", layout="wide")
    st.title("台股年線多頭排列掃描器")
    st.caption("篩選接近或已形成 MA20 > MA60 > MA120 > MA240 的股票，並加入成交量/籌碼近似指標。")

    with st.sidebar:
        st.header("篩選條件")
        min_volume = st.number_input("最低日成交量(股)", min_value=0, value=2_000_000, step=100_000)
        min_score = st.slider("最低線形評分", min_value=0.0, max_value=100.0, value=55.0, step=1.0)

    st.write("按下 **查詢** 後，系統會從台股高成交量股票中掃描（最多前 150 檔）。")

    if st.button("查詢", type="primary"):
        with st.spinner("抓取資料並計算中，約需 20~60 秒..."):
            try:
                stock_list = load_twse_stock_list()
                result = scan_stocks(stock_list, int(min_volume), float(min_score))
            except Exception as exc:
                st.error(f"查詢失敗：{exc}")
                return

        if result.empty:
            st.warning("沒有符合條件的股票，建議降低線形分數或成交量門檻。")
            return

        st.success(f"找到 {len(result)} 檔符合條件股票")
        st.dataframe(result, use_container_width=True)

        csv = result.to_csv(index=False).encode("utf-8-sig")
        st.download_button("下載結果 CSV", data=csv, file_name="tw_bullish_scan.csv", mime="text/csv")

        st.info(
            "籌碼強度(近似) 為以 OBV 斜率 + 量比計算的觀察值，僅供輔助，不等同法人買賣超。"
        )


if __name__ == "__main__":
    main()
