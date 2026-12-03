import numpy as np
import pandas as pd

RANDOM_SEED = 42  # 固定 seed，任何隨機步驟都要用它，確保可重現
np.random.seed(RANDOM_SEED)

MISSING_TOKENS = {"", "null", "n/a", "na", "unknown", "??"}


def is_missing_token(val):
    if pd.isna(val):
        return True
    return str(val).strip().lower() in MISSING_TOKENS


def normalize_id(val):
    if is_missing_token(val):
        return np.nan
    s = str(val).strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return s


df = pd.read_csv("credit-dirty.csv", dtype=str)
initial_rows = len(df)
print(f"[INFO] 處理前總列數: {initial_rows}")

# TODO 逐欄檢查：每一欄都看過缺值、型別、格式、範圍、唯一性、類別是否一致。
#      檢查結果寫進 decision_log.md 第一張表——檢查過但不需要處理的欄位也要列。
for col in df.columns:
    miss_cnt = df[col].apply(is_missing_token).sum()
    uniq_cnt = df[col].nunique(dropna=True)
    print(
        f"[CHECK] {col}: missing_or_token={miss_cnt}, unique_non_na={uniq_cnt}")

# TODO 依 decision_log.md 訂的規則逐欄處理。
#      有排除或隔離資料列的話，要印出筆數與原因，不要「安靜地」丟掉。

# 1. ID：標準化字串，排除空值與重複 ID（保留首次出現）
df["ID"] = df["ID"].apply(normalize_id)
null_id_mask = df["ID"].isna()
print(f"[DROP] ID 為空值列數: {null_id_mask.sum()}")
df = df[~null_id_mask].copy()

dup_id_mask = df["ID"].duplicated(keep="first")
print(f"[DROP] ID 重複列數（保留首次出現）: {dup_id_mask.sum()}")
df = df[~dup_id_mask].copy()

# 2. AGE：轉數值，非數值或超出 [18, 100] 設為 NULL（NaN），不隨意補值
age_raw = df["AGE"].apply(lambda x: np.nan if is_missing_token(x) else x)
age_num = pd.to_numeric(age_raw, errors="coerce")
age_valid = age_num.notna() & (age_num >= 18) & (
    age_num <= 100) & (age_num % 1 == 0)
df["AGE"] = np.where(age_valid, age_num, np.nan)
df["AGE"] = pd.Series(df["AGE"], index=df.index).astype("Int64")

# 3. MARITAL_STATUS：僅保留 single / married / divorced，其餘設為 NULL（NaN）
valid_marital = {"single", "married", "divorced"}
ms_clean = df["MARITAL_STATUS"].apply(
    lambda x: np.nan if is_missing_token(x) else str(x).strip().lower()
)
df["MARITAL_STATUS"] = ms_clean.where(ms_clean.isin(valid_marital), np.nan)

# 4. PAY_0：轉整數，僅保留 [-2, 9]，無法轉為合法整數（如 "late"）設為 NULL（NaN）
pay_raw = df["PAY_0"].apply(lambda x: np.nan if is_missing_token(x) else x)
pay_num = pd.to_numeric(pay_raw, errors="coerce")
pay_valid = pay_num.notna() & (pay_num >= -2) & (pay_num <= 9) & (pay_num % 1 == 0)
df["PAY_0"] = np.where(pay_valid, pay_num, np.nan)
df["PAY_0"] = pd.Series(df["PAY_0"], index=df.index).astype("Int64")

# 5. BILL_AMT1：轉數值，保留原有空值
bill_raw = df["BILL_AMT1"].apply(
    lambda x: np.nan if is_missing_token(x) else x)
df["BILL_AMT1"] = pd.to_numeric(bill_raw, errors="coerce")

# 6. default：轉整數（0 / 1），不改動既有值
df["default"] = pd.to_numeric(df["default"], errors="coerce").astype("Int64")

# 7. signup_at：統一轉為 ISO-8601 UTC 字串，無法解析者設為 NULL（NaN）
dt_raw = df["signup_at"].apply(lambda x: np.nan if is_missing_token(x) else x)
parsed_dt = pd.to_datetime(dt_raw, format="ISO8601", utc=True, errors="coerce")
still_na = parsed_dt.isna() & pd.notna(dt_raw)
if still_na.any():
    parsed_dt.loc[still_na] = pd.to_datetime(
        dt_raw.loc[still_na], utc=True, errors="coerce"
    )
df["signup_at"] = parsed_dt.dt.strftime("%Y-%m-%dT%H:%M:%SZ")

# 8. LEAK_FUTURE_DEFAULT：轉整數（0 / 1），建模時需隔離不作特徵
df["LEAK_FUTURE_DEFAULT"] = pd.to_numeric(
    df["LEAK_FUTURE_DEFAULT"], errors="coerce"
).astype("Int64")

final_rows = len(df)
excluded_rows = initial_rows - final_rows
any_missing_3 = (
    df["ID"].apply(is_missing_token)
    | df["PAY_0"].apply(is_missing_token)
    | df["default"].apply(is_missing_token)
)
missing_rate_3 = any_missing_3.sum() / final_rows if final_rows > 0 else 0.0

print(f"[INFO] 處理後總列數: {final_rows}")
print(f"[INFO] 合計排除／隔離列數: {excluded_rows}")
print(
    "[INFO] ID/PAY_0/default 任一缺值列數:"
    f" {any_missing_3.sum()}/{final_rows} = {missing_rate_3:.2%}"
)

# 輸出檔案必須包含 ID, PAY_0, default（系統會檢查），
# 其他欄位也要留著（不要整欄刪掉）；各欄的型別與範圍要符合「欄位規格」檔。
df.to_csv("credit-clean.csv", index=False)
