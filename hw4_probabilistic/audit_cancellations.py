"""Проверка отмен, пересекающих границы временных выборок."""
import json
import pandas as pd
import demand as dm

raw = dm.load_online_retail()
df = raw[raw.StockCode.str.match(r"^\d{5}")]
cancel = df.InvoiceNo.str.startswith("C")
sales = df[~cancel & (df.Quantity > 0) & (df.UnitPrice > 0)]
cancels = df[cancel].dropna(subset=["CustomerID"])
cancels = cancels.assign(Quantity=-cancels.Quantity)[["CustomerID", "StockCode", "Quantity", "InvoiceDate"]]
pairs = sales.dropna(subset=["CustomerID"]).reset_index().merge(
    cancels, on=["CustomerID", "StockCode", "Quantity"], suffixes=("", "_cancel"))
pairs = pairs[pairs.InvoiceDate_cancel >= pairs.InvoiceDate].sort_values("InvoiceDate")
pairs = pairs.groupby(["CustomerID", "StockCode", "Quantity", "InvoiceDate_cancel"]).tail(1)
# Для продажи с несколькими совпавшими отменами достаточно первой отмены.
matched = pairs.sort_values("InvoiceDate_cancel").drop_duplicates("index")
print("positive sale rows", len(sales), "matched removed rows", len(matched))
rows = []
for date in ["2011-09-17", "2011-10-15", "2011-10-29", "2011-11-12", "2011-11-26"]:
    cutoff = pd.Timestamp(date)
    past = sales[sales.InvoiceDate < cutoff]
    cross = matched[(matched.InvoiceDate < cutoff) & (matched.InvoiceDate_cancel >= cutoff)]
    row = {"cutoff": date, "rows": len(cross), "products": cross.StockCode.nunique(),
        "units": int(cross.Quantity.sum()), "share_past_units_pct": 100 * cross.Quantity.sum() / past.Quantity.sum(),
        "max_delay_days": float(((cross.InvoiceDate_cancel - cross.InvoiceDate).dt.total_seconds() / 86400).max())}
    rows.append(row)
    print(json.dumps(row, ensure_ascii=False))
pd.DataFrame(rows).to_csv("results/cancellation_audit.csv", index=False)

# Новая очистка должна давать ту же прошлую историю при наличии будущих строк и без них.
cleaned = dm.clean_sales(raw)
for row in rows:
    cutoff = pd.Timestamp(row["cutoff"])
    as_of = dm.clean_sales(raw[raw.InvoiceDate < cutoff])
    # У совпавших транзакций с одним timestamp может отличаться выбранный индекс,
    # поэтому проверяю именно дневные ряды — входы и цели эксперимента.
    past_daily = cleaned[cleaned.InvoiceDate < cutoff].groupby(["Date", "StockCode"]).Quantity.sum()
    as_of_daily = as_of.groupby(["Date", "StockCode"]).Quantity.sum()
    pd.testing.assert_series_equal(past_daily, as_of_daily)
assert not (cleaned.Quantity >= 70000).any(), "Ошибочные гигантские заказы остались"
print("New cleaning: past history unchanged at all five cutoffs; giant cancelled orders removed.")
