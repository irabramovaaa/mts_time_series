"""
Функции для ДЗ 4: панель дневных рядов спроса по товарам, seasonal-naive baseline,
метрики вероятностного прогноза и графики.
"""
from __future__ import annotations

import urllib.request
import warnings
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Данные
# --------------------------------------------------------------------------------------
def load_online_retail(path: str | Path = "data/Online Retail.xlsx") -> pd.DataFrame:
    """Читает датасет Online Retail; если файла нет — скачивает его с UCI."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        zip_path, _ = urllib.request.urlretrieve("https://archive.ics.uci.edu/static/public/352/online+retail.zip",
                                                 path.parent / "online_retail.zip")
        zipfile.ZipFile(zip_path).extractall(path.parent)
    df = pd.read_excel(path, dtype={"InvoiceNo": str, "StockCode": str})
    df["StockCode"] = df["StockCode"].str.strip().str.upper()
    return df


def clean_sales(df: pd.DataFrame) -> pd.DataFrame:
    """
    Строки продаж товаров:
      * только настоящие товары: код начинается с пяти цифр (без почтовых сборов, ручных правок, подарочных карт);
      * без отмен и строк с нулевой или отрицательной ценой или количеством;
      * без продаж, отменённых в тот же календарный день: отмена с тем же покупателем,
        товаром и количеством убирает последнюю продажу перед ней. Так уходят ошибочные
        заказы на 74 и 81 тысячу штук, а поздние возвраты не меняют известную историю.
    """
    df = df[df["StockCode"].str.match(r"^\d{5}")]
    is_cancel = df["InvoiceNo"].str.startswith("C")
    sales = df[~is_cancel & (df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    cancels = df[is_cancel].dropna(subset=["CustomerID"])
    cancels = cancels.assign(Quantity=-cancels["Quantity"])[["CustomerID", "StockCode", "Quantity", "InvoiceDate"]]
    pairs = sales.dropna(subset=["CustomerID"]).reset_index().merge(
        cancels, on=["CustomerID", "StockCode", "Quantity"], suffixes=("", "_cancel"))
    same_day = pairs["InvoiceDate_cancel"].dt.normalize() == pairs["InvoiceDate"].dt.normalize()
    pairs = pairs[same_day & (pairs["InvoiceDate_cancel"] >= pairs["InvoiceDate"])].sort_values("InvoiceDate")
    cancelled = (pairs.groupby(["CustomerID", "StockCode", "Quantity", "InvoiceDate_cancel"]).tail(1)
                 .drop_duplicates("index")["index"])

    sales = sales.drop(index=cancelled).copy()
    sales["Date"] = sales["InvoiceDate"].dt.normalize()
    return sales


def build_panel(sales: pd.DataFrame) -> pd.DataFrame:
    """
    Панель дневных рядов: строки — календарные дни, столбцы — товары, значение — проданные штуки.
    Ряд товара начинается с его первой продажи: до неё NaN, после — 0 в дни без продаж.
    """
    daily = sales.groupby(["Date", "StockCode"])["Quantity"].sum().unstack()
    days = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    panel = daily.reindex(days).fillna(0.0)
    started = panel.gt(0).cummax()
    panel = panel.where(started)
    panel.index.name = "date"
    return panel


def forecast_origins(start: str, end: pd.Timestamp, horizon: int, step: int) -> list[pd.Timestamp]:
    """Первые дни прогнозов: от start с шагом step, пока прогноз на horizon дней помещается до end."""
    origins, o = [], pd.Timestamp(start)
    while o + pd.Timedelta(days=horizon - 1) <= end:
        origins.append(o)
        o += pd.Timedelta(days=step)
    return origins


def product_groups(panel: pd.DataFrame, work_days: pd.DatetimeIndex, train_end: pd.Timestamp,
                   min_sale_days: int, sparse_share: float, regular_share: float) -> pd.DataFrame:
    """
    Характеристики товаров по train и группа по регулярности спроса.
    Доля дней с продажами считается среди рабочих дней магазина, начиная с первой продажи товара:
    так новый товар не считается редким только потому, что появился поздно.
    """
    train = panel.loc[:train_end]
    train = train.loc[:, train.notna().any()]
    work = train.index.isin(work_days)
    sale_days = train.gt(0).sum()
    open_days = train[work].notna().sum()
    info = pd.DataFrame({
        "first_sale": train.apply(pd.Series.first_valid_index),
        "sale_days": sale_days,
        "share": sale_days / open_days,
        "mean_daily": train.mean(),
        "cv_nonzero": train[train > 0].std() / train[train > 0].mean(),
    })
    info = info[info["sale_days"] >= min_sale_days]
    info["group"] = pd.cut(info["share"], [0, sparse_share, regular_share, 1.0001], right=False,
                           labels=["редкие", "средние", "регулярные"])
    return info


def eligible_products(panel: pd.DataFrame, info: pd.DataFrame, origin: pd.Timestamp, recent: int) -> list[str]:
    """
    Товары, на которых оцениваем прогноз из точки origin: есть в train с достаточной историей
    и продавались хотя бы раз за последние recent дней до origin. Правило использует только прошлое.
    """
    last = panel.loc[origin - pd.Timedelta(days=recent):origin - pd.Timedelta(days=1), info.index]
    return list(last.columns[last.gt(0).any()])


# --------------------------------------------------------------------------------------
# Seasonal-naive baseline
# --------------------------------------------------------------------------------------
def seasonal_naive(panel: pd.DataFrame, origin: pd.Timestamp, products: list[str], horizon: int,
                   season: int, history: int) -> pd.DataFrame:
    """
    Вероятностный seasonal-naive с недельной сезонностью.
      P50: значение того же дня недели на последней известной неделе.
      P10, P90: P50 плюс 10-й и 90-й процентили ошибок такого же прогноза за последние history дней
      по этому товару. Для первой недели горизонта берутся ошибки прогноза на неделю вперёд
      (y_t − y_{t−7}), для второй — на две недели (y_t − y_{t−14}), поэтому интервал на второй неделе шире.
      Отрицательные значения обрезаются до 0.
    """
    hist = panel.loc[:origin - pd.Timedelta(days=1), products]
    recent = hist.iloc[-history:]
    rows = []
    for step in range(1, horizon + 1):
        weeks_back = (step - 1) // season + 1
        lag = season * weeks_back
        p50 = hist.iloc[len(hist) + step - 1 - lag]      # тот же день недели, последняя известная неделя
        lagged = hist.iloc[-history - lag:].shift(lag).iloc[lag:]
        errors = recent.values - lagged.values
        with warnings.catch_warnings():               # у товаров с короткой историей ошибок может не быть
            warnings.simplefilter("ignore", RuntimeWarning)
            p10 = np.nanquantile(errors, 0.1, axis=0)
            p90 = np.nanquantile(errors, 0.9, axis=0)
        rows.append(pd.DataFrame({
            "StockCode": products, "step": step, "date": origin + pd.Timedelta(days=step - 1),
            "P10": np.clip(p50.values + np.nan_to_num(p10), 0, None),
            "P50": p50.values,
            "P90": np.clip(p50.values + np.nan_to_num(p90), 0, None),
        }))
    out = pd.concat(rows, ignore_index=True)
    out[["P10", "P50", "P90"]] = np.sort(out[["P10", "P50", "P90"]].values, axis=1)   # на всякий случай P10 <= P50 <= P90
    return out


def add_actuals(forecasts: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Добавляет к прогнозам фактические продажи за тот же день."""
    actual = panel.stack().rename("actual")
    idx = pd.MultiIndex.from_arrays([forecasts["date"], forecasts["StockCode"]])
    return forecasts.assign(actual=actual.reindex(idx).values)


def closed_weekdays(work_days: pd.DatetimeIndex, train_end: pd.Timestamp) -> list[int]:
    """
    Дни недели (0 = понедельник), в которые магазин ни разу не работал в train.
    Это расписание известно заранее, поэтому в такие дни прогноз можно сразу ставить в ноль.
    """
    worked = set(work_days[work_days <= train_end].day_of_week)
    return [d for d in range(7) if d not in worked]


def zero_closed_days(forecasts: pd.DataFrame, weekdays: list[int]) -> pd.DataFrame:
    """Обнуляет P10, P50 и P90 в дни недели, когда магазин закрыт."""
    forecasts = forecasts.copy()
    closed = forecasts["date"].dt.day_of_week.isin(weekdays)
    forecasts.loc[closed, ["P10", "P50", "P90"]] = 0.0
    return forecasts


# --------------------------------------------------------------------------------------
# Метрики
# --------------------------------------------------------------------------------------
def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    """Pinball loss квантиля tau: штраф tau за недопрогноз и (1 − tau) за перепрогноз."""
    return np.maximum(tau * (y - q), (tau - 1) * (y - q))


def metrics(fc: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """
    Метрики по группам, усреднённые по всем товаро-дням, без округления для подбора модели:
      MAE P50; pinball loss для P10, P50, P90 и их среднее;
      coverage — доля фактов внутри [P10, P90] (в идеале 80 %); средняя ширина интервала.
    """
    y = fc["actual"].values
    d = fc.assign(
        mae=np.abs(y - fc["P50"]),
        pb10=pinball(y, fc["P10"].values, 0.1),
        pb50=pinball(y, fc["P50"].values, 0.5),
        pb90=pinball(y, fc["P90"].values, 0.9),
        covered=(y >= fc["P10"]) & (y <= fc["P90"]),
        width=fc["P90"] - fc["P10"],
    )
    g = d.groupby(by, sort=False, observed=True)
    out = pd.DataFrame({
        "MAE P50": g["mae"].mean(),
        "pinball P10": g["pb10"].mean(),
        "pinball P50": g["pb50"].mean(),
        "pinball P90": g["pb90"].mean(),
        "pinball ср.": (g["pb10"].mean() + g["pb50"].mean() + g["pb90"].mean()) / 3,
        "coverage, %": 100 * g["covered"].mean(),
        "ширина": g["width"].mean(),
        "товаро-дней": g.size(),
    })
    return out


# --------------------------------------------------------------------------------------
# Графики
# --------------------------------------------------------------------------------------
def plot_split(panel: pd.DataFrame, val_start: pd.Timestamp, test_start: pd.Timestamp,
               val_origins: list, test_origins: list) -> None:
    """Суммарные продажи всех товаров по дням и границы train, validation и test."""
    total = panel.sum(axis=1)
    fig, ax = plt.subplots(figsize=(14, 3.8))
    ax.plot(total.index, total.values, lw=0.8, color="tab:blue")
    ax.axvspan(val_start, test_start, color="tab:orange", alpha=0.15, label="validation")
    ax.axvspan(test_start, total.index.max(), color="tab:red", alpha=0.12, label="test")
    for i, o in enumerate(val_origins + test_origins):
        ax.axvline(o, color="gray", lw=0.8, ls="--", label="точки старта прогноза" if i == 0 else None)
    ax.set(title="Продажи всех товаров по дням и разбиение на выборки", xlabel="Дата", ylabel="шт.")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_examples(panel: pd.DataFrame, info: pd.DataFrame, codes: dict[str, str], title: str) -> None:
    """Дневные ряды нескольких товаров: {подпись группы: код товара}."""
    fig, axes = plt.subplots(len(codes), 1, figsize=(14, 2.6 * len(codes)), sharex=True)
    for ax, (label, code) in zip(axes, codes.items()):
        y = panel[code].dropna()
        ax.bar(y.index, y.values, width=1.0, color="tab:blue")
        ax.set_title(f"{label}: {code}, продажи в {info.loc[code, 'share']:.0%} рабочих дней train", fontsize=11)
        ax.set_ylabel("шт.")
        ax.grid(alpha=0.3)
    axes[0].figure.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_forecasts(panel: pd.DataFrame, forecasts: dict[str, pd.DataFrame], codes: dict[str, str],
                   origin: pd.Timestamp, history: int = 42) -> None:
    """
    Прогнозы из одной точки старта для нескольких товаров: история, факт, P50 и интервал P10–P90
    каждой модели. forecasts — {модель: таблица прогнозов}.
    """
    fig, axes = plt.subplots(len(codes), len(forecasts), figsize=(7 * len(forecasts), 3 * len(codes)),
                             sharex=True, squeeze=False)
    for i, (label, code) in enumerate(codes.items()):
        hist = panel.loc[origin - pd.Timedelta(days=history):origin - pd.Timedelta(days=1), code]
        for j, (model, fc) in enumerate(forecasts.items()):
            ax = axes[i, j]
            f = fc[(fc["origin"] == origin) & (fc["StockCode"] == code)]
            ax.plot(hist.index, hist.values, color="gray", lw=1, marker="o", ms=2, label="история")
            ax.plot(f["date"], f["actual"], color="black", lw=1.6, marker="o", ms=3, label="факт")
            ax.fill_between(f["date"], f["P10"], f["P90"], color=f"C{j}", alpha=0.25, label="P10–P90")
            ax.plot(f["date"], f["P50"], color=f"C{j}", lw=1.8, label="P50")
            ax.axvline(origin, color="gray", lw=0.8, ls=":")
            ax.set_title(f"{model}, {label}: {code}", fontsize=11)
            ax.grid(alpha=0.3)
            ax.tick_params(axis="x", rotation=30)
            if i == 0:
                ax.legend(loc="upper left", fontsize=8, ncol=2)
    plt.tight_layout()
    plt.show()
