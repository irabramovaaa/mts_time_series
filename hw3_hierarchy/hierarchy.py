"""
Функции для ДЗ 3: иерархические ряды продаж сумок и согласование прогнозов.

Иерархия: все сумки -> тип сумки (JUMBO BAG, LUNCH BAG, CHARLOTTE BAG) -> товары.
Листья — три самых продаваемых товара каждого типа до первой точки старта прогноза,
остальные товары типа объединены в лист «прочие».
Очистка данных и недельная сетка повторяют правила из ДЗ 1 и ДЗ 2.
"""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

# --------------------------------------------------------------------------------------
# Данные
# --------------------------------------------------------------------------------------
def load_online_retail(data_dir: str | Path = "data") -> pd.DataFrame:
    """Читает датасет Online Retail; если файла нет — скачивает его с UCI."""
    data_dir = Path(data_dir)
    xlsx_path = data_dir / "Online Retail.xlsx"
    if not xlsx_path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        zip_path, _ = urllib.request.urlretrieve("https://archive.ics.uci.edu/static/public/352/online+retail.zip",
                                               data_dir / "online_retail.zip")
        zipfile.ZipFile(zip_path).extractall(data_dir)

    df = pd.read_excel(xlsx_path, dtype={"InvoiceNo": str, "StockCode": str})
    df["StockCode"] = df["StockCode"].str.strip().str.upper()
    return df


def clean_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Продажи без отмен и строк с нулевой ценой или количеством (как в ДЗ 1)."""
    sales = df[~df["InvoiceNo"].str.startswith("C") & (df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    sales["Date"] = sales["InvoiceDate"].dt.normalize()
    return sales


def product_types(sales: pd.DataFrame) -> pd.Series:
    """
    Тип сумки для каждого кода товара по его описанию (самому частому, если их несколько).
    Возвращает Series: StockCode -> тип; товары не из трёх типов в неё не попадают.
    """
    desc = sales.groupby("StockCode")["Description"].agg(lambda s: s.mode().iat[0] if s.notna().any() else "")
    types = desc.str.extract("(JUMBO BAG|LUNCH BAG|CHARLOTTE BAG)")[0].dropna()
    types.name = "type"
    return types


def weekly_grid(sales: pd.DataFrame) -> pd.DatetimeIndex:
    """
    Недели (пн–вс, метка — воскресенье), которые идут в анализ: без неполных недель
    на краях данных и без недель, когда магазин не работал ни дня (как в ДЗ 2).
    """
    days = pd.DatetimeIndex(sales["Date"].unique())
    start, end = days.min(), days.max()
    work_days = pd.Series(1, index=days).resample("W-SUN").sum()
    weeks = work_days.index
    full = (weeks - pd.Timedelta(days=6) >= start) & (weeks <= end)
    return weeks[full & (work_days.values > 0)]


def choose_leaves(sales: pd.DataFrame, types: pd.Series, cutoff: pd.Timestamp, n: int = 3) -> dict[str, list[str]]:
    """
    Для каждого типа выбирает n самых продаваемых товаров по данным ДО cutoff
    (первая точка старта прогноза), чтобы выбор листьев не использовал тестовый период.
    Типы идут по убыванию продаж, в этом же порядке они будут в иерархии.
    """
    train = sales[(sales["Date"] < cutoff) & sales["StockCode"].isin(types.index)]
    qty = train.groupby("StockCode")["Quantity"].sum()
    qty_type = types.reindex(qty.index)
    order = qty.groupby(qty_type).sum().sort_values(ascending=False).index
    return {t: list(qty[qty_type == t].nlargest(n).index) for t in order}




def build_bottom_series(sales: pd.DataFrame, types: pd.Series, leaves: dict[str, list[str]],
                        weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Недельные продажи (шт.) для всех листьев иерархии: выбранные товары и «прочие» каждого типа.
    Строки — недели из weekly_grid, столбцы — листья. Недели без продаж листа = 0.
    """
    bags = sales[sales["StockCode"].isin(types.index)].copy()
    bags["type"] = bags["StockCode"].map(types)
    is_leaf = bags.apply(lambda r: r["StockCode"] in leaves[r["type"]], axis=1)
    bags["leaf"] = np.where(is_leaf, bags["type"] + ": " + bags["StockCode"], bags["type"] + ": прочие")

    weekly = bags.groupby(["leaf", pd.Grouper(key="Date", freq="W-SUN")])["Quantity"].sum().unstack(0)
    order = [f"{t}: {c}" for t in leaves for c in leaves[t] + ["прочие"]]
    weekly = weekly.reindex(index=weeks, columns=order).fillna(0.0)
    weekly.index.name = "week"
    return weekly


# --------------------------------------------------------------------------------------
# Иерархия
# --------------------------------------------------------------------------------------
def summing_matrix(bottom_cols: list[str]) -> pd.DataFrame:
    """
    Матрица суммирования S (узлы x листья): y_t = S b_t.
    Строки: итог, типы сумок, затем сами листья (единичная матрица).
    """
    product_types = list(dict.fromkeys(c.split(":")[0] for c in bottom_cols))
    nodes = ["Все сумки"] + product_types + list(bottom_cols)
    S = pd.DataFrame(0, index=nodes, columns=bottom_cols)
    S.loc["Все сумки"] = 1
    for t in product_types:
        S.loc[t, [c for c in bottom_cols if c.startswith(t + ":")]] = 1
    for c in bottom_cols:
        S.loc[c, c] = 1
    return S




def parents(S: pd.DataFrame) -> pd.Series:
    """Родитель каждого узла: у типа — итог, у листа — его тип, у итога родителя нет."""
    total = S.index[0]
    return pd.Series({n: "" if n == total else n.split(":")[0] if n in S.columns else total for n in S.index})




def incoherence(F: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    """
    Расхождение «родитель − сумма его детей» в каждой строке F для каждого родителя.
    F — ряды или прогнозы (столбцы — узлы). У согласованных данных все значения равны 0.
    """
    p = parents(S)
    return pd.DataFrame({par: F[par] - F[p.index[p == par]].sum(axis=1) for par in p.unique() if par})


def check_against_transactions(Y: pd.DataFrame, sales: pd.DataFrame, types: pd.Series) -> pd.Series:
    """
    Независимая проверка: продажи типов и итога считаются напрямую из транзакций
    (без матрицы S) и сравниваются с рядами узлов. Возвращает максимальное расхождение по неделям.
    """
    bags = sales[sales["StockCode"].isin(types.index)].assign(type=lambda d: d["StockCode"].map(types))
    week = pd.Grouper(key="Date", freq="W-SUN")
    direct = bags.groupby(["type", week])["Quantity"].sum().unstack(0)
    direct[Y.columns[0]] = bags.groupby(week)["Quantity"].sum()
    direct = direct.reindex(Y.index).fillna(0.0)
    return (Y[direct.columns] - direct).abs().max().rename("макс. расхождение с транзакциями")


def check_index(Y: pd.DataFrame) -> pd.Series:
    """Проверка временного индекса: порядок, уникальность, пропуски, шаг между неделями."""
    steps = Y.index.to_series().diff().dropna()
    return pd.Series({
        "недель": len(Y),
        "начало": Y.index.min().date(),
        "конец": Y.index.max().date(),
        "даты по возрастанию": Y.index.is_monotonic_increasing,
        "даты уникальны": Y.index.is_unique,
        "все метки — воскресенья": bool((Y.index.dayofweek == 6).all()),
        "пропусков (NaN)": int(Y.isna().sum().sum()),
        "отрицательных значений": int((Y < 0).sum().sum()),
        "типичный шаг": steps.mode().iat[0],
        "макс. шаг": steps.max(),
    })


def describe_hierarchy(Y: pd.DataFrame, S: pd.DataFrame, types: pd.Series,
                       leaves: dict[str, list[str]], sales: pd.DataFrame) -> pd.DataFrame:
    """Таблица узлов: уровень, родитель, число товаров, продажи и доля в родителе."""
    p = parents(S)
    desc = sales.groupby("StockCode")["Description"].agg(lambda s: s.mode().iat[0])
    rows = []
    for node in S.index:
        parent = p[node]
        if not parent:
            n_products, name = len(types), "все три типа"
        elif parent == S.index[0]:
            n_products, name = int((types == node).sum()), "тип сумки"
        elif node.endswith("прочие"):
            t = parent
            n_products, name = int((types == t).sum()) - len(leaves[t]), "остальные товары типа"
        else:
            n_products, name = 1, desc[node.split(": ")[1]].strip()
        rows.append({
            "узел": node, "родитель": parent,
            "описание": name, "товаров": n_products,
            "продано, шт.": int(Y[node].sum()),
            "доля в родителе, %": round(100 * Y[node].sum() / Y[parent].sum(), 1) if parent else 100.0,
            "ср. в неделю": round(Y[node].mean()),
            "CV": round(Y[node].std() / Y[node].mean(), 2),
            "недель без продаж": int((Y[node] == 0).sum()),
        })
    return pd.DataFrame(rows).set_index("узел")


# --------------------------------------------------------------------------------------
# Базовые прогнозы
# Модели из ДЗ 2: ETS с затухающим трендом и SARIMA(1,0,0) с линейным трендом, обе на log1p(y).
# Кроме прогноза функции возвращают остатки на обучающей части: по ним потом
# оцениваются веса при согласовании.
# --------------------------------------------------------------------------------------


def forecast_ets(train: pd.Series, h: int) -> tuple[np.ndarray, np.ndarray]:
    model = ExponentialSmoothing(np.log1p(train.values), trend="add", damped_trend=True,
                                 initialization_method="estimated").fit()
    return np.clip(np.expm1(model.forecast(h)), 0, None), train.values - np.expm1(model.fittedvalues)


def forecast_sarima(train: pd.Series, h: int) -> tuple[np.ndarray, np.ndarray]:
    model = SARIMAX(np.log1p(train.values), order=(1, 0, 0), trend="ct").fit(disp=False)
    return np.clip(np.expm1(model.forecast(h)), 0, None), train.values - np.expm1(model.fittedvalues)


def backtest_hierarchy(Y: pd.DataFrame, models: dict, horizon: int, n_origins: int):
    """
    Независимые прогнозы для каждого узла иерархии со скользящим началом прогноза, как в ДЗ 2:
    в каждой точке старта модель обучается только на неделях до неё и прогнозирует horizon недель.

    Возвращает:
      forecasts — длинная таблица: точка старта, модель, узел, шаг, дата, факт, прогноз;
      residuals — словарь {(точка старта, модель): остатки на обучении, недели x узлы}.
    """
    n = len(Y)
    parts, residuals = [], {}
    for o in [n - horizon - k for k in reversed(range(n_origins))]:
        train, test = Y.iloc[:o], Y.iloc[o:o + horizon]
        for name, model in models.items():
            res = {}
            for node in Y.columns:
                pred, res[node] = model(train[node], horizon)
                parts.append(pd.DataFrame({
                    "origin": test.index[0], "model": name, "node": node,
                    "step": np.arange(1, horizon + 1), "date": test.index,
                    "actual": test[node].values, "forecast": pred,
                }))
            residuals[(test.index[0], name)] = pd.DataFrame(res, index=train.index)
    return pd.concat(parts, ignore_index=True), residuals


def to_wide(forecasts: pd.DataFrame, column: str = "forecast") -> pd.DataFrame:
    """Прогнозы в виде матрицы: строки — (модель, точка старта, шаг), столбцы — узлы."""
    nodes = list(forecasts["node"].unique())
    wide = forecasts.pivot_table(index=["model", "origin", "step", "date"], columns="node", values=column, sort=False)
    return wide[nodes]


def metrics(forecasts: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """MAE, RMSE (в штуках) и WAPE (в %) по группам, ошибки всех шагов и точек старта вместе."""
    err = forecasts["forecast"] - forecasts["actual"]
    g = forecasts.assign(abs_err=err.abs(), sq_err=err ** 2).groupby(by, sort=False)
    return pd.DataFrame({
        "MAE": g["abs_err"].mean(),
        "RMSE": np.sqrt(g["sq_err"].mean()),
        "WAPE, %": 100 * g["abs_err"].sum() / g["actual"].sum(),
    }).round(1)




# --------------------------------------------------------------------------------------
# Согласование
# Согласованный прогноз всех узлов: y~ = S G y^, где y^ — базовые прогнозы всех 16 узлов,
# а G (листья x узлы) задаёт метод. Для каждой точки старта G строится только по данным
# до неё: доли для top-down по обучающей части ряда, веса WLS и MinT по остаткам на обучении.
# --------------------------------------------------------------------------------------
def shrink_covariance(E: np.ndarray) -> np.ndarray:
    """
    Ковариация остатков со сжатием к диагонали (Schäfer, Strimmer). Остатков около 40
    на 16 рядов, и выборочная ковариация оценивается плохо, поэтому внедиагональные
    элементы уменьшаются тем сильнее, чем больше их разброс.
    """
    n = len(E)
    cov = E.T @ E / n
    sd = np.sqrt(np.diag(cov))
    X = E / sd
    corr = X.T @ X / n
    var_corr = (((X ** 2).T @ (X ** 2)) - n * corr ** 2) / (n * (n - 1))
    off = ~np.eye(len(cov), dtype=bool)
    lam = np.clip(var_corr[off].sum() / (corr[off] ** 2).sum(), 0, 1)
    return lam * np.diag(np.diag(cov)) + (1 - lam) * cov


def reconciliation_matrix(S: pd.DataFrame, method: str, train: pd.DataFrame, resid: pd.DataFrame) -> np.ndarray:
    """
    Матрица G для метода:
      bottom-up — берутся прогнозы листьев, остальные прогнозы не используются;
      top-down  — прогноз итога делится между листьями по их долям в продажах на обучении;
      OLS, WLS, MinT — b~ = (S' W^-1 S)^-1 S' W^-1 y^, где W единичная (OLS), диагональ
      дисперсий остатков (WLS) или вся ковариация остатков со сжатием (MinT).
    """
    n_nodes, n_leaves = S.shape
    G = np.zeros((n_leaves, n_nodes))
    if method == "bottom-up":
        G[:, S.index.get_indexer(S.columns)] = np.eye(n_leaves)
        return G
    if method == "top-down":
        G[:, 0] = train[S.columns].sum() / train[S.index[0]].sum()
        return G
    W = {"OLS": lambda: np.eye(n_nodes),
         "WLS": lambda: np.diag(resid.var().values),
         "MinT": lambda: shrink_covariance(resid.values)}[method]()
    S_ = S.values.astype(float)
    WinvS = np.linalg.solve(W, S_)
    return np.linalg.solve(S_.T @ WinvS, WinvS.T)


def reconcile(F: pd.DataFrame, S: pd.DataFrame, method: str, Y: pd.DataFrame, residuals: dict) -> pd.DataFrame:
    """
    Согласует базовые прогнозы F (строки: модель, точка старта, шаг; столбцы: узлы).
    Для каждой модели и точки старта своя матрица G по данным до этой точки.
    """
    parts = []
    for (model, origin), f in F[S.index].groupby(level=["model", "origin"], sort=False):
        train = Y[Y.index < origin]
        resid = residuals[(origin, model)].iloc[1:]   # первый остаток SARIMA не информативен
        G = reconciliation_matrix(S, method, train, resid)
        parts.append(pd.DataFrame(f.values @ G.T @ S.values.T, index=f.index, columns=S.index))
    return pd.concat(parts)


# --------------------------------------------------------------------------------------
# Графики
# --------------------------------------------------------------------------------------
def plot_levels(Y: pd.DataFrame, S: pd.DataFrame, title: str) -> None:
    """Ряды по уровням: итог, типы сумок и листья каждого типа."""
    p = parents(S)
    total, product_types = S.index[0], list(p.index[p == S.index[0]])
    fig, axes = plt.subplots(2 + len(product_types), 1, figsize=(14, 4 + 3.2 * (1 + len(product_types))),
                             sharex=True)
    axes[0].plot(Y.index, Y[total], color="black", marker="o", ms=3, label=total)
    axes[0].set_title(f"{title}: уровень 0, итог")
    for t in product_types:
        axes[1].plot(Y.index, Y[t], marker="o", ms=3, label=t)
    axes[1].set_title(f"{title}: уровень 1, типы сумок")
    for ax, t in zip(axes[2:], product_types):
        for leaf in p.index[p == t]:
            ax.plot(Y.index, Y[leaf], marker="o", ms=2.5, lw=1.2, label=leaf.split(": ")[1])
        ax.set_title(f"{title}: уровень 2, товары {t}")
    for ax in axes:
        ax.set_ylabel("Продажи, шт.")
        ax.legend(loc="upper left", ncol=4)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Неделя")
    plt.tight_layout()
    plt.show()


def plot_shares(Y: pd.DataFrame, S: pd.DataFrame, title: str) -> None:
    """Доли детей в родителе по неделям (накопленная площадь) для каждого типа сумки."""
    p = parents(S)
    product_types = list(p.index[p == S.index[0]])
    fig, axes = plt.subplots(1, len(product_types), figsize=(15, 4), sharey=True)
    for ax, t in zip(axes, product_types):
        children = list(p.index[p == t])
        shares = Y[children].div(Y[t], axis=0) * 100
        ax.stackplot(shares.index, shares.T.values, labels=[c.split(": ")[1] for c in children], alpha=0.85)
        ax.set(title=f"{title}: {t}", xlabel="Неделя", ylabel="Доля в типе, %")
        ax.set_ylim(0, 100)
        ax.legend(loc="lower left", fontsize=8)
        ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.show()


def plot_product_ranking(sales: pd.DataFrame, types: pd.Series, leaves: dict[str, list[str]],
                         cutoff: pd.Timestamp) -> None:
    """Продажи всех товаров каждого типа до cutoff по убыванию; товары-листья выделены цветом."""
    train = sales[(sales["Date"] < cutoff) & sales["StockCode"].isin(types.index)]
    qty = train.groupby("StockCode")["Quantity"].sum()
    fig, axes = plt.subplots(1, len(leaves), figsize=(15, 4), sharey=True)
    for ax, (t, codes) in zip(axes, leaves.items()):
        q = qty[types.reindex(qty.index) == t].sort_values(ascending=False)
        ax.bar(range(len(q)), q.values, color=["tab:blue" if c in codes else "lightgray" for c in q.index])
        ax.set_xticks(range(len(q)), q.index, rotation=90, fontsize=7)
        ax.set(title=f"{t}: {len(q)} товаров до первой точки старта", ylabel="Продано до первой точки старта, шт.")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color="tab:blue"), plt.Rectangle((0, 0), 1, 1, color="lightgray")],
                   labels=["отдельный лист", "в листе «прочие»"], loc="upper right")
    plt.tight_layout()
    plt.show()


def plot_other_composition(sales: pd.DataFrame, types: pd.Series, leaves: dict[str, list[str]],
                           weeks: pd.DatetimeIndex) -> None:
    """
    Недельные продажи листа «прочие» каждого типа, разложенные по тому, когда товар
    впервые появился в продажах.
    """
    bags = sales[sales["StockCode"].isin(types.index)]
    first_sale = bags.groupby("StockCode")["Date"].min()
    waves = pd.cut(first_sale, bins=pd.to_datetime(["2010-01-01", "2011-01-01", "2011-06-01", "2011-10-01", "2012-01-01"]),
                   labels=["с начала данных", "новинки апреля–мая 2011", "рождественские серии, июнь 2011",
                           "новинки октября–ноября 2011"], right=False)
    fig, axes = plt.subplots(1, len(leaves), figsize=(15, 4), sharey=True)
    for ax, (t, codes) in zip(axes, leaves.items()):
        other = bags[(bags["StockCode"].map(types) == t) & ~bags["StockCode"].isin(codes)]
        weekly = (other.assign(wave=other["StockCode"].map(waves))
                  .groupby(["wave", pd.Grouper(key="Date", freq="W-SUN")], observed=False)["Quantity"].sum()
                  .unstack(0).reindex(index=weeks, columns=waves.cat.categories).fillna(0))
        ax.stackplot(weekly.index, weekly.T.values, labels=weekly.columns, alpha=0.85)
        ax.set(title=f"{t}: прочие", xlabel="Неделя", ylabel="Продажи, шт.")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.show()

def plot_incoherence(wide: pd.DataFrame, actual: pd.DataFrame, S: pd.DataFrame, model: str, title: str) -> None:
    """
    Прогнозы итога из последней точки старта: прямой прогноз итога, сумма прогнозов типов
    и сумма прогнозов листьев. У согласованных прогнозов все три линии совпадают.
    """
    last = wide.loc[model].index.get_level_values("origin").max()
    f, a = wide.loc[(model, last)], actual.loc[(model, last)]
    dates = f.index.get_level_values("date")
    p, total = parents(S), S.index[0]
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(dates, a[total], color="black", lw=2, marker="o", ms=3, label="факт")
    ax.plot(dates, f[total], marker="o", ms=3, label="прогноз итога")
    ax.plot(dates, f[p.index[p == total]].sum(axis=1), marker="o", ms=3, label="сумма прогнозов типов")
    ax.plot(dates, f[S.columns].sum(axis=1), marker="o", ms=3, label="сумма прогнозов листьев")
    ax.set(title=f"{title}, {model}", xlabel="Неделя", ylabel="Продажи, шт.")
    ax.legend(loc="lower right", ncol=4)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_wape_by_level(wape_levels: pd.DataFrame, title: str) -> None:
    """WAPE по уровням иерархии для каждого метода, отдельный график на каждую базовую модель."""
    models = list(wape_levels.columns.get_level_values("model").unique())
    methods = list(wape_levels.index)
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 4), sharey=True)
    width = 0.8 / len(methods)
    for ax, model in zip(np.atleast_1d(axes), models):
        sub = wape_levels[model]
        x = np.arange(len(sub.columns))
        for i, method in enumerate(methods):
            ax.bar(x + (i - (len(methods) - 1) / 2) * width, sub.loc[method], width * 0.9,
                   color=f"C{i}", label=method)
        ax.set_xticks(x, ["итог", "типы", "листья"])
        ax.set(title=f"{title}, {model}", ylabel="WAPE, %")
        ax.grid(axis="y", alpha=0.3)
    np.atleast_1d(axes)[0].legend(loc="upper left", ncol=3, fontsize=9)
    plt.tight_layout()
    plt.show()


def plot_reconciled(Y: pd.DataFrame, forecasts: dict, nodes: list[str], model: str, title: str,
                    history: int = 12) -> None:
    """
    Прогнозы из последней точки старта для нескольких узлов: факт, базовый прогноз
    и согласованные прогнозы. forecasts — {метод: матрица прогнозов, как у to_wide}.
    """
    fig, axes = plt.subplots(len(nodes), 1, figsize=(14, 3.6 * len(nodes)))
    for ax, node in zip(np.atleast_1d(axes), nodes):
        for i, (method, F) in enumerate(forecasts.items()):
            last = F.loc[model].index.get_level_values("origin").max()
            f = F.loc[(model, last), node]
            ax.plot(f.index.get_level_values("date"), f.values, color=f"C{i}", marker="o", ms=3,
                    lw=2.2 if i == 0 else 1.4, ls="--" if i == 0 else "-", label=method)
        hist = Y.loc[Y.index >= last - pd.Timedelta(weeks=history), node]
        ax.plot(hist.index, hist.values, color="black", lw=1.8, marker="o", ms=3, label="факт")
        ax.axvline(last, color="gray", lw=0.8, ls=":")
        ax.set(title=f"{title}: {node}, {model}", ylabel="Продажи, шт.")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", ncol=6, fontsize=9)
    np.atleast_1d(axes)[-1].set_xlabel("Неделя")
    plt.tight_layout()
    plt.show()
