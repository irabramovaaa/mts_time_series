"""
Глобальная квантильная LSTM для ДЗ 4: одна сеть на все товары, прогноз P10, P50, P90 на 14 дней вперёд.

Как устроена:
  * вход — последние context дней ряда, делённые на масштаб ряда (среднее за эти дни, не меньше 1),
    день недели каждого дня и логарифм масштаба. Деление на масштаб позволяет одной сети работать
    и с товарами по 2 штуки в день, и с товарами по 500;
  * LSTM читает историю, по последнему состоянию полносвязный слой сразу выдаёт 14 x 3 чисел;
  * квантили строятся монотонными: P10 = relu(a), P50 = P10 + softplus(b), P90 = P50 + softplus(c),
    поэтому они неотрицательны и не пересекаются, а P10 может быть ровно нулём;
  * функция потерь — pinball loss по трём квантилям, посчитанный в масштабированных единицах
    и умноженный на масштаб окна. Числитель соответствует сумме pinball в штуках;
    деление на сумму масштабов дополнительно нормирует градиенты батча.
    Без такого веса тысячи редких товаров перевешивают крупные, и сеть сводит P50 к нулю у всех.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn


class QuantileLSTM(nn.Module):
    def __init__(self, n_features: int, hidden: int, layers: int, dropout: float, horizon: int, n_quantiles: int):
        super().__init__()
        self.horizon, self.n_quantiles = horizon, n_quantiles
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, horizon * n_quantiles))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x)
        raw = self.head(h[-1]).view(-1, self.horizon, self.n_quantiles)
        # нижний квантиль через ReLU, чтобы он мог быть ровно нулём (у большинства товаров много дней без продаж),
        # остальные — нижний плюс положительные приращения, так квантили не пересекаются
        steps = torch.cat([nn.functional.relu(raw[..., :1]), nn.functional.softplus(raw[..., 1:])], dim=-1)
        return torch.cumsum(steps, dim=-1)


def make_inputs(values: np.ndarray, dates: pd.DatetimeIndex, ends: np.ndarray, series: np.ndarray,
                context: int) -> tuple[torch.Tensor, np.ndarray]:
    """
    Входы сети для окон истории: окно товара series[i] заканчивается днём ends[i] (включительно).
    Возвращает тензор (окна, context, признаки) и масштаб каждого окна.
    """
    idx = ends[:, None] + np.arange(-context + 1, 1)
    y = values[idx, series[:, None]]
    scale = np.maximum(np.nanmean(y, axis=1), 1.0)
    y = np.nan_to_num(y / scale[:, None])
    dow = np.eye(7)[dates.day_of_week.values[idx]]
    log_scale = np.repeat(np.log(scale)[:, None, None], context, axis=1)
    x = np.concatenate([y[..., None], dow, log_scale], axis=-1)
    return torch.tensor(x, dtype=torch.float32), scale


def training_windows(values: np.ndarray, fit_end: int, context: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Все пары (товар, последний день истории), где и история, и следующие horizon дней
    лежат внутри ряда товара и не позже fit_end (индекс последнего дня обучения).
    """
    started = ~np.isnan(values)
    ends, series = [], []
    for j in range(values.shape[1]):
        first = np.argmax(started[:, j])
        lo, hi = first + context - 1, fit_end - horizon
        if started[:, j].any() and hi >= lo:
            e = np.arange(lo, hi + 1)
            ends.append(e)
            series.append(np.full(len(e), j))
    return np.concatenate(ends), np.concatenate(series)


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, quantiles: torch.Tensor,
                 weights: torch.Tensor) -> torch.Tensor:
    """Средний pinball loss окна, взвешенный по окнам (вес = масштаб ряда)."""
    diff = target[..., None] - pred
    per_window = torch.maximum(quantiles * diff, (quantiles - 1) * diff).mean(dim=(1, 2))
    return (per_window * weights).sum() / weights.sum()


def predict(model: QuantileLSTM, panel: pd.DataFrame, origin: pd.Timestamp, products: list[str],
            context: int, horizon: int) -> pd.DataFrame:
    """Прогноз P10, P50, P90 на horizon дней с первого дня origin по истории до него."""
    values = panel[products].values
    end = panel.index.get_loc(origin) - 1
    x, scale = make_inputs(values, panel.index, np.full(len(products), end), np.arange(len(products)), context)
    model.eval()
    with torch.no_grad():
        q = model(x).numpy() * scale[:, None, None]
    steps = np.arange(1, horizon + 1)
    return pd.DataFrame({
        "StockCode": np.repeat(products, horizon),
        "step": np.tile(steps, len(products)),
        "date": np.tile(origin + pd.to_timedelta(steps - 1, unit="D"), len(products)),
        "P10": q[:, :, 0].ravel(), "P50": q[:, :, 1].ravel(), "P90": q[:, :, 2].ravel(),
    })


def train(panel: pd.DataFrame, fit_end: pd.Timestamp, cfg: dict, epochs: int | None = None,
          val_score=None, verbose: bool = True) -> tuple[QuantileLSTM, list[float]]:
    """
    Обучает сеть на окнах, которые целиком (история и 14 дней цели) лежат не позже fit_end.

    Если передана val_score(model) -> число, после каждой эпохи считается качество на validation,
    обучение останавливается, когда оно patience эпох подряд не улучшается, и возвращается
    лучшая по validation версия сети. Если передано epochs, сеть учится ровно столько эпох.
    """
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    context, horizon = cfg["context"], cfg["horizon"]
    values = panel.values
    ends, series = training_windows(values, panel.index.get_loc(fit_end), context, horizon)

    model = QuantileLSTM(9, cfg["hidden"], cfg["layers"], cfg["dropout"], horizon, len(cfg["quantiles"]))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    quantiles = torch.tensor(cfg["quantiles"], dtype=torch.float32)

    history, best, best_state, bad = [], np.inf, None, 0
    for epoch in range(epochs or cfg["max_epochs"]):
        model.train()
        pick = rng.choice(len(ends), size=min(cfg["windows_per_epoch"], len(ends)), replace=False)
        for b in range(0, len(pick), cfg["batch_size"]):
            k = pick[b:b + cfg["batch_size"]]
            x, scale = make_inputs(values, panel.index, ends[k], series[k], context)
            target_idx = ends[k][:, None] + np.arange(1, horizon + 1)
            target = torch.tensor(values[target_idx, series[k][:, None]] / scale[:, None], dtype=torch.float32)
            weights = torch.tensor(scale, dtype=torch.float32)
            loss = pinball_loss(model(x), target, quantiles, weights)
            opt.zero_grad()
            loss.backward()
            opt.step()

        if val_score is None:
            continue
        score = val_score(model)
        history.append(score)
        if verbose:
            print(f"эпоха {epoch + 1}: pinball на validation {score:.3f}")
        if score < best:
            best, best_state, bad = score, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history
