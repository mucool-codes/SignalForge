"""Rung 4: an LSTM reads the last hour of events in order. Each event is a learned template
vector (embedding) plus its count and age. The same summary features LightGBM sees are
added at the end, so the comparison asks one thing: does the order of events help?"""

import copy

import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from signalforge.features.bgl_sequences import last_events
from signalforge.models.bgl_predict import Task


class EventLSTM(nn.Module):
    def __init__(self, vocab: int, n_static: int, embedding: int, hidden: int, dropout: float):
        super().__init__()
        self.embed = nn.Embedding(vocab, embedding, padding_idx=0)
        self.lstm = nn.LSTM(embedding + 2, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden + n_static, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, ids, extra, static):
        out, _ = self.lstm(torch.cat([self.embed(ids), extra], dim=-1))
        return self.head(torch.cat([out[:, -1], static], dim=-1)).squeeze(-1)


def tensors(task: Task, ev: pl.DataFrame, lookback: int, size: int, train_end: str):
    """Event ids, (count, age) and scaled summary features per split."""
    seen = ev.filter(pl.col("ready") < pl.lit(train_end).str.to_datetime())["template_id"]
    ids = {t: i + 2 for i, t in enumerate(sorted(seen.unique()))}  # 0 = empty, 1 = new template
    code = np.array([ids.get(t, 1) for t in ev["template_id"]])
    lines = np.log1p(ev["lines"].to_numpy())
    ready = ev["ready"].dt.epoch("s").to_numpy()
    # Template counts are already in the sequence; keep only the summary columns.
    summary = [i for i, f in enumerate(task.features) if not f.startswith("tpl_")]
    scale = StandardScaler().fit(task.x("train")[:, summary])
    out = {}
    for split, df in task.parts.items():
        ix = last_events(ev, df["t"], lookback, size)
        on = ix >= 0
        age = (df["t"].dt.epoch("s").to_numpy()[:, None] - ready[ix]) / (lookback * 60)
        extra = np.stack([np.where(on, lines[ix], 0), np.where(on, age, 0)], axis=-1)
        static = np.clip(scale.transform(task.x(split)[:, summary]), -5, 5)
        out[split] = (
            torch.tensor(np.where(on, code[ix], 0)),
            torch.tensor(extra, dtype=torch.float32),
            torch.tensor(static, dtype=torch.float32),
        )
    return out, len(ids) + 2


@torch.no_grad()
def predict(model: nn.Module, data) -> np.ndarray:
    model.eval()
    parts = [model(*(d[i : i + 2048] for d in data)) for i in range(0, len(data[0]), 2048)]
    return torch.sigmoid(torch.cat(parts)).numpy()


def train(task: Task, ev: pl.DataFrame, lookback: int, cfg: dict, train_end: str, seed: int):
    """Train on the train months; stop when validation PR-AUC stops improving."""
    torch.manual_seed(seed)
    data, vocab = tensors(task, ev, lookback, cfg["max_events"], train_end)
    y = torch.tensor(task.y("train"), dtype=torch.float32)
    y_val = task.y("validation")
    model = EventLSTM(
        vocab, data["train"][2].shape[1], cfg["embedding"], cfg["hidden"], cfg["dropout"]
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    history, best, best_state, bad = [], -1.0, None, 0
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        total = 0.0
        for rows in torch.randperm(len(y)).split(cfg["batch_size"]):
            opt.zero_grad()
            loss = loss_fn(model(*(d[rows] for d in data["train"])), y[rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(rows)
        fit = average_precision_score(y.numpy(), predict(model, data["train"]))
        val = average_precision_score(y_val, predict(model, data["validation"]))
        history.append(
            {"epoch": epoch, "loss": total / len(y), "train_pr_auc": fit, "val_pr_auc": val}
        )
        if val > best:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    scores = {s: predict(model, data[s]) for s in ("validation", "test")}
    return model, scores, history
