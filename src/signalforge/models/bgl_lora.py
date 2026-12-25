"""Rung 5: fine-tune a small pretrained language model with LoRA.

The last hour of the log becomes a short text. The pretrained weights stay frozen; LoRA
adds small trainable matrices to each attention layer, so only a few percent are trained.
"""

import copy
import os

import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score

from signalforge.features.bgl_sequences import last_events
from signalforge.models.bgl_predict import Task

# Plain HTTPS download; the faster Xet protocol needs extra hosts and hangs without them.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def texts(steps: pl.DataFrame, ev: pl.DataFrame, names: dict[int, str], lookback: int):
    """Most recent events first, because long texts are cut at the end."""
    template = ev["template_id"].to_list()
    lines = ev["lines"].to_list()
    out = []
    ix = last_events(ev, steps["t"], lookback, 12)
    for row, since, day in zip(ix, steps["min_since_alert"], steps["episodes_24h"], strict=True):
        parts = [
            f"{names[template[i]].replace('<*>', '')[:60]} x{lines[i]}" for i in row[::-1] if i >= 0
        ]
        hours = "over a day" if since >= 1440 else f"{since / 60:.0f} hours"
        out.append(
            f"last alert {hours} ago. {day:.0f} incidents today. "
            + ("; ".join(parts) if parts else "no events")
        )
    return out


def _encode(tokenizer, texts_: list[str], max_tokens: int):
    return tokenizer(
        texts_, truncation=True, max_length=max_tokens, padding=True, return_tensors="pt"
    )


@torch.no_grad()
def predict(model, tokenizer, texts_: list[str], max_tokens: int) -> np.ndarray:
    """Quiet hours repeat, so each different text is scored once. Sorting by length keeps
    padding small."""
    model.eval()
    unique = sorted(set(texts_), key=len)
    score = {}
    for i in range(0, len(unique), 256):
        chunk = unique[i : i + 256]
        logits = model(**_encode(tokenizer, chunk, max_tokens)).logits
        score.update(zip(chunk, torch.softmax(logits, -1)[:, 1].tolist(), strict=True))
    return np.array([score[t] for t in texts_])


def train(task: Task, ev: pl.DataFrame, names: dict[int, str], lookback: int, cfg: dict, seed: int):
    from peft import (
        LoraConfig,
        TaskType,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )

    # This older checkpoint does not name its model type, so the BERT classes are explicit.
    from transformers import BertForSequenceClassification, BertTokenizerFast

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tokenizer = BertTokenizerFast.from_pretrained(cfg["base_model"], revision=cfg["revision"])
    model = BertForSequenceClassification.from_pretrained(
        cfg["base_model"], revision=cfg["revision"], num_labels=2
    )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=cfg["rank"],
            lora_alpha=cfg["alpha"],
            lora_dropout=0.1,
            target_modules=["query", "value"],
        ),
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    y = task.y("train")
    pos = np.flatnonzero(y)
    neg = rng.choice(np.flatnonzero(~y), cfg["negatives_per_positive"] * len(pos), replace=False)
    rows = np.sort(np.concatenate([pos, neg]))
    x_train = texts(task.parts["train"][rows], ev, names, lookback)
    y_train = torch.tensor(y[rows].astype(int))
    later = {s: texts(task.parts[s], ev, names, lookback) for s in ("validation", "test")}
    y_val = task.y("validation")

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg["learning_rate"]
    )
    history, best, best_scores, best_state = [], -1.0, {}, None
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        running = 0.0
        batches = torch.randperm(len(rows)).split(cfg["batch_size"])
        for b in batches:
            enc = _encode(tokenizer, [x_train[i] for i in b.tolist()], cfg["max_tokens"])
            loss = model(**enc, labels=y_train[b]).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            running += loss.item()
        val = predict(model, tokenizer, later["validation"], cfg["max_tokens"])
        pr = average_precision_score(y_val, val)
        history.append({"epoch": epoch, "loss": running / len(batches), "val_pr_auc": pr})
        print(history[-1], flush=True)
        if pr > best:
            best, best_scores = pr, {"validation": val}
            best_state = copy.deepcopy(get_peft_model_state_dict(model))
    set_peft_model_state_dict(model, best_state)
    best_scores["test"] = predict(model, tokenizer, later["test"], cfg["max_tokens"])
    info = {"trainable_parameters": trainable, "total_parameters": total, "examples": len(rows)}
    return model, best_scores, history, info
