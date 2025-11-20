# -*- mode: python; coding: utf-8; fill-column: 88; -*-
from pathlib import Path

import polars as pl
import torch
import typer
from sklearn.metrics import accuracy_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import RobertaTokenizerFast, get_linear_schedule_with_warmup
from typing_extensions import Annotated

from .model.data import AgNewsClassificationDataset
from .model.nn import AgNewsClassifier

N_CLASSES: int = 4


def main(
    train_path: Annotated[
        Path, typer.Option(default=..., exists=True, readable=True, file_okay=True)
    ],
    val_path: Annotated[
        Path, typer.Option(default=..., exists=True, readable=True, file_okay=True)
    ],
    max_length: Annotated[int, typer.Option(default=...)],
    dropout_rate: Annotated[float, typer.Option(default=...)],
    hidden_size: Annotated[int, typer.Option(default=...)],
    model_name: Annotated[str, typer.Option(default=...)],
    freeze_bert_base: Annotated[bool, typer.Option(default=...)],
    batch_size: Annotated[int, typer.Option(default=...)],
    learning_rate: Annotated[float, typer.Option(default=...)],
    num_epochs: Annotated[int, typer.Option(default=...)],
    model_out_path: Annotated[
        Path, typer.Option(default=..., exists=False, file_okay=True, writable=True)
    ],
) -> None:
    tokenizer: "RobertaTokenizerFast" = RobertaTokenizerFast.from_pretrained(
        pretrained_model_name_or_path=model_name
    )

    train_df: "pl.DataFrame" = pl.read_parquet(train_path)
    val_df: "pl.DataFrame" = pl.read_parquet(val_path)

    train_dataset: "AgNewsClassificationDataset" = AgNewsClassificationDataset(
        texts=train_df["text"].to_list(),
        labels=train_df["label"].to_list(),
        tokenizer=tokenizer,
        max_length=max_length,
    )
    val_dataset: "AgNewsClassificationDataset" = AgNewsClassificationDataset(
        texts=val_df["text"].to_list(),
        labels=val_df["label"].to_list(),
        tokenizer=tokenizer,
        max_length=max_length,
    )

    train_dataloader: "DataLoader" = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    val_dataloader: "DataLoader" = DataLoader(val_dataset, batch_size=batch_size)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model = AgNewsClassifier(
        n_classes=N_CLASSES,
        dropout_rate=dropout_rate,
        hidden_size=hidden_size,
        model_name=model_name,
        freeze_bert_base=freeze_bert_base,
    )
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=learning_rate)
    total_steps = len(train_dataloader) * num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=total_steps
    )

    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}:\n")
        # train
        model.train()
        criterion = torch.nn.CrossEntropyLoss()
        for batch in train_dataloader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            logit_outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.sigmoid(logit_outputs)
            loss = criterion(probs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()

        # evaluate
        model.eval()
        predictions: list[int] = []
        actual_labels: list[int] = []
        with torch.no_grad():
            for batch in val_dataloader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)
                output_logits = model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
                probs = torch.sigmoid(output_logits)
                _, preds = torch.max(probs, dim=1)
                predictions.extend(preds.cpu().tolist())
                actual_labels.extend(labels.cpu().tolist())

        acc = accuracy_score(actual_labels, predictions)
        print(f"Validation Accuracy: {acc:.4f}")

    model_out_path.parents[0].mkdir(exist_ok=True, parents=True)
    torch.save(model.state_dict(), model_out_path)


if __name__ == "__main__":
    typer.run(main)
