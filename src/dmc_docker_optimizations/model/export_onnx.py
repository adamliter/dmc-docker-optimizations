# -*- mode: python; coding: utf-8; fill-column: 88; -*-
from pathlib import Path

import torch
import typer
from typing_extensions import Annotated

from ..train import N_CLASSES
from .nn import AgNewsClassifier


def main(
    model_file_name: Annotated[
        Path, typer.Option(exists=True, readable=True, file_okay=True)
    ],
    model_onnx_file_out: Annotated[
        Path, typer.Option(exists=False, writable=True, file_okay=True)
    ],
    max_length: Annotated[int, typer.Option(default=...)],
    dropout_rate: Annotated[float, typer.Option(default=...)],
    hidden_size: Annotated[int, typer.Option(default=...)],
    model_name: Annotated[str, typer.Option(default=...)],
    freeze_bert_base: Annotated[bool, typer.Option(default=...)],
) -> None:
    model = AgNewsClassifier(
        n_classes=N_CLASSES,
        dropout_rate=dropout_rate,
        hidden_size=hidden_size,
        model_name=model_name,
        freeze_bert_base=freeze_bert_base,
    )
    model.load_state_dict(
        torch.load(model_file_name, weights_only=True, map_location="cpu")
    )

    model = model.eval()

    device = torch.device("cpu")
    model.to(device)

    sample_inputs = {
        "input_ids": torch.ones(1, max_length, dtype=torch.int64),
        "attention_mask": torch.ones(1, max_length, dtype=torch.int64),
    }

    model_onnx_file_out.parents[0].mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        args=tuple(sample_inputs.values()),
        f=model_onnx_file_out,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size"},
            "attention_mask": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )


if __name__ == "__main__":
    typer.run(main)
