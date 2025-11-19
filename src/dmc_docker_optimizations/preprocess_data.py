# -*- mode: python; coding: utf-8; fill-column: 88; -*-
from pathlib import Path

import polars as pl
import typer
from typing_extensions import Annotated


def main(
    train_file: Annotated[
        Path, typer.Option(default=..., file_okay=True, exists=True, readable=True)
    ],
    train_out: Annotated[
        Path,
        typer.Option(
            default=...,
            file_okay=True,
            exists=False,
            writable=True,
        ),
    ],
    val_out: Annotated[
        Path,
        typer.Option(
            default=...,
            file_okay=True,
            exists=False,
            writable=True,
        ),
    ],
    val_size: Annotated[float, typer.Option(default=...)],
) -> None:
    df = pl.read_parquet(train_file)

    train_df = df.sample(fraction=1.0 - val_size, seed=42)
    val_df = df.join(train_df, on=["text", "label"], how="anti")

    train_out.parents[0].mkdir(parents=True, exist_ok=True)
    val_out.parents[0].mkdir(parents=True, exist_ok=True)

    train_df.write_parquet(train_out)
    val_df.write_parquet(val_out)


if __name__ == "__main__":
    typer.run(main)
