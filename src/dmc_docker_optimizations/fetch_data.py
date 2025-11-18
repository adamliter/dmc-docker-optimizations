# -*- mode: python; coding: utf-8; fill-column: 88; -*-
from pathlib import Path

import typer
from huggingface_hub import hf_hub_download
from typing_extensions import Annotated


def main(
    repo_id: Annotated[str, typer.Option(default=...)],
    train_file: Annotated[
        Path,
        typer.Option(
            default=...,
            file_okay=True,
            writable=True,
        ),
    ],
    test_file: Annotated[
        Path, typer.Option(default=..., file_okay=True, writable=True)
    ],
    local_dir: Annotated[Path, typer.Option()] = Path("."),
) -> None:
    """CLI command to fetch training data."""
    for f in (train_file, test_file):
        hf_hub_download(
            repo_id=repo_id, filename=str(f), repo_type="dataset", local_dir=local_dir
        )


if __name__ == "__main__":
    typer.run(main)
