# -*- mode: python; coding: utf-8; fill-column: 88; -*-
import logging
from contextlib import asynccontextmanager
from enum import IntEnum
from typing import Optional

import torch
from fastapi import FastAPI
from pydantic import BaseModel, field_serializer
from transformers import RobertaTokenizerFast

from ..model.nn import AgNewsClassifier
from ..train import N_CLASSES

_logger = logging.getLogger(__name__)


class ClassEnum(IntEnum):
    World = 0
    Sports = 1
    Business = 2
    Sci_Tech = 3


class AgClassificationInput(BaseModel):
    id: Optional[int]
    text: str


class AgClassificationOutput(BaseModel):
    prediction: ClassEnum

    @field_serializer("prediction")
    def serialize_group(self, prediction: ClassEnum, _info):
        if prediction.name == "Sci_Tech":
            return "Sci/Tech"
        else:
            return prediction.name


MODEL_NAME: str = "FacebookAI/roberta-base"
MAX_LENGTH: int = 512


@asynccontextmanager
async def lifespan(app: FastAPI):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.cuda.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    app.state.models = {}

    app.state.models["model"] = AgNewsClassifier(
        n_classes=N_CLASSES,
        dropout_rate=0.5,
        hidden_size=50,
        model_name=MODEL_NAME,
        freeze_bert_base=True,
    )
    app.state.models["model"].load_state_dict(
        torch.load("model/model.pt", weights_only=True, map_location="cpu")
    )
    app.state.models["model"].to(device)
    app.state.models["model"].eval()

    app.state.models["tokenizer"] = RobertaTokenizerFast.from_pretrained(
        "FacebookAI/roberta-base"
    )

    yield

    app.state.models.clear()


app = FastAPI(lifespan=lifespan)


@app.post("/api/v1/ag-classification")
async def predict(classification_input: AgClassificationInput):
    _logger.info("Tokenizing input")
    encoding = app.state.models["tokenizer"](
        text=classification_input.text,
        return_tensors="pt",
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
    )

    _logger.info("Running through neural network")
    logits = app.state.models["model"](
        input_ids=encoding["input_ids"], attention_mask=encoding["attention_mask"]
    )

    with torch.no_grad():
        probs = torch.sigmoid(logits)
        _, preds = torch.max(probs, dim=1)

    _logger.info("Probs are %(p)s", {"p": probs[0].tolist()})

    return AgClassificationOutput(prediction=ClassEnum(int(preds.item())))


def main(app: "FastAPI" = app) -> None:
    import argparse
    from logging import captureWarnings

    import uvicorn

    from . import LOGGING_CONFIG

    captureWarnings(True)
    logging.basicConfig(level="INFO")

    parser = argparse.ArgumentParser(description="Ag News Classifier")
    parser.add_argument(
        "--port", dest="port", default=8080, help="The port to run the server on."
    )
    parser.add_argument(
        "--host",
        dest="host",
        default="0.0.0.0",
        help="The host address for the server.",
    )

    args = parser.parse_args()

    uvicorn.run(
        app, host=str(args.host), port=int(args.port), log_config=LOGGING_CONFIG
    )
