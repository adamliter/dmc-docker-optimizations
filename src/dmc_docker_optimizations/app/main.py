# -*- mode: python; coding: utf-8; fill-column: 88; -*-
import logging
from contextlib import asynccontextmanager
from enum import IntEnum
from typing import Optional

import numpy as np
from fastapi import FastAPI
from onnxruntime import InferenceSession
from pydantic import BaseModel, field_serializer
from transformers import RobertaTokenizerFast

ORT_PROVIDERS = [
    ("CPUExecutionProvider", {}),
]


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


MAX_LENGTH: int = 512


def sigmoid(x: "np.ndarray") -> "np.ndarray":
    return 1.0 / (1.0 + np.exp(-x))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = {}
    app.state.models["ort_session"] = InferenceSession(
        ("model/model.onnx"),
        providers=ORT_PROVIDERS,
    )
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
        return_tensors="np",
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
    )

    _logger.info("Running through neural network")
    ort_inputs = {
        "input_ids": encoding["input_ids"],
        "attention_mask": encoding["attention_mask"],
    }

    logits = np.array(app.state.models["ort_session"].run(None, ort_inputs)).squeeze(
        axis=0
    )
    probs = sigmoid(logits)

    _logger.info("Probs are %(p)s", {"p": probs[0].tolist()})

    preds = np.argmax(probs)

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
