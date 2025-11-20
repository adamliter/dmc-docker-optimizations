# -*- mode: python; coding: utf-8; fill-column: 88; -*-
import torch.nn as nn
from transformers import RobertaModel


class AgNewsClassifier(nn.Module):
    def __init__(
        self,
        n_classes: int,
        dropout_rate: float,
        hidden_size: int,
        model_name: str,
        freeze_bert_base: bool = True,
    ):
        super().__init__()

        self.n_classes: int = n_classes
        self.dropout_rate: float = dropout_rate
        self.hidden_size: int = hidden_size

        self.bert: "RobertaModel" = RobertaModel.from_pretrained(
            pretrained_model_name_or_path=model_name,
            return_dict=True,
        )
        if freeze_bert_base:
            for param in self.bert.parameters():
                param.requires_grad = False

        self.clf = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        logits = self.clf(outputs.pooler_output)
        return logits
