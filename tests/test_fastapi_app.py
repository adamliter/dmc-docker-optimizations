# -*- mode: python; coding: utf-8; fill-column: 88; -*-

import pytest
from fastapi.testclient import TestClient

from dmc_docker_optimizations.app.main import ClassEnum, app


@pytest.mark.parametrize(
    ("input_text", "expected_label"),
    [
        ("This is a news story about business and money.", 2),
        ("The Wall Street Journal discussed quarterly earning reports.", 2),
    ],
)
def test_predict(input_text, expected_label):
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ag-classification", json={"id": 0, "text": input_text}
        )

    assert response.status_code == 200

    assert response.json() == {"prediction": ClassEnum(expected_label).name}
