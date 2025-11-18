<!-- -*- mode: gfm; coding: utf-8; fill-column: 80; -*- -->
# Optimizing Docker Images for ML Model Deployments

This repo contains code for a talk, "Optimizing Docker Images for ML Model
Deployments", given at the [2025-11-20 Denver MLOps Community meetup][meetup].

## Environment setup

If you don't have `uv` installed, then:

``` sh
brew install uv
```

Then install the dependencies:

``` sh
uv sync --managed-python
```

Make sure that you also configure `pre-commit`:

``` sh
uv run pre-commit install
```


<!-- links -->
[meetup]: https://www.meetup.com/denver-mlops-community/events/311881081/
