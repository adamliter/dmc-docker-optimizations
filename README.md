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

## Git LFS and DVC

This repo uses `dvc` to define a data and model training pipeline. Ideally, we'd
also use it to track the data and trained models. However, because this a repo
for demonstration purposes without an actual S3 bucket or the like (because I'm
too cheap to pay for that), we will instead use Git LFS to track data and
trained model files. This requires that we set `cache` to `false` for the
artifacts defined in the `dvc.yaml` pipeline.

If you don't have Git LFS installed, then run:

``` sh
brew install git-lfs
```

And after you clone this repo, be sure to run:

``` sh
git lfs install
```

## Building the Docker image

``` sh
docker build -t dmc_docker_optimizations:no-dev-and-package-hygiene .
docker run -d -p 8080:8080 dmc_docker_optimizations:no-dev-and-package-hygiene
```

<!-- links -->
[meetup]: https://www.meetup.com/denver-mlops-community/events/311881081/
