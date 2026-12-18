# csc-668

## Introduction

A fantasy-map generator, in the vein of [donjon's Fantasy World Generator](donjon.bin.sh/fantasy/world/) and [Azgaar's Fantasy Map Generator](https://azgaar.github.io/Fantasy-Map-Generator/). It uses a neural net selected via population neuroevolution.

## Examples

![Example 1](./examples/example-1.png)

![Example 2](./examples/example-2.png)

![Example 3](./examples/example-3.png)

## Prerequisites

The following Python packages are required:

- ipython
- numpy
- Pillow
- scikit-image
- scipy
- torch

With `pip`: `pip install ipython numpy Pillow scipy scikit-image torch`

With `uv`: `uv pip install ipython numpy Pillow scipy scikit-image torch`

## Usage

Simply run `main.py`. Configure the arguments passed to `run_population_neuroevolution_n_times` inside of `main` to your liking.