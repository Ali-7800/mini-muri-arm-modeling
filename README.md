<div align='center'> <h1> MINI-MURI-arm-modeling </h1> </div>

MINI-MURI-arm-modeling is an *open-source* project containing a set of tools for modeling continuum arms using Cosserat rod theory with [PyElastica](https://github.com/GazzolaLab/PyElastica).

Visit [cosseratrods.org](https://www.cosseratrods.org/) to learn more about Elastica and Cosserat rod theory.

## Installation
1. Clone!

First **create the fork repository and clone** to your local machine.

2. Virtual python workspace: `conda`, `pyenv`, or `venv`.

We recommend using python version above 3.10.0.

```bash
conda create --name arm-modeling
conda activate arm-modeling
conda install python==3.10
```

3. Setup [`poetry`](https://python-poetry.org) and `dependencies`!

```bash
make poetry-download
make install
make pre-commit-install
```

If you are planning to contribute to the examples,
extra dependencies can be installed using `make install_examples_dependencies`.

For plotting videos, ffmpeg has to be installed:
```bash
$ conda install -c conda-forge ffmpeg
```
