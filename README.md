# Embedding Diversity Metrics in Deep Learning

> Bachelor's Final Project (TFG) — Mathematics / Computer Engineering

This repository contains the experimental code and written thesis developed for my undergraduate final project, which studies **diversity metrics applied to deep learning embeddings**. The theoretical foundation of the work includes a rigorous mathematical formalization of feedforward neural networks (from perceptron to multi-layer architectures), from which diversity metrics are defined and empirically evaluated.

The full thesis is available as a PDF in this repository.

---

## Overview

The core workflow is as follows:

1. **Modify** the model architecture and training hyperparameters in the relevant script.
2. **Run** the script — the dataset is loaded automatically (MNIST, CIFAR-100, or Fashion-MNIST), and the model is trained from scratch.
3. **Inspect** the output logs, which record the diversity metrics computed on the learned embeddings.

This design allows systematic comparison across configurations by varying one variable at a time and re-running the corresponding script.

---

## Datasets

| Dataset | Classes | Image size | Task |
|---|---|---|---|
| MNIST | 10 | 28×28 grayscale | Digit classification |
| Fashion-MNIST | 10 | 28×28 grayscale | Clothing classification |
| CIFAR-100 | 100 | 32×32 RGB | Fine-grained object classification |

---

## Repository Structure

```
embedding-diversity-metrics/
├── cifar100/
│   └── CIFAR100_automated_procedure.py
│   └── CIFAR100_procedure.ipynb
├── fashion/
│   └── FASHION_automated_procedure.py
│   └── FASHION_single_network_procedure.ipynb
├── mnist/
│   └── CIFAR100_automated_procedure.py
│   └── CIFAR100_procedure.ipynb
├── thesis.pdf                 # Full written thesis
└── README.md
```

---

## Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
