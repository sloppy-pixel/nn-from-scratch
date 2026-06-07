# Neural Network from Scratch

A fully connected neural network built using only NumPy — no ML frameworks.

## What it does
- Trains on MNIST handwritten digit dataset
- Achieves ~97% test accuracy

## Architecture
- Input: 784 (28x28 pixels)
- Hidden: 128 -> 64 neurons (sigmoid)
- Output: 10 classes (softmax)

## Concepts implemented
- Forward propagation
- Backpropagation
- Mini-batch gradient descent
- Cross-entropy loss

## Setup
```bash
python -m venv venv
source venv/bin/activate
pip install numpy matplotlib
```

## Train
```bash
python train.py
```