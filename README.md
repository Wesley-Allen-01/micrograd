# micrograd

A small, from-scratch autograd playground for scalar-valued computation graphs and tiny neural nets.

This project is heavily inspired by Andrej Karpathy's `micrograd`, especially the autograd engine and the general "build the core pieces yourself" approach:

[Karpathy's micrograd](https://github.com/karpathy/micrograd)

The code here keeps that same spirit, but pushes it a bit further for binary classification experiments in the notebook.

## What's in here

- `micrograd/engine.py`: the scalar `Value` class, operator overloading, and reverse-mode backprop
- `micrograd/nn.py`: a tiny neural net stack with `Module`, `Neuron`, `Layer`, and `MLP`
- `main.ipynb`: training experiments on `make_moons`, plus loss/accuracy plots and decision boundaries

## Where this extends the original autograd idea

Compared to the baseline micrograd-style setup, this repo adds a few pieces that make classification work more directly:

- `Value.log()` for differentiable logarithms
- `Value.softplus()` for a numerically clean logistic-style loss
- a notebook workflow built around binary classification instead of only toy expression graphs
- training experiments with learning-rate sweeps, decay, and optimizer-style updates

In practice, the main extension is that the scalar autograd engine is being used to train a real little classifier, not just to show gradients flowing through a handcrafted graph.

## Where this implementation is different

This is not a line-for-line recreation of Karpathy's version. A few notable differences:

- weights are initialized with `random.gauss(0, 0.02)` instead of a wider uniform-style init
- the network is used as a binary classifier with a `softplus(logit) - y * logit` loss
- the MLP call path returns lists of `Value`s, even for single-output models, so the notebook grabs the logit with `model(x)[0]`
- this version includes `log` and `softplus`, while the original micrograd examples lean more on ops like `tanh`
- the repo is centered around the notebook training workflow, plots, and decision-boundary visualization

## Usage examples

Build a tiny scalar graph and backprop through it:

```python
from micrograd.engine import Value

x = Value(2.0)
y = Value(-3.0)
z = x * y + x**2

z.backward()

print(z)       # Value(data=-2.0, grad=1)
print(x.grad)  # 1.0
print(y.grad)  # 2.0
```

Run a forward pass through a small MLP:

```python
from micrograd.engine import Value
from micrograd.nn import MLP

model = MLP(2, [4, 4, 1])
out = model([Value(0.5), Value(-1.2)])[0]

print(out)
```

Compute the binary-classification loss used in the notebook:

```python
from micrograd.engine import Value
from micrograd.nn import MLP

model = MLP(2, [16, 16, 1])
x = [Value(1.0), Value(-0.5)]
y = Value(1.0)

logit = model(x)[0]
loss = logit.softplus() - y * logit

model.zero_grad()
loss.backward()

print(loss)
print(model.parameters()[0].grad)
```
