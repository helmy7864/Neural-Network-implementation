# Neural Network from Scratch in Python

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

A neural network built from scratch with **NumPy** and object-oriented Python: linear layers, **ReLU** and **Sigmoid** activations, a mean squared error loss, and backpropagation with gradient descent. It is tested on the **Iris** and **Digits** (MNIST-style) datasets.

The design is generic: every layer has a `forward` and a `backward` method, so you can stack as many layers as you like.

Everything is in the notebook [`NN_Implementation.ipynb`](NN_Implementation.ipynb).

## Building blocks

| Component | Forward | Backward |
|---|---|---|
| `kaiming_uniform` | Initial weights drawn uniformly from ±√2·√(3 / fan_in) | – |
| `Layer` | Parent class; calling `layer(x)` runs `forward` | – |
| `Linear` | `X · W` | Returns `segma · Wᵀ` to the previous layer and updates `W -= rate · Xᵀ · segma` |
| `Segmoid` | `1 / (1 + e⁻ˣ)` | Multiplies the gradient by `s · (1 − s)` |
| `ReLU` | `max(x, 0)` | Passes the gradient only where the input was positive |
| `Loss` | Mean squared error | Gradient `−2 · (y − prediction) / n` |

## How training works

```mermaid
flowchart LR
    X[Input] --> L1[Linear] --> A1[Activation] --> L2[Linear] --> A2[Sigmoid] --> L3[Linear] --> A3[Sigmoid] --> O[Output]
    O --> LOSS[MSE loss]
    LOSS -. gradient .-> A3 -.-> L3 -.-> A2 -.-> L2 -.-> A1 -.-> L1
```

1. Split the data 80% / 20% into training and test sets, standardise the inputs and one-hot encode the labels.
2. For 1,000 epochs: run the forward pass through all layers, compute the loss and its gradient, then call `backward` on the layers in reverse order. Each `Linear` layer updates its own weights with its own learning rate.
3. Predict the class as the output neuron with the highest value and compute the accuracy.

## Experiments

| | Iris | Digits |
|---|---|---|
| Classes | 3 flower species | 10 digits (8×8 images) |
| Network | Linear(20) → Sigmoid → Linear(10) → Sigmoid → Linear(3) → Sigmoid | Linear(30) → ReLU → Linear(19) → Sigmoid → Linear(10) → Sigmoid |
| Learning rates (layers 1, 2, 3) | 0.1, 0.1, 0.1 | 0.5, 0.1, 0.3 |
| Final training loss | 0.066 | 0.062 |
| Training accuracy | 1.00 | 1.00 |
| Test accuracy | 1.00 | 0.75 |

Results as reported in the saved notebook outputs.

## Run it

```bash
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook NN_Implementation.ipynb
```

## References

- [Understanding Neural Networks: the math of neural networks in 3 equations](https://becominghuman.ai/understanding-neural-networks-2-the-math-of-neural-networks-in-3-equations-6085fd3f09df)
- [How to define a neural network as a mathematical function](https://towardsdatascience.com/how-to-define-a-neural-network-as-a-mathematical-function-f7b820cde3f)

## Author

Mohamed Helmy ElMalkh
