# 🧠 NeuroForge
### From Mathematical Foundations to Artificial Intelligence — Building Neural Networks from Scratch

<p align="center">
  <strong>Understand the mathematics. Engineer the intelligence. Build from the ground up.</strong>
</p>

NeuroForge is a hands-on deep learning project focused on understanding the internal mechanics of artificial neural networks by building a complete **Multilayer Perceptron (MLP) from scratch using Python**.

Rather than relying on high-level deep learning frameworks, NeuroForge takes a ground-up approach to neural network engineering. It implements the fundamental components of learning systems, including a custom automatic differentiation engine, computational graphs, forward propagation, backpropagation, loss calculation, and gradient descent.

The goal is not simply to use a neural network, but to understand exactly what happens inside one — how neurons process information, how weights and biases influence predictions, how gradients flow backward through a computational graph, and how a model gradually improves through training.

To make these concepts easier to explore, the project also includes an interactive dashboard that brings the network's architecture, training process, predictions, parameters, and gradients together in one visual environment.

---

## 🚀 Project Highlights

- **Neural Network from Scratch:** A complete multilayer perceptron implemented using fundamental Python concepts.
- **Custom Autograd Engine:** A scalar-based automatic differentiation system built using a custom `Value` class.
- **Computational Graph:** Tracks mathematical operations and their dependencies to enable gradient calculation.
- **Forward Propagation:** Processes input features through multiple layers of neurons.
- **Backpropagation:** Implements the chain rule to calculate gradients and determine how parameters affect the loss.
- **Gradient Descent:** Optimizes model parameters through iterative updates.
- **Interactive Dashboard:** Visualizes network architecture, training performance, learned parameters, and gradients.
- **Training Analysis:** Explores how loss changes and how predictions compare with target values.

---

## 🏗️ Neural Network Architecture

NeuroForge implements a fully connected Multilayer Perceptron with the following architecture:

```text
             INPUT LAYER
              3 Neurons
                  |
                  ▼
             HIDDEN LAYER 1
              4 Neurons
                  |
                  ▼
             HIDDEN LAYER 2
              4 Neurons
                  |
                  ▼
             OUTPUT LAYER
              1 Neuron
```

**Architecture:** `3 → 4 → 4 → 1`

**Total trainable parameters:** `41`

| Layer | Weights | Biases | Parameters |
|---|---:|---:|---:|
| Hidden Layer 1 | 12 | 4 | 16 |
| Hidden Layer 2 | 16 | 4 | 20 |
| Output Layer | 4 | 1 | 5 |
| **Total** | **32** | **9** | **41** |

Every neuron maintains its own weights and bias. These parameters are initialized and progressively updated during training.

---

## ⚙️ How It Works

NeuroForge follows the fundamental learning pipeline of a neural network.

**01 — Data Input**

The model receives three numerical input features from a generated demonstration dataset.

**02 — Forward Propagation**

Inputs travel through the network. Each neuron calculates a weighted sum, adds its bias, and applies the `tanh` activation function.

**03 — Loss Calculation**

The model evaluates its predictions using Mean Squared Error (MSE), measuring the difference between predicted and target values.

**04 — Computational Graph**

Mathematical operations are recorded in a computational graph, allowing the system to track how values depend on one another.

**05 — Backpropagation**

Gradients are calculated by propagating derivatives backward through the computational graph using the chain rule.

**06 — Gradient Descent**

Weights and biases are updated using the calculated gradients to reduce the model's loss.

**07 — Training Visualization**

The dashboard displays training results, loss progression, predictions, learned weights, biases, and gradients.

---

## 🧮 Mathematics Behind the Network

**Neuron computation**

\[
y = \tanh\left(\sum_{i=1}^{n}w_ix_i+b\right)
\]

**Mean Squared Error**

\[
MSE = \frac{1}{N}\sum_{i=1}^{N}(\hat y_i-y_i)^2
\]

**Gradient Descent**

\[
w_{\text{new}}=w_{\text{old}}-\eta\frac{\partial L}{\partial w}
\]

These mathematical operations form the foundation of the custom learning engine.

---

## 📊 Interactive Dashboard

The project includes a Streamlit dashboard designed to make the internal behavior of the neural network easier to understand.

### Dashboard Sections

- **Overview:** Network architecture, neuron distribution, and parameter breakdown.
- **Loss & Predictions:** Training loss curve and prediction-versus-target analysis.
- **Weights & Biases:** Inspection of learned parameters across every layer.
- **Gradients:** Gradient values and their distribution after backpropagation.
- **How It Works:** An overview of the neural network's learning pipeline.

The dashboard also provides controls for adjusting the number of training steps and the learning rate.

---

## 🛠️ Technology Stack

| Technology | Application |
|---|---|
| Python | Core neural network implementation |
| Streamlit | Interactive dashboard |
| Pandas | Structured data presentation |
| Matplotlib | Data visualization and training plots |

**Implementation principle:** The neural network, computational graph, and automatic differentiation engine are implemented manually. PyTorch, TensorFlow, and external automatic differentiation libraries are not used.

---

## 📁 Project Structure

```text
NeuroForge/
│
├── app.py
│   └── Interactive Streamlit dashboard
│
├── engine.py
│   └── Custom autograd engine
│   └── Value class
│   └── Neuron, Layer and MLP
│   └── Dataset generation and training
│
├── requirements.txt
│   └── Project dependencies
│
├── README.md
│   └── Project documentation
│
└── .gitignore
    └── Git exclusion rules
```

---

## 💻 Installation & Setup

**Requirements**

- Python 3.9 or newer
- Visual Studio Code
- Internet connection for installing dependencies

**1. Clone the repository**

```bash
git clone <YOUR_REPOSITORY_URL>
```

**2. Navigate to the project directory**

```bash
cd NeuroForge
```

**3. Create a virtual environment**

```bash
python -m venv .venv
```

**4. Activate the environment**

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

**5. Install dependencies**

```bash
python -m pip install -r requirements.txt
```

**6. Launch the dashboard**

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

---

## 🎯 Learning Objectives

This project explores the fundamental concepts behind modern neural networks:

- Understanding the mathematical behavior of individual neurons.
- Learning how weights and biases influence network outputs.
- Implementing automatic differentiation from first principles.
- Understanding computational graphs and the chain rule.
- Building forward propagation and backpropagation manually.
- Exploring optimization through gradient descent.
- Observing how neural networks learn from training data.
- Connecting mathematical theory with practical implementation.

---

## 🔮 Future Development

NeuroForge is designed as a foundation for further experimentation and improvement.

Potential future enhancements include:

- Custom dataset uploads and preprocessing.
- Training and validation dataset separation.
- Additional activation and loss functions.
- Interactive neuron activation visualization.
- Step-by-step computational graph exploration.
- Model saving and loading.
- Training performance comparisons.
- More advanced neural network architectures.

---

## ⚠️ Project Scope

NeuroForge is an educational implementation intended to demonstrate the fundamentals of neural network training. It currently uses a synthetic three-feature classification dataset and a small MLP architecture.

It prioritizes understanding, transparency, and experimentation rather than production-level performance.

---

## 🌟 Final Thought

Artificial intelligence becomes much easier to understand when you stop treating neural networks as black boxes and start building the mechanisms behind them.

NeuroForge represents that approach: learning by implementing, experimenting, visualizing, and understanding every fundamental step.

**Built with curiosity, mathematics, and Python.**

*Don't just use neural networks. Understand how they learn.*
