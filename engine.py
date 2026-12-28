import math
import random

class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __radd__(self, other): return self + other

    def __neg__(self): return self * -1

    def __sub__(self, other): return self + (-other)

    def __rsub__(self, other): return other + (-self)

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __rmul__(self, other): return self * other

    def __pow__(self, power):
        out = Value(self.data ** power, (self,), f"**{power}")
        def _backward():
            self.grad += power * (self.data ** (power - 1)) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        x = self.data
        t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1) if abs(x) < 20 else (1 if x > 0 else -1)
        out = Value(t, (self,), "tanh")
        def _backward():
            self.grad += (1 - t*t) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0)

    def __call__(self, x):
        act = sum((wi*xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

class MLP:
    def __init__(self, nin, nouts):
        sizes = [nin] + list(nouts)
        self.layers = [Layer(sizes[i], sizes[i+1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
            if not isinstance(x, list):
                x = [x]
        return x[0]

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

def make_dataset(seed=7, n=120):
    random.seed(seed)
    xs, ys = [], []
    for _ in range(n):
        x1 = random.uniform(-1.5, 1.5)
        x2 = random.uniform(-1.5, 1.5)
        x3 = random.uniform(-1.5, 1.5)
        score = x1*x2 + 0.55*x2*x3 - 0.35*x1*x3
        xs.append([x1, x2, x3])
        ys.append(1.0 if score > 0 else -1.0)
    return xs, ys

def train_model(steps=100, learning_rate=0.08, seed=7):
    random.seed(seed)
    xs, ys = make_dataset(seed=seed)
    model = MLP(3, [4, 4, 1])
    history = []
    for step in range(steps):
        ypred = [model(x) for x in xs]
        loss = sum((yp - y)**2 for yp, y in zip(ypred, ys)) / len(ys)
        for p in model.parameters():
            p.grad = 0.0
        loss.backward()
        for p in model.parameters():
            p.data += -learning_rate * p.grad
        history.append(loss.data)
    predictions = [model(x).data for x in xs]
    accuracy = sum((1 if p >= 0 else -1) == y for p, y in zip(predictions, ys)) / len(ys)
    return model, xs, ys, history, predictions, accuracy

def layer_summary(model):
    rows = []
    for i, layer in enumerate(model.layers):
        rows.append({
            "Layer": i + 1,
            "Neurons": len(layer.neurons),
            "Inputs per neuron": len(layer.neurons[0].w),
            "Weights": sum(len(n.w) for n in layer.neurons),
            "Biases": len(layer.neurons),
            "Parameters": len(layer.parameters())
        })
    return rows
