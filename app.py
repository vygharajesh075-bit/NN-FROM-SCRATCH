import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from engine import train_model, layer_summary

st.set_page_config(page_title="NeuroForge | From-Scratch Neural Network", page_icon="🧠", layout="wide")
st.title("🧠 NeuroForge")
st.subheader("A neural network built from scratch — no PyTorch, TensorFlow, or autograd library")
st.caption("Micrograd-style scalar automatic differentiation • MLP architecture: 3 → 4 → 4 → 1")

with st.sidebar:
    st.header("Training controls")
    steps = st.slider("Training steps", 10, 500, 120, 10)
    lr = st.slider("Learning rate", 0.005, 0.20, 0.08, 0.005)
    seed = st.number_input("Random seed", min_value=1, max_value=9999, value=7)
    run = st.button("Train neural network", type="primary", use_container_width=True)

if "result" not in st.session_state or run:
    with st.spinner("Training the neural network..."):
        st.session_state.result = train_model(steps=steps, learning_rate=lr, seed=int(seed))

model, xs, ys, history, predictions, accuracy = st.session_state.result
params = model.parameters()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Architecture", "3 → 4 → 4 → 1")
c2.metric("Trainable parameters", len(params))
c3.metric("Final loss", f"{history[-1]:.4f}")
c4.metric("Training accuracy", f"{accuracy*100:.1f}%")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Loss & predictions", "Weights & biases", "Gradients", "How it works"])

with tab1:
    st.markdown("### Network architecture")
    st.graphviz_chart("""
    digraph MLP {
      rankdir=LR; bgcolor="transparent"; node [shape=circle, style=filled, fillcolor="#DCEBFF", color="#4779B5", fontname="Arial"];
      x1 [label="Input 1"]; x2 [label="Input 2"]; x3 [label="Input 3"];
      h11 [label="H1"]; h12 [label="H2"]; h13 [label="H3"]; h14 [label="H4"];
      h21 [label="H1"]; h22 [label="H2"]; h23 [label="H3"]; h24 [label="H4"];
      o [label="Output", fillcolor="#D9F5E3", color="#27834A"];
      {rank=same; x1;x2;x3} {rank=same; h11;h12;h13;h14} {rank=same; h21;h22;h23;h24}
      x1 -> h11; x1 -> h12; x1 -> h13; x1 -> h14;
      x2 -> h11; x2 -> h12; x2 -> h13; x2 -> h14;
      x3 -> h11; x3 -> h12; x3 -> h13; x3 -> h14;
      h11 -> h21; h11 -> h22; h11 -> h23; h11 -> h24;
      h12 -> h21; h12 -> h22; h12 -> h23; h12 -> h24;
      h13 -> h21; h13 -> h22; h13 -> h23; h13 -> h24;
      h14 -> h21; h14 -> h22; h14 -> h23; h14 -> h24;
      h21 -> o; h22 -> o; h23 -> o; h24 -> o;
    }
    """)
    st.markdown("### Parameter breakdown")
    df = pd.DataFrame(layer_summary(model))
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.info("Total = 41 parameters: 32 weights + 9 biases. Each neuron has its own weights and one bias.")

with tab2:
    st.markdown("### Loss during training")
    fig, ax = plt.subplots()
    ax.plot(range(1, len(history)+1), history)
    ax.set_xlabel("Training step"); ax.set_ylabel("Mean squared error"); ax.grid(alpha=.25)
    st.pyplot(fig); plt.close(fig)
    st.markdown("### Predictions vs targets")
    pred_df = pd.DataFrame({"Target": ys, "Prediction": predictions, "Predicted class": [1 if p >= 0 else -1 for p in predictions]})
    st.dataframe(pred_df.head(25), use_container_width=True, hide_index=True)
    fig2, ax2 = plt.subplots()
    ax2.scatter(range(len(ys)), ys, label="Target", alpha=.7)
    ax2.scatter(range(len(predictions)), predictions, label="Prediction", alpha=.7)
    ax2.axhline(0, linestyle="--", linewidth=1)
    ax2.set_xlabel("Example"); ax2.set_ylabel("Output"); ax2.legend(); ax2.grid(alpha=.2)
    st.pyplot(fig2); plt.close(fig2)

with tab3:
    st.markdown("### Learned weights and biases")
    for i, layer in enumerate(model.layers):
        with st.expander(f"Layer {i+1} — {len(layer.neurons)} neurons", expanded=(i==0)):
            rows = []
            for j, neuron in enumerate(layer.neurons):
                row = {"Neuron": j+1, "Bias": neuron.b.data}
                for k, w in enumerate(neuron.w):
                    row[f"Weight {k+1}"] = w.data
                rows.append(row)
            st.dataframe(pd.DataFrame(rows).round(5), use_container_width=True, hide_index=True)
    st.caption("These are the parameter values after gradient descent.")

with tab4:
    st.markdown("### Gradients after the final training step")
    grad_df = pd.DataFrame([{"Parameter": f"p{i+1}", "Value": p.data, "Gradient": p.grad} for i,p in enumerate(params)])
    st.dataframe(grad_df.round(6), use_container_width=True, hide_index=True)
    fig3, ax3 = plt.subplots()
    ax3.hist([p.grad for p in params], bins=18)
    ax3.set_xlabel("Gradient"); ax3.set_ylabel("Number of parameters"); ax3.grid(alpha=.2)
    st.pyplot(fig3); plt.close(fig3)

with tab5:
    st.markdown("### Training pipeline")
    st.markdown("""
    1. **Forward pass:** input numbers travel through each neuron.
    2. **Weighted sum:** each neuron calculates `w₁x₁ + w₂x₂ + ... + b`.
    3. **Activation:** `tanh()` adds non-linearity.
    4. **Loss:** mean squared error compares predictions with targets.
    5. **Backpropagation:** the custom `Value.backward()` computes gradients using the chain rule.
    6. **Gradient descent:** each parameter is updated with `parameter -= learning_rate × gradient`.

    The `Value` class implements scalar autograd manually. The model itself is built from `Neuron`, `Layer`, and `MLP` classes.
    """)
    st.code("for p in model.parameters():\\n    p.data += -learning_rate * p.grad", language="python")
    st.warning("This is a teaching/demo project using a generated 3-input classification dataset. It is not a production model.")
