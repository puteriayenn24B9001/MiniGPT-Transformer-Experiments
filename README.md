# MiniGPT: Transformer Architecture and Experiments

A PyTorch-based implementation and experimental study of a decoder-only Transformer language model (MiniGPT), exploring how different architectural components and optimisation techniques influence model training, text generation and computational efficiency.

## Project Overview

This project explores the implementation and behaviour of a Generative Pre-trained Transformer (GPT) through a series of experiments using a character-level MiniGPT language model.

The baseline model uses a decoder-only Transformer architecture with multi-head self-attention, feed-forward networks, positional embeddings and causal masking to perform autoregressive text generation.

Four experiments were conducted to investigate different aspects of Transformer architecture and its behaviour:

1. **Dataset Scaling:** Investigating the effect of training MiniGPT on a larger Shakespeare corpus.
2. **Positional Encoding:** Comparing learned positional embeddings with fixed sinusoidal positional encoding.
3. **Key-Value (KV) Caching:** Implementing KV caching to improve autoregressive text generation efficiency.
4. **Attention Visualisation:** Examining attention patterns across different Transformer layers and attention heads.

## Model Architecture

The baseline MiniGPT model implements a decoder-only Transformer consisting of:

- Token embeddings
- Learned positional embeddings
- Multi-head self-attention
- Feed-forward neural networks
- Layer normalisation
- Residual connections
- Causal attention masking

### Baseline Configuration

| Parameter | Configuration |
|---|---|
| Embedding dimension | 64 |
| Attention heads | 4 |
| Transformer layers | 4 |
| Maximum sequence length | 64 |
| Batch size | 32 |
| Learning rate | 3e-4 |
| Optimiser | AdamW |
| Training steps | 2,000 |
| Tokenisation | Character-level |

## Experiments

### Experiment 1: Training on a Larger Shakespeare Corpus

**Objective:** Investigate how increasing the training corpus and training duration affects model learning and text generation.

- Dataset: *All's Well That Ends Well* from the Folger Shakespeare Library.
- Dataset size: 143,071 characters.
- Vocabulary size: 74.
- Training steps: 5,000.
- Compared training loss and generated text against the baseline model.

**Key Finding:** Training loss decreased substantially, reaching approximately 1.28 after training. The larger corpus produced more varied text, although grammatical consistency and coherence remained limited.

### Experiment 2: Learned vs. Sinusoidal Positional Encoding

**Objective:** Compare learned positional embeddings with fixed sinusoidal positional encoding.

- Implemented sinusoidal positional encoding using sine and cosine functions.
- Replaced the learned positional embedding layer with fixed positional representations.
- Maintained the same dataset and training configuration for a fair comparison.

**Training Loss Comparison:**

| Model | Final Training Loss |
|---|---:|
| Baseline (Learned) | 0.0777 |
| Sinusoidal Encoding | 0.1142 |

**Key Finding:** Both approaches successfully learned character-level patterns. Learned positional embeddings achieved faster convergence and a slightly lower final training loss in this experiment.

### Experiment 3: Key-Value (KV) Cache for Autoregressive Generation

**Objective:** Improve inference efficiency by reducing redundant attention computations during autoregressive text generation.

- Implemented KV caching within the self-attention mechanism.
- Stored and reused previously calculated keys and values.
- Compared generation time with and without caching.
- Used identical model weights and greedy decoding settings.

**Performance Comparison:**

| Generation Method | Average Time |
|---|---:|
| Without KV Cache | 0.2404 seconds |
| With KV Cache | 0.1395 seconds |

**Key Finding:** KV caching achieved approximately **1.72× speedup**, reducing generation time by approximately **42%** while preserving identical generated outputs under the tested conditions.

### Experiment 4: Attention Visualisation Across Transformer Layers

**Objective:** Investigate how different Transformer layers and attention heads distribute attention across input tokens.

- Extracted attention weights from four Transformer decoder layers.
- Visualised attention distributions using heatmaps.
- Compared attention head 0 across layers 0–3.
- Compared all four attention heads within Layer 0.
- Examined the effects of causal masking.

**Key Finding:** Different Transformer layers and attention heads exhibited distinct attention distributions. All visualised attention matrices demonstrated the expected lower-triangular structure resulting from causal masking.

## Technologies and Tools

- **Programming Language:** Python
- **Deep Learning Framework:** PyTorch
- **Numerical Computing:** NumPy
- **Visualisation:** Matplotlib
- **Development Environment:** Jupyter Notebook

## Repository Contents

```text
MiniGPT-Transformer-Experiments/
│
├── README.md
│
├── notebooks/
│   └── MiniGPT_Transformer_Experiments.ipynb
│
├── figures/
│   ├── Experiment_1_lossCurves_and_generatedSamples.png
│   ├── Experiment_2_lossCurves_generatedText_comparison.png
│   ├── Experiment_3_generationTime.png
│   ├── Experiment_4_attnHeads_within_layer_0.png
│   └── Experiment_4_attnPatterns_across_transformerLayers.png
│
└── requirements.txt
```

## Key Learning Outcomes

Through this project, I explored:

- Implementation and understanding of decoder-only Transformer architectures.
- Multi-head self-attention and causal masking mechanisms.
- Mathematical implementation of sinusoidal positional encoding.
- Inference optimisation through Key-Value caching.
- Model training and evaluation using training loss comparisons.
- Visualisation and interpretation of attention weights.
- Experimental comparison of architectural modifications and their effects on model performance.

## Limitations

- The model uses character-level tokenisation and a relatively small Transformer architecture.
- Training and evaluation are based on Shakespeare text rather than large-scale language modelling datasets.
- Generated text may contain grammatical errors, repetition and incoherent phrases.
- Performance measurements are specific to the experimental environment and configuration.

## Author

**Rabi'Atul A'in @ Puteri bte Aji**

Bachelor of Science in Mathematics
Universiti Brunei Darussalam (UBD)

Course: ZA-4309 Emerging Technologies in Intelligent Systems

---

*An academic project exploring Transformer architecture, language modelling and computational optimisation using PyTorch.*
