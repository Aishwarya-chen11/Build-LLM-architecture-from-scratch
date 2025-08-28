# Building LLMs From Scratch — GPT-Style (PyTorch)

A portfolio project that implements the core building blocks of a GPT-style Large Language Model **from first principles**: tokenizer → input/target creation → dataloader → token & positional embeddings → (causal) multi-head self-attention → feed-forward with GELU → residuals + LayerNorm → decoding (temperature / top-k) → loss & perplexity → loading **GPT-2 (124M)** weights for validation.

[Open Colab Notebook](https://github.com/Aishwarya-chen11/Build-LLM-architecture-from-scratch/blob/main/Building_LLM_from_Scratch.ipynb)

---

## Overview

This project is designed to **show a recruiter that you understand the fundamentals** and can build a working GPT-style language model step-by-step. The notebook walks through every component in a clear, incremental way, with emphasis on *what each block does, why it exists, and how it connects to the rest of the system*. A second project (separate repo/notebook) will fine-tune a spam classifier on top of these foundations.

---

## Files

- `Building_LLM_from_Scratch.ipynb` — the full, annotated notebook.
- `the-verdict.txt` — a small text file used for quick experiments (place it in the same folder as the notebook).
- `gpt_download3.py` (optional) — a small helper that downloads GPT-2 weights and exposes them in a layout compatible with this implementation.

---

## Environment & Libraries

- Python 3.10+
- PyTorch 2.x, NumPy, tqdm (progress bars), Matplotlib (optional for quick plots)
- Optional: `tiktoken` and/or `transformers` (if you prefer fetching GPT-2 weights via Hugging Face)
- Optional (if using TF checkpoints for GPT-2): `tensorflow==2.15.0`, `requests`


> **Colab tip:** Use a GPU runtime for attention speedups. Upload `the-verdict.txt` and (optionally) `gpt_download3.py` to `/content` alongside the notebook.

---

## How to Run

1. Open `Building_LLM_from_Scratch.ipynb` (locally or on Colab).
2. Ensure `the-verdict.txt` sits next to the notebook.
3. Run cells top-to-bottom.  
4. (Optional) If loading GPT-2 weights, keep `gpt_download3.py` next to the notebook and run the weight-loading cell near the end.

---

## Walk through the Table of Contents in the [Open Colab Notebook](https://github.com/Aishwarya-chen11/Build-LLM-architecture-from-scratch/blob/main/Building_LLM_from_Scratch.ipynb) to understand more about the built architechture

### TOKENISATION
This section converts raw text into a clean sequence of tokens and IDs. It begins with a straightforward regex-based tokenizer, explores choices like preserving punctuation/whitespace as standalone tokens, and builds a reversible vocabulary so `encode(text)` and `decode(ids)` round-trip coherently. You’ll also see the intuition behind BPE-style merging to reduce fragmentation of rare words into more meaningful subwords. The goal is a compact, consistent “alphabet” the model can learn from.

### CREATING INPUT–TARGET PAIRS
The token stream is turned into training examples for next-token prediction. For each fixed-length context window, the input is `[t0 … t(T−1)]` and the target is the same sequence shifted by one position `[t1 … tT]`. This simple shift defines the standard language-modeling task: given the past, predict the next token. Care is taken to avoid off-by-one mistakes and to keep batch shapes consistent.

### IMPLEMENTING A DATA LOADER
A lightweight `Dataset`/`DataLoader` yields shuffled mini-batches of `(inputs, targets)`. It slices fixed windows from long text, batches them, and moves tensors to the chosen device. A good dataloader is essential for throughput and reproducibility.

### CREATING TOKEN EMBEDDINGS
Each token ID is mapped to a dense vector using a learnable table of size `vocab_size × d_model`. The resulting tensor `[B, T, d_model]` is the working space for the Transformer. The notebook also notes the common GPT-2 practice of tying this table to the output projection for parameter efficiency.

### POSITIONAL EMBEDDINGS (ENCODING WORD POSITIONS)
Because attention is permutation-invariant, the model needs explicit position information. Learned positional embeddings (indexed by `0..T−1`) are added to token embeddings so the same word at different positions gets a different representation, enabling the model to reason about order and structure.

### IMPLEMENTING A SIMPLIFIED ATTENTION MECHANISM
To build intuition, the notebook implements single-head dot-product attention without masking. Queries, keys, and values are compared via scaled dot products, normalized with softmax, and used to mix values. This shows how a token can “look” at others, weighting them by relevance.

### IMPLEMENTING SELF ATTENTION WITH TRAINABLE WEIGHTS
The simplified attention is upgraded with learnable linear projections for `Q`, `K`, and `V`, plus an output projection back to `d_model`. These matrices are what the model actually learns: how to ask questions (queries), index memory (keys), and carry content (values).

### IMPLEMENTING A COMPACT SELF ATTENTION PYTHON CLASS
All attention steps are packaged into a clean module with a single `forward(x)` interface. Encapsulation reduces boilerplate, keeps shapes and scaling consistent, and lets each Transformer block plug the module in directly.

### HIDING FUTURE WORDS WITH CAUSAL ATTENTION
Autoregressive models must not peek into the future. A triangular mask sets scores above the main diagonal to `−∞` before softmax, ensuring position `t` only attends to `≤ t`. This is the key constraint that enables left-to-right generation.

### MASKING ADDITIONAL ATTENTION WEIGHTS WITH DROPOUT
Dropout is applied to attention probabilities (and optionally projections) during training. This regularizes the model on small datasets and helps generalization, while evaluation leaves attention deterministic.

### IMPLEMENTING A COMPACT CAUSAL ATTENTION CLASS
The attention module is finalized with causal masking and dropout integrated. The result is a production-style self-contained layer that performs projection, masking, softmax, value mixing, and output projection in one place, ready to drop into a Transformer block.

### EXTENDING SINGLE HEAD ATTENTION TO MULTI-HEAD ATTENTION
The model now splits `d_model` into `n_head × d_head` and runs attention in parallel across heads. Each head can specialize in different patterns (syntax, long-range dependencies, etc.). The outputs are concatenated and projected back to `d_model`, preserving the residual pathway shape.

### IMPLEMENTING MULTI-HEAD ATTENTION WITH WEIGHT SPLITS
To match GPT-2 efficiency and weight layout, Q, K, and V are computed with a **single fused projection** and then split. This improves performance and makes it straightforward to map pretrained GPT-2 weights later—a frequent source of errors if shapes/transposes don’t line up.

### IMPLEMENTING A GPT MODEL FROM SCRATCH TO GENERATE TEXT
All pieces are assembled into a decoder-only Transformer: token + positional embeddings, a stack of pre-norm blocks, a final LayerNorm, and a vocabulary projection. Each block follows the GPT recipe—`LayerNorm → Multi-Head Attention → residual` and `LayerNorm → Feed-Forward (GELU) → residual`. The model now outputs logits over the vocabulary for every time step and can be used for generation.

### GPT ARCHITECTURE PART 1: DUMMY GPT MODEL CLASS
Before filling in heavy math, a minimal skeleton model validates interfaces and the generation loop. This catches shape/API issues early and ensures downstream cells can rely on a consistent `forward`/`generate` API.

### STEP 1: TOKENIZATION (within Part 1)
The dummy model is exercised end-to-end with real token IDs to confirm tokenization integrates correctly and the model accepts/returns the expected shapes.

### STEP 2: CREATE AN INSTANCE OF `DummyGPTModel` (within Part 1)
A first pass with minimal configuration verifies the model runs without errors and produces logits with the right dimensions—useful scaffolding before adding attention details.

### GPT ARCHITECTURE PART 2: LAYER NORMALIZATION
Pre-norm LayerNorm is added before attention and FFN sublayers. This stabilizes training and improves gradient flow, enabling deeper stacks without divergence. Learnable scale and bias allow the network to re-expand normalized activations as needed.

### GPT ARCHITECTURE PART 3: FEEDFORWARD NEURAL NETWORK WITH GELU ACTIVATION
A position-wise MLP expands each timestep’s representation (often to `4×d_model`), applies **GELU** for smooth gating, then projects back to `d_model`. This is where much of the model’s parameter capacity lives, providing non-linear mixing independent of attention.

### GPT ARCHITECTURE PART 4: SHORTCUT CONNECTIONS
Residual connections wrap attention and FFN sublayers. Rather than learning full transformations, the network learns corrections on top of identity mappings, which greatly improves optimization and training stability.

### GPT ARCHITECTURE PART 5: CODING ATTENTION AND LINEAR LAYERS IN A TRANSFORMER BLOCK
A complete Transformer block is implemented by chaining pre-norm, causal multi-head attention, dropout, residual, then pre-norm, FFN with GELU, dropout, and residual again. Getting these details right (masking, dimensions, and order) is crucial—the rest of the model is essentially “N copies of this”.

### THE BUILDING BLOCKS: LAYER NORMALIZATION, GELU AND FEED-FORWARD NEURAL NETWORK
This focused recap isolates the roles of LayerNorm, GELU, and the MLP. Understanding these together with residuals explains most of the Transformer’s expressive power beyond attention itself.

### GPT ARCHITECTURE PART 6: ENTIRE GPT MODEL ARCHITECTURE IMPLEMENTATION
Multiple blocks are stacked, the final LayerNorm is applied, and the output head maps back to vocabulary logits. The implementation also discusses the common practice of tying the output head to the input embeddings, as in GPT-2, to save parameters and often improve sample quality.

### GPT ARCHITECTURE PART 7: GENERATING TEXT FROM OUTPUT TOKENS
The notebook now uses the model autoregressively: feed a context, obtain logits, turn them into a token, append it, and repeat. Respecting the context window (cropping to the last `T` tokens) keeps memory bounded and enforces causality during generation. Decoding strategies below control diversity.

---

## Key Takeaways

- Causal masking is the core constraint that turns attention into **autoregressive** modeling.  
- Pre-norm + residuals enable deep stacks without exploding/vanishing gradients.  
- GELU works better than ReLU/Tanh in Transformers for smooth gating.  
- Multi-head attention gives multiple “views” of context; fused QKV matches GPT-2 layout and speed.  
- Temperature and top-k are simple, practical controls for sample quality.  
- Mapping GPT-2 weights is a powerful validation that your scratch model is wired correctly.

---

## What’s Next (Separate Repo/Notebook)

A **spam classification fine-tune** using these foundations (either by freezing most layers and training a small head, or by fine-tuning end-to-end with a classification head). This second project is designed to demonstrate applied LLM skills on a real task.

---

## Acknowledgments

Thanks to the open-source community behind PyTorch, tiktoken, and Hugging Face for tooling that makes learning-by-building accessible. GPT-2 weights are subject to their respective licenses.
