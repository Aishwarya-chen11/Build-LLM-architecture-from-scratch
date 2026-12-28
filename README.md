# A GPT, one piece at a time

A small GPT-2 built in plain PyTorch, from tokens to generated text. I train it on one short story, then load OpenAI's published GPT-2 weights into it. If even one piece were the wrong shape, they wouldn't fit.

They fit. Asked to continue "Every effort moves you", it writes:

> Every effort moves you toward finding an ideal new way to practice something!

## What's in the notebook

[**Open the notebook**](Building_LLM_from_Scratch.ipynb)

1. **Text to numbers:** GPT-2's own tokenizer (from `tiktoken`), a sliding-window data loader, and token and position embeddings.
2. **Attention, built up in steps:** plain dot products, then trainable weights, then hiding future words, then many heads at once.
3. **The full model:** layer normalization, GELU, shortcut connections and 12 transformer blocks.
4. **Training:** the loss, the training loop, and choosing the next word with temperature and top-k.
5. **The real test:** loading GPT-2's 124M weights.

## The model

| Setting | Value |
|---|---|
| Vocabulary | 50,257 tokens |
| Embedding size | 768 |
| Attention heads / blocks | 12 / 12 |
| Context length | 256 tokens for my training run, 1,024 with GPT-2's weights |

## What happened when I trained it

The training text is *The Verdict* by Edith Wharton: 20,479 characters, or 5,145 tokens. That's tiny, and it shows.

| | Before training | After 10 epochs |
|---|---|---|
| Training loss | 9.78 | 0.39 |
| Validation loss | 9.93 | 6.45 |

The model memorized the story instead of learning English. That was expected: the goal was to prove that the training loop works. It took 21.66 minutes.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Building_LLM_from_Scratch.ipynb
```

The last part downloads GPT-2's weights, about 500 MB.

| File | Job |
|---|---|
| `gpt_download3.py` | Downloads GPT-2's weights and reads them into Python |
| `gpt_model.py` | The finished model from the notebook, ready to import |
| `the-verdict.txt` | The training text, which is in the public domain |

## Credit

Built while working through Sebastian Raschka's book [*Build a Large Language Model (From Scratch)*](https://github.com/rasbt/LLMs-from-scratch). Much of the code follows the book's, which is under the [Apache License 2.0](https://github.com/rasbt/LLMs-from-scratch/blob/main/LICENSE.txt), with my changes.
