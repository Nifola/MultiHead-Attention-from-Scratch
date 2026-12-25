# Multi-Head Attention from Scratch

A minimal PyTorch implementation of multi-head attention the core building block of Transformers.

## What's inside
- Query, key, value and output projections
- Splitting and merging attention heads
- Scaled dot-product attention with dropout
- A self-attention example on an Arabic sentence

## Output shapes
| Tensor | Shape | Meaning |
|---|---|---|
| output | `[1, 3, 64]` | batch, tokens, embedding size |
| weights | `[1, 4, 3, 3]` | batch, heads, tokens, tokens |

## Run it
Open the notebook in Google Colab, or install PyTorch and run it locally:

```
pip install torch notebook
```

## Note
The model is untrained, so the attention weights are random and only demonstrate the mechanism.

## Reference
[Attention Is All You Need](https://arxiv.org/abs/1706.03762)
