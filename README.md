# quant-exp

Small, from-scratch experiments with post-training quantization (PTQ) for LLMs, run on a 3-layer MLP trained on MNIST so that each step is easy to inspect.

## Setup

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 (from `.python-version`) if needed, and creates `.venv` with the locked dependencies from `uv.lock`:

```bash
uv sync
source .venv/bin/activate   # optional: `uv run` works without activating
```

## AWQ

`awq_exp.py` implements weight-only 4-bit [AWQ](https://arxiv.org/abs/2306.00978) (Activation-aware Weight Quantization):

1. Train `VerySimpleNet` (784 → 100 → 100 → 10) for 5 epochs, or load it from `simplenet_ptq.pt`.
2. Capture each linear layer's inputs from the fp32 model on 256 calibration images.
3. For each layer, scale input channels by `s = mean|x|^α`, quantize `W·s` group-wise (asymmetric min-max), and fold `1/s` back into the weight.
4. Grid-search `α ∈ [0, 1]` to minimize the layer's output error on the calibration set.
5. Compare plain round-to-nearest (RTN) and AWQ against fp32.

```bash
uv run python awq_exp.py   # the first run downloads MNIST and trains the model
```

### Results

4-bit weights. Error is relative squared error `‖Y − Y_ref‖² / ‖Y_ref‖²`. Layer errors use 1,000 test images; logit error, accuracy and flips use the full 10k test set.

| Layer   | Shape   | Group | Best α | RTN err  | AWQ err  | Reduction |
|---------|---------|------:|-------:|---------:|---------:|----------:|
| linear1 | 100×784 |   112 |   0.10 | 6.80e-4  | 6.30e-4  |      7.4% |
| linear2 | 100×100 |    50 |   0.15 | 2.65e-3  | 2.47e-3  |      6.8% |
| linear3 | 10×100  |    50 |   0.05 | 1.00e-3  | 8.72e-4  |     12.9% |

| Model     | Logit err | Accuracy | Flips vs fp32 |
|-----------|----------:|---------:|--------------:|
| fp32      |         0 |   97.04% |             0 |
| RTN 4-bit |   3.35e-3 |   96.96% |            65 |
| AWQ 4-bit |   2.47e-3 |   96.97% |            55 |

**Takeaways**

- AWQ lowers the error of every layer by 7–13%, and the end-to-end logit error by 26%. It also cuts the number of changed predictions from 65 to 55.
- 4-bit RTN introduces small changes to the logits, but for most MNIST images, these changes are too small to affect the predicted class. As a result, AWQ’s further reduction in quantization error barely improves accuracy.
- The best α values are small (0.05–0.15). MNIST activations lack the large outlier channels that make AWQ effective on LLMs.

## Related methods

- **SmoothQuant** uses the same per-channel scaling trick (`s = max|x|^α / max|W|^(1−α)`), but to move activation outliers into the weights so that both can be quantized to 8 bits (W8A8). AWQ is weight-only, and it searches α against the layer's output error.
- **GPTQ** quantizes weights one column at a time, and updates the remaining columns to compensate for the error using second-order (Hessian) information from calibration inputs. It is complementary to AWQ: the two can be combined.

## TODOs

- Implement GPTQ and SmoothQuant (W8A8) here, and compare them with AWQ on the same model.
- Add AWQ's weight-clipping search, and try 3-bit and 2-bit weights.
- Move to a small LLM (e.g. OPT-125M) and report perplexity, where activation outliers matter.
- Pack weights into real int4 and measure memory and latency, not just simulated error.
