# quant-exp

Small, from-scratch experiments with post-training quantization (PTQ) for LLMs, run on a 3-layer MLP trained on MNIST so that each step is easy to inspect.

## Setup

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 (from `.python-version`) if needed, and creates `.venv` with the locked dependencies from `uv.lock`:

```bash
uv sync
source .venv/bin/activate   # optional: `uv run` works without activating
```

## Model and evaluation

All the experiments quantize the same `VerySimpleNet` (784 → 100 → 100 → 10), trained on MNIST for 5 epochs with `train_mnist.py` and saved to `simplenet_ptq.pt`. The first run of any script downloads MNIST and trains the model; later runs load it from disk.

Each script compares its method, and plain round-to-nearest (RTN) at the same bit width, against fp32 in two settings:

- **Quantize one linear layer**: each layer on its own, fed its inputs from the fp32 model. Reports the layer's output error on the first 1,000 MNIST test images.
- **Quantize all the linear layers**: the whole model. Reports the logit error, the accuracy, and the number of predictions that differ from fp32 ("flips") on all 10,000 test images.

Error is relative squared error `‖Y − Y_ref‖² / ‖Y_ref‖²`, where `Y_ref` is the fp32 output.

## SmoothQuant

`smooth_quant.py` implements W8A8 [SmoothQuant](https://arxiv.org/abs/2211.10438). It uses the same per-channel scaling trick as AWQ, but to move activation outliers into the weights so that both weights and activations can be quantized to 8 bits. AWQ is weight-only, and it searches α against the layer's output error.

1. Capture each linear layer's inputs from the fp32 model on 1,024 calibration images.
2. For each layer, compute `s = max|x|^α / max|W|^(1−α)` per input channel with `α = 0.5`. Channels that are zero on every calibration image get `s = 1`.
3. Quantize `W·s` to symmetric per-tensor INT8. At inference, a forward pre-hook replaces the layer input `x` with `Q(x/s)`.
4. Compare RTN and SmoothQuant W8A8 against fp32 at the paper's three levels. Weights are always per-tensor; activations are:
   - **O1**: per-token (one scale per image), dynamic
   - **O2**: per-tensor, dynamic (scale from each test batch of 1,000 images)
   - **O3**: per-tensor, static (scale from the calibration images)

```bash
uv run python smooth_quant.py
```

### Results

8-bit weights and activations, α = 0.5. Calibration set: 1,024 MNIST training images.

#### Quantize one linear layer

Shown as **RTN / SmoothQuant**.

| Layer   | Shape   | O1                | O2                | O3                |
|---------|---------|------------------:|------------------:|------------------:|
| linear1 | 100×784 | 3.82e-5 / 1.89e-5 | 3.68e-5 / 2.28e-5 | 3.68e-5 / 1.86e-5 |
| linear2 | 100×100 | 6.13e-5 / 3.72e-5 | 9.82e-5 / 7.36e-5 | 9.70e-5 / 1.03e-4 |
| linear3 | 10×100  | 2.15e-5 / 1.41e-5 | 4.99e-5 / 3.02e-5 | 5.07e-5 / 3.30e-5 |

#### Quantize all the linear layers

Shown as **RTN / SmoothQuant**.

| Level | Logit err         | Accuracy        | Flips vs fp32 |
|-------|------------------:|----------------:|--------------:|
| fp32  |                 0 |          97.04% |             0 |
| O1    | 8.17e-5 / 5.57e-5 | 97.00% / 97.06% |         7 / 8 |
| O2    | 1.31e-4 / 9.93e-5 | 97.03% / 97.06% |        6 / 12 |
| O3    | 1.35e-4 / 1.15e-4 | 97.03% / 97.07% |       15 / 11 |

**Takeaways**

- W8A8 is close to lossless here: every variant stays within 0.04% of fp32 accuracy, and logit errors are 25–60× lower than with 4-bit weight-only RTN.
- Smoothing lowers the logit error at every level: by 32% at O1, 24% at O2 and 15% at O3. It lowers every layer's error, except `linear2` at O3.
- O1 is the most accurate level, because each image gets a scale that fits its own range.
- The calibration set needs to be large enough. With 256 images instead of 1,024, SmoothQuant O3 was worse than RTN (logit err 2.23e-4 vs 1.45e-4, against 1.15e-4 vs 1.35e-4 with 1,024). Smoothing evens out the channel maxima, so the static range depends on many channels instead of one dominant one, and 256 images underestimated it: on 1,000 test images, 38, 13 and 15 values per layer were clipped, against 3, 4 and 0 with 1,024. The extra images also give better smoothing scales: SmoothQuant O2's logit err drops from 1.25e-4 to 9.93e-5.
- Changes in accuracy and flips are a handful of images out of 10k, so they are mostly noise; logit error is the more reliable signal.

## AWQ

`awq.py` implements weight-only 4-bit [AWQ](https://arxiv.org/abs/2306.00978) (Activation-aware Weight Quantization):

1. Capture each linear layer's inputs from the fp32 model on 256 calibration images.
2. For each layer, scale input channels by `s = mean|x|^α`, quantize `W·s` group-wise (asymmetric min-max), and fold `1/s` back into the weight.
3. Grid-search `α ∈ [0, 1]` to minimize the layer's output error on the calibration set.
4. Compare RTN and AWQ against fp32.

```bash
uv run python awq.py
```

### Results

4-bit weights. Calibration set: 256 MNIST training images.

#### Quantize one linear layer


| Layer   | Shape   | Group | Best α | RTN err  | AWQ err  | Reduction |
|---------|---------|------:|-------:|---------:|---------:|----------:|
| linear1 | 100×784 |   112 |   0.10 | 6.80e-4  | 6.30e-4  |      7.4% |
| linear2 | 100×100 |    50 |   0.15 | 2.65e-3  | 2.47e-3  |      6.8% |
| linear3 | 10×100  |    50 |   0.05 | 1.00e-3  | 8.72e-4  |     12.9% |

#### Quantize all the linear layers


| Model     | Logit err | Accuracy | Flips vs fp32 |
|-----------|----------:|---------:|--------------:|
| fp32      |         0 |   97.04% |             0 |
| RTN 4-bit |   3.35e-3 |   96.96% |            65 |
| AWQ 4-bit |   2.47e-3 |   96.97% |            55 |

**Takeaways**

- AWQ lowers the error of every layer by 7–13%, and the end-to-end logit error by 26%. It also cuts the number of changed predictions from 65 to 55.
- 4-bit RTN introduces small changes to the logits, but for most MNIST images, these changes are too small to affect the predicted class. As a result, AWQ’s further reduction in quantization error barely improves accuracy.
- The best α values are small (0.05–0.15). MNIST activations lack the large outlier channels that make AWQ effective on LLMs.

## GPTQ

`gptq.py` implements weight-only 4-bit [GPTQ](https://arxiv.org/abs/2210.17323), with the same model, calibration set, group sizes and quantizer as the AWQ experiment:

1. Capture each linear layer's inputs `X` from the fp32 model on 256 calibration images.
2. Build the layer's Hessian `H = XᵀX / n`. Inputs that are zero on every calibration image get `H_ii = 1` and zero weights, and `1%` of the mean diagonal is added to `H` as dampening.
3. Quantize the weight one input column at a time, in order. After each column, spread its error onto the columns not yet quantized, using the upper Cholesky factor of `H⁻¹`. Each group's scale and zero point come from the already-updated weights at the start of the group.
4. Compare RTN, AWQ, GPTQ, and AWQ+GPTQ (GPTQ on the AWQ-scaled layer `(X/s)·(W·s)ᵀ`) against fp32.

```bash
uv run python gptq.py
```

### Results

4-bit weights. Calibration set: 256 MNIST training images. RTN and AWQ are the same as in the AWQ results.

#### Quantize one linear layer

| Layer   | Shape   | Group | RTN err | AWQ err | GPTQ err | AWQ+GPTQ err |
|---------|---------|------:|--------:|--------:|---------:|-------------:|
| linear1 | 100×784 |   112 | 6.80e-4 | 6.30e-4 |  1.89e-4 |      1.81e-4 |
| linear2 | 100×100 |    50 | 2.65e-3 | 2.47e-3 |  1.43e-3 |      1.42e-3 |
| linear3 | 10×100  |    50 | 1.00e-3 | 8.72e-4 |  4.04e-4 |      3.86e-4 |

#### Quantize all the linear layers

| Model     | Logit err | Accuracy | Flips vs fp32 |
|-----------|----------:|---------:|--------------:|
| fp32      |         0 |   97.04% |             0 |
| RTN 4-bit |   3.35e-3 |   96.96% |            65 |
| AWQ 4-bit |   2.47e-3 |   96.97% |            55 |
| GPTQ      |   1.31e-3 |   96.91% |            46 |
| AWQ+GPTQ  |   1.25e-3 |   97.04% |            54 |

**Takeaways**

- GPTQ cuts every layer's error by 46–72% against RTN, far more than AWQ's 7–13%, and the end-to-end logit error by 61% (AWQ: 26%).
- AWQ+GPTQ is the best on every layer and end to end, but adds only 1–5% over GPTQ alone, because AWQ's small α changes little on this model.
- GPTQ gains more from calibration data than AWQ. With 256 images, `linear1`'s 784×784 Hessian has rank at most 256. With 1,024 images, GPTQ's logit error drops to 1.03e-3 and `linear1`'s error to 1.03e-4. AWQ only drops from 2.47e-3 to 2.39e-3.
- As with AWQ, accuracy and flips barely move: logit error is the more reliable signal.

## TODOs

- GPTQ: calibrate each layer on inputs from the already-quantized earlier layers, as in the paper, and try act-order.
- Add AWQ's weight-clipping search, and try 3-bit and 2-bit weights.
- Move to a small LLM (e.g. OPT-125M) and report perplexity, where activation outliers matter.
- Pack weights into real int4 and measure memory and latency, not just simulated error.
