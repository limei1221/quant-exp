import torch

from awq import BITS, GROUP_SIZES, awq_quantize, quantize_groupwise, search_alpha
from quant_utils import capture_inputs, get_logits, rel_err
from train_mnist import device, load_mnist, load_or_train


torch.manual_seed(0)

CALIB_SIZE = 256  # same calibration images as AWQ
DAMP = 0.01  # dampening added to the Hessian diagonal, as a fraction of its mean


# Asymmetric min-max scale and zero point for each row of w, as in quantize_groupwise
def minmax_params(w, bits=BITS):
    qmax = 2**bits - 1
    w_min = w.amin(dim=-1, keepdim=True)
    w_max = w.amax(dim=-1, keepdim=True)
    scale = ((w_max - w_min) / qmax).clamp(min=1e-8)
    zero = torch.clamp(torch.round(-w_min / scale), 0, qmax)
    return scale, zero


# Asymmetric quantization with a given scale and zero point, returns the dequantized tensor
def quantize(w, scale, zero, bits=BITS):
    qmax = 2**bits - 1
    return (torch.clamp(torch.round(w / scale) + zero, 0, qmax) - zero) * scale


# Quantize W one input column at a time, and spread each column's error onto the columns not yet quantized
# W: (C_out, C_in), X: (T, C_in)
@torch.no_grad()
def gptq_quantize(W, X, group_size, damp=DAMP):
    W = W.clone()
    in_size = W.shape[1]
    H = X.T @ X / X.shape[0]  # Hessian of the layer's squared output error, up to a factor of 2

    # Inputs that are zero on every calibration image: their weights never contribute, so zero them
    dead = H.diag() == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * H.diag().mean() * torch.eye(in_size, device=W.device)

    # Upper Cholesky factor of H^-1: row i gives the update to columns i.. once column i is quantized
    L = torch.linalg.cholesky(H)  # L, where H = L L.T
    Hinv = torch.cholesky_inverse(L)  # H^-1 = (L.T)^-1 L^-1
    Hinv = torch.linalg.cholesky(Hinv, upper=True)  # U, where H^-1 = U.T U
    # Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)

    Q = torch.zeros_like(W)
    for i in range(in_size):
        if i % group_size == 0:
            # Group parameters come from the weights already updated by earlier columns
            scale, zero = minmax_params(W[:, i:i + group_size])
        w = W[:, i:i + 1].clone()  # (C_out, 1)
        Q[:, i:i + 1] = quantize(w, scale, zero)
        err = (w - Q[:, i:i + 1]) / Hinv[i, i]
        W[:, i:] -= err @ Hinv[i:i + 1, i:]
    return Q


def main():
    mnist_trainset, mnist_testset = load_mnist()
    test_loader = torch.utils.data.DataLoader(mnist_testset, batch_size=1000, shuffle=False)
    net = load_or_train(mnist_trainset)

    calib_loader = torch.utils.data.DataLoader(mnist_trainset, batch_size=CALIB_SIZE, shuffle=True,
                                               generator=torch.Generator().manual_seed(0))
    X_calib = next(iter(calib_loader))[0].to(device)
    X_eval = next(iter(test_loader))[0].to(device)

    # Quantize one linear layer: calibrated and evaluated on its inputs from the fp model
    calib_in = capture_inputs(net, GROUP_SIZES, X_calib)
    eval_in = capture_inputs(net, GROUP_SIZES, X_eval)

    weights = {'fp32': {}, 'rtn': {}, 'awq': {}, 'gptq': {}, 'awq+gptq': {}}
    print(f'{BITS}-bit weights')
    print('\nQuantize one linear layer (inputs from the fp32 model), layer output error on 1,000 test images')
    header = ' '.join(f'{method + " err":>13}' for method in list(weights)[1:])
    print(f'{"layer":8} {"shape":>10} {"group":>5} {"alpha":>5} {header}')
    for name, group_size in GROUP_SIZES.items():
        layer = getattr(net, name)
        W, b = layer.weight.detach().clone(), layer.bias.detach().clone()
        X_c = calib_in[name]
        alpha, s = search_alpha(W, b, X_c, group_size)
        weights['fp32'][name] = W
        weights['rtn'][name] = quantize_groupwise(W, group_size)
        weights['awq'][name] = awq_quantize(W, s, group_size)
        weights['gptq'][name] = gptq_quantize(W, X_c, group_size)
        # GPTQ on the AWQ-scaled layer (X / s) @ (W * s).T, with 1/s folded back into the weight
        weights['awq+gptq'][name] = gptq_quantize(W * s, X_c / s, group_size) / s

        X, Y_ref = eval_in[name], eval_in[name] @ W.T + b
        errs = ' '.join(f'{rel_err(X @ ws[name].T + b, Y_ref):13.4e}' for ws in list(weights.values())[1:])
        shape = 'x'.join(map(str, W.shape))
        print(f'{name:8} {shape:>10} {group_size:5} {alpha:5.2f} {errs}')

    # Quantize all the linear layers: logit error, test accuracy, and predictions changed vs fp32
    labels = mnist_testset.targets.to(device)
    logits_ref = get_logits(net, test_loader)
    pred_ref = logits_ref.argmax(dim=1)
    print('\nQuantize all the linear layers, on the 10k test set')
    print(f'{"model":8} {"logit err":>10} {"accuracy":>9} {"flips":>6}')
    for method, ws in weights.items():
        with torch.no_grad():
            for name, W_q in ws.items():
                getattr(net, name).weight.copy_(W_q)
        logits = get_logits(net, test_loader)
        err = rel_err(logits, logits_ref)
        pred = logits.argmax(dim=1)
        acc = (pred == labels).float().mean().item()
        flips = (pred != pred_ref).sum().item()
        print(f'{method:8} {err:10.4e} {acc:9.2%} {flips:6d}')


if __name__ == '__main__':
    main()
