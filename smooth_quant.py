import torch

from train_mnist import device, load_mnist, load_or_train


torch.manual_seed(0)

GROUP_SIZES = {'linear1': 784, 'linear2': 100, 'linear3': 100}  # per-tensor
BITS = 8

ALPHA = 0.5  # migration strength
CALIB_SIZE = 1024  # calibration images, for the smoothing scales and the O3 static scale
LEVELS = ('O1', 'O2', 'O3')  # SmoothQuant efficiency levels


@torch.no_grad()
def get_logits(net, loader):
    net.eval()
    return torch.cat([net(x.to(device)) for x, _ in loader])


def rel_err(Y, Y_ref):
    return (((Y - Y_ref)**2).sum() / (Y_ref**2).sum()).item()


# Symmetric absmax scale over the whole tensor, or one per row (token) if per_token
def absmax_scale(t, per_token=False, bits=BITS):
    qmax = 2**(bits - 1) - 1
    t_max = t.abs().amax(dim=-1, keepdim=True) if per_token else t.abs().max()
    return (t_max / qmax).clamp(min=1e-8)


# Symmetric quantization with a given scale, returns the dequantized tensor
def quantize(t, scale, bits=BITS):
    qmax = 2**(bits - 1) - 1
    return torch.clamp(torch.round(t / scale), -qmax, qmax) * scale


def quantize_per_tensor(t):
    return quantize(t, absmax_scale(t))


# Activation quantizer for a SmoothQuant level; X_calib (already divided by s) sets the O3 static scale
def act_quantizer(level, X_calib):
    if level == 'O1':  # per-token, dynamic
        return lambda x: quantize(x, absmax_scale(x, per_token=True))
    if level == 'O2':  # per-tensor, dynamic
        return quantize_per_tensor
    static_scale = absmax_scale(X_calib)  # O3: per-tensor, static
    return lambda x: quantize(x, static_scale)


# W: (C_out, C_in), X: (T, C_in)
def smooth_scales(W, X, alpha=0.5):
    w_max = W.abs().amax(dim=0).clamp(min=1e-5)  # (C_in,)
    x_max = X.abs().amax(dim=0)  # (C_in,)

    return torch.where(x_max > 0, x_max ** alpha / w_max ** (1 - alpha), 1.0)


# Forward pre-hook that replaces the layer input x with Q(x / s), matching weight Q(W * s)
def quantize_input_hook(s, quant_act):
    def hook(module, inp):
        return (quant_act(inp[0] / s),)
    return hook


# Inputs to each named layer of the fp model, captured with forward hooks
@torch.no_grad()
def capture_inputs(net, names, x):
    inputs = {}
    hooks = []
    for name in names:
        layer = getattr(net, name)

        # Bind the layer name now because the hook runs later, during net(x).
        def capture_input(module, inp, out, layer_name=name):
            # PyTorch passes positional inputs as a tuple, even for one tensor.
            inputs[layer_name] = inp[0]

        handle = layer.register_forward_hook(capture_input)
        hooks.append(handle)

    net(x)
    for h in hooks:
        h.remove()
    return inputs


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

    # method -> layer -> (quantized weight Q(W * s), smoothing scale s, activation quantizer)
    methods = {f'{kind}_{level}': {} for level in LEVELS for kind in ('rtn', 'sq')}
    print(f'W{BITS}A{BITS}')
    print('\nQuantize one linear layer (inputs from the fp32 model), layer output error on 1,000 test images')
    header = ' '.join(f'{method:>10}' for method in methods)
    print(f'{"layer":8} {"shape":>10} {"s_shape":>10} {"alpha":>5} {header}')
    for name in GROUP_SIZES:
        layer = getattr(net, name)
        W, b = layer.weight.detach().clone(), layer.bias.detach().clone()
        s_smooth = smooth_scales(W, calib_in[name], alpha=ALPHA)
        X, Y_ref = eval_in[name], eval_in[name] @ W.T + b

        errs = []
        for method in methods:
            kind, level = method.split('_')
            s = s_smooth if kind == 'sq' else torch.ones_like(s_smooth)
            W_q = quantize_per_tensor(W * s)
            quant_act = act_quantizer(level, calib_in[name] / s)
            methods[method][name] = (W_q, s, quant_act)
            errs.append(rel_err(quant_act(X / s) @ W_q.T + b, Y_ref))

        shape = 'x'.join(map(str, W.shape))
        s_shape = 's'.join(map(str, s_smooth.shape))
        errs = ' '.join(f'{err:10.4e}' for err in errs)
        print(f'{name:8} {shape:>10} {s_shape:>10} {ALPHA:5.2f} {errs}')

    # Quantize all the linear layers: logit error, test accuracy, and predictions changed vs fp32
    labels = mnist_testset.targets.to(device)
    logits_ref = get_logits(net, test_loader)
    pred_ref = logits_ref.argmax(dim=1)
    print('\nQuantize all the linear layers, on the 10k test set')
    print(f'{"model":9} {"logit err":>10} {"accuracy":>9} {"flips":>6}')
    print(f'{"fp32":9} {0:10.4e} {(pred_ref == labels).float().mean().item():9.2%} {0:6d}')
    for method, layers in methods.items():
        hooks = []
        with torch.no_grad():
            for name, (W_q, s, quant_act) in layers.items():
                layer = getattr(net, name)
                layer.weight.copy_(W_q)
                hooks.append(layer.register_forward_pre_hook(quantize_input_hook(s, quant_act)))
        logits = get_logits(net, test_loader)
        for h in hooks:
            h.remove()
        err = rel_err(logits, logits_ref)
        pred = logits.argmax(dim=1)
        acc = (pred == labels).float().mean().item()
        flips = (pred != pred_ref).sum().item()
        print(f'{method:9} {err:10.4e} {acc:9.2%} {flips:6d}')


if __name__ == '__main__':
    main()
