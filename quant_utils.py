import torch

from train_mnist import device


@torch.no_grad()
def get_logits(net, loader):
    net.eval()
    return torch.cat([net(x.to(device)) for x, _ in loader])


def rel_err(Y, Y_ref):
    return (((Y - Y_ref)**2).sum() / (Y_ref**2).sum()).item()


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
