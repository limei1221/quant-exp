from pathlib import Path

import torch
import torch.nn as nn
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from tqdm import tqdm


torch.manual_seed(0)
device = 'cpu'

MODEL_FILENAME = 'simplenet_ptq.pt'
GROUP_SIZES = {'linear1': 112, 'linear2': 50, 'linear3': 50}  # layer -> group size
BITS = 4


class VerySimpleNet(nn.Module):
    def __init__(self, hidden_size_1=100, hidden_size_2=100):
        super().__init__()
        self.linear1 = nn.Linear(28*28, hidden_size_1)
        self.linear2 = nn.Linear(hidden_size_1, hidden_size_2)
        self.linear3 = nn.Linear(hidden_size_2, 10)
        self.relu = nn.ReLU()

    def forward(self, img):
        x = img.view(-1, 28*28)
        x = self.relu(self.linear1(x))
        x = self.relu(self.linear2(x))
        x = self.linear3(x)
        return x


def train(train_loader, net, epochs=5):
    cross_el = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)

    for epoch in range(epochs):
        net.train()
        loss_sum = 0
        data_iterator = tqdm(train_loader, desc=f'Epoch {epoch+1}')
        for i, (x, y) in enumerate(data_iterator, 1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = cross_el(net(x), y)
            loss_sum += loss.item()
            data_iterator.set_postfix(loss=loss_sum / i)
            loss.backward()
            optimizer.step()


@torch.no_grad()
def get_logits(net, loader):
    net.eval()
    return torch.cat([net(x.to(device)) for x, _ in loader])


def rel_err(Y, Y_ref):
    return (((Y - Y_ref)**2).sum() / (Y_ref**2).sum()).item()


# Group-wise asymmetric min-max quantization, returns the dequantized weight
def quantize_groupwise(W, group_size, bits=BITS):
    out_size, in_size = W.shape
    assert in_size % group_size == 0
    qmax = 2**bits - 1

    W = W.reshape(out_size, in_size // group_size, group_size)
    group_min = torch.amin(W, dim=-1, keepdim=True)  # (out, num_groups, 1)
    group_max = torch.amax(W, dim=-1, keepdim=True)  # (out, num_groups, 1)
    scale = ((group_max - group_min) / qmax).clamp(min=1e-8)
    zero = torch.clamp(torch.round(-group_min / scale), 0, qmax)

    W_quant = torch.clamp(torch.round(W / scale) + zero, 0, qmax)
    W_dequant = (W_quant - zero) * scale
    return W_dequant.reshape(out_size, in_size)


# Per-input-channel scales s = mean|x|^alpha, normalized as in the AWQ reference code
def awq_scales(x_mean, alpha):
    s = x_mean.clamp(min=1e-5) ** alpha
    return s / (s.max() * s.min()).sqrt()


# Effective weight of (X / s) @ Q(W * s).T, with 1/s folded back into the weight
def awq_quantize(W, s, group_size):
    return quantize_groupwise(W * s, group_size) / s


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


def search_alpha(W, b, X_calib, group_size, n_grid=21):
    x_mean = X_calib.abs().mean(dim=0)  # (in, )
    Y_ref = X_calib @ W.T + b
    best_alpha, best_err = None, float('inf')
    for alpha in torch.linspace(0, 1, n_grid):
        W_q = awq_quantize(W, awq_scales(x_mean, alpha), group_size)
        err = rel_err(X_calib @ W_q.T + b, Y_ref)
        if err < best_err:
            best_alpha, best_err = alpha.item(), err
    return best_alpha, awq_scales(x_mean, best_alpha)


def main():
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    mnist_trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    mnist_testset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(mnist_testset, batch_size=1000, shuffle=False)

    net = VerySimpleNet().to(device)
    if Path(MODEL_FILENAME).exists():
        net.load_state_dict(torch.load(MODEL_FILENAME))
        print('Loaded model from disk')
    else:
        train_loader = torch.utils.data.DataLoader(mnist_trainset, batch_size=10, shuffle=True)
        train(train_loader, net, epochs=5)
        torch.save(net.state_dict(), MODEL_FILENAME)

    calib_loader = torch.utils.data.DataLoader(mnist_trainset, batch_size=256, shuffle=True,
                                               generator=torch.Generator().manual_seed(0))
    X_calib = next(iter(calib_loader))[0].to(device)
    X_eval = next(iter(test_loader))[0].to(device)

    # Each layer is calibrated and evaluated on its inputs from the fp model
    calib_in = capture_inputs(net, GROUP_SIZES, X_calib)
    eval_in = capture_inputs(net, GROUP_SIZES, X_eval)

    weights = {'fp32': {}, 'plain': {}, 'awq': {}}
    print(f'{BITS}-bit weights')
    print(f'{"layer":8} {"shape":>10} {"group":>5} {"alpha":>5} {"plain err":>10} {"awq err":>10}')
    for name, group_size in GROUP_SIZES.items():
        layer = getattr(net, name)
        W, b = layer.weight.detach().clone(), layer.bias.detach().clone()
        alpha, s = search_alpha(W, b, calib_in[name], group_size)
        weights['fp32'][name] = W
        weights['plain'][name] = quantize_groupwise(W, group_size)
        weights['awq'][name] = awq_quantize(W, s, group_size)

        X, Y_ref = eval_in[name], eval_in[name] @ W.T + b
        plain_err = rel_err(X @ weights['plain'][name].T + b, Y_ref)
        awq_err = rel_err(X @ weights['awq'][name].T + b, Y_ref)
        shape = 'x'.join(map(str, W.shape))
        print(f'{name:8} {shape:>10} {group_size:5} {alpha:5.2f} {plain_err:10.4e} {awq_err:10.4e}')

    # All layers quantized: logit error, test accuracy, and predictions changed vs fp32
    labels = mnist_testset.targets.to(device)
    logits_ref = get_logits(net, test_loader)
    pred_ref = logits_ref.argmax(dim=1)
    print(f'\n{"model":6} {"logit err":>10} {"accuracy":>9} {"flips":>6}')
    for method, ws in weights.items():
        with torch.no_grad():
            for name, W_q in ws.items():
                getattr(net, name).weight.copy_(W_q)
        logits = get_logits(net, test_loader)
        err = rel_err(logits, logits_ref)
        pred = logits.argmax(dim=1)
        acc = (pred == labels).float().mean().item()
        flips = (pred != pred_ref).sum().item()
        print(f'{method:6} {err:10.4e} {acc:9.2%} {flips:6d}')


if __name__ == '__main__':
    main()
