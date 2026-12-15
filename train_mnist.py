from pathlib import Path

import torch
import torch.nn as nn
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from tqdm import tqdm


device = 'cpu'

MODEL_FILENAME = 'simplenet_ptq.pt'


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


def load_mnist():
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    mnist_trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    mnist_testset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    return mnist_trainset, mnist_testset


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


def train_and_save(mnist_trainset, epochs=5):
    net = VerySimpleNet().to(device)
    train_loader = torch.utils.data.DataLoader(mnist_trainset, batch_size=10, shuffle=True)
    train(train_loader, net, epochs=epochs)
    torch.save(net.state_dict(), MODEL_FILENAME)
    return net


# Load the trained model from disk, or train and save it on the first run
def load_or_train(mnist_trainset):
    if not Path(MODEL_FILENAME).exists():
        return train_and_save(mnist_trainset)
    net = VerySimpleNet().to(device)
    net.load_state_dict(torch.load(MODEL_FILENAME))
    print('Loaded model from disk')
    return net


if __name__ == '__main__':
    torch.manual_seed(0)
    mnist_trainset, _ = load_mnist()
    train_and_save(mnist_trainset)
