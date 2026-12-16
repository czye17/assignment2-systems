import torch
import torch.nn as nn


class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.ln(x)
        x = self.fc2(x)
        return x



def mse(y, x):
    return torch.mean(torch.square(y - x))


def main():
    model = ToyModel(10, 10)
    print(f'----- BF16 MIXED PRECISION ------')
    dtype = torch.bfloat16
    x = torch.randn((5, 10))

    with torch.autocast(device_type='cpu', dtype=dtype):
        for p in model.parameters():
            print(f'param dtype {p.dtype}')

        print(f'fc1 dtype: {model.fc1(x).dtype}')
        print(f'ln dtype: {model.ln(x).dtype}')
        # layer norm uses full 32-bit precision to prevent overflow 
        # when squaring the input
        y = model(x)
        print(f'output dtype: {y.dtype}')
        loss = mse(y, x)
        print(f'loss dtype: {loss.dtype}')
        # loss requires full 32-bit precision due to exponent and log
        # and is the initial value for backprop, so is more important
        # than intermediate values such as logits/activations
        loss.backward()
        for p in model.parameters():
            print(f'param grad dtype {p.grad.dtype}')

    print(f'----- FP16 MIXED PRECISION ------')
    dtype = torch.float16

    with torch.autocast(device_type='cpu', dtype=dtype):
        for p in model.parameters():
            print(f'param dtype {p.dtype}')

        print(f'fc1 dtype: {model.fc1(x).dtype}')
        print(f'ln dtype: {model.ln(x).dtype}')
        # even if using BF16 which has same dynamic range as FP32,
        # the lack of precision for 16-bit means autocast will upcast
        # layer norm. For example, summing many small numbers can lead
        # to inaccurate statistics, if many rounded to 0.
        y = model(x)
        print(f'output dtype: {y.dtype}')
        loss = mse(y, x)
        print(f'loss dtype: {loss.dtype}')
        loss.backward()
        for p in model.parameters():
            print(f'param grad dtype {p.grad.dtype}')


if __name__ == '__main__':
    main()
