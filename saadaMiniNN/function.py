import numpy as np
from .tensor import Tensor

class Function:
    def forward(self, *arrays):
        raise NotImplementedError

    def backward(self, grad_out):
        raise NotImplementedError

    def __call__(self, *tensors):
        arrays = [t.data for t in tensors]
        result = self.forward(*arrays)
        out = Tensor(result)

        if any(t.requires_grad for t in tensors):
            out.requires_grad = True
            out.creator = self
            self.inputs = tensors

        return out