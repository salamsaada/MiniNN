import numpy as np


class Tensor:
    def __init__(self, data, requires_grad=False):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = None
        self.creator = None
        self.requires_grad = requires_grad

    def __repr__(self):
        return f"Tensor({self.data}, requires_grad={self.requires_grad})"

    @property
    def shape(self):
        return self.data.shape

    def backward(self):
        order = []
        visited = set()

        def visit(t):
            if id(t) in visited:
                return
            visited.add(id(t))
            if t.creator is not None:
                for inp in t.creator.inputs:
                    visit(inp)
            order.append(t)

        visit(self)
        self.grad = np.ones_like(self.data)

        for node in reversed(order):
            if node.creator is None:
                continue

            grads = node.creator.backward(node.grad)

            for inp, g in zip(node.creator.inputs, grads):
                if not inp.requires_grad:
                    continue
                if inp.grad is None:
                    inp.grad = g
                else:
                    inp.grad = inp.grad + g

    def __add__(self, other):
        from .ops import Add
        return Add()(self, _to_tensor(other))

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        from .ops import Mul
        return Mul()(self, _to_tensor(other))

    def __rmul__(self, other):
        return self * other

    def __sub__(self, other):
        from .ops import Sub
        return Sub()(self, _to_tensor(other))

    def __rsub__(self, other):
        return _to_tensor(other) - self

    def __neg__(self):
        from .ops import Neg
        return Neg()(self)

    def __pow__(self, exponent):
        from .ops import Pow
        return Pow(exponent)(self)


def _to_tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)