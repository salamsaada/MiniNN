from .function import Function


class Add(Function):
    def forward(self, a, b):
        return a+b

    def backward(self, grad_out):
        return grad_out , grad_out


class Mul(Function):
    def forward(self, a, b):
        return a*b

    def backward(self, grad_out):
        a = self.inputs[0].data
        b = self.inputs[1].data
        return grad_out * b, grad_out * a
    

class Sub(Function):
    def forward(self, a, b):
        return a-b

    def backward(self, grad_out):
        return grad_out, -grad_out


class Neg(Function):
    def forward(self, a):
        return -a

    def backward(self, grad_out):
        return (-grad_out,)      # الفاصلة مهمة: tuple فيه عنصر واحد


class Pow(Function):
    def __init__(self, exponent):
        super().__init__()
        self.exponent = exponent   # رقم ثابت، ما منشتق بالنسبة له

    def forward(self, a):
        return a ** self.exponent

    def backward(self, grad_out):
        a = self.inputs[0].data
        n = self.exponent
        return (grad_out * n * a ** (n - 1),)   