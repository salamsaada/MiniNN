from saadaMiniNN.tensor import Tensor

x = Tensor([3.0], requires_grad=True)
y = x * x
y.backward()
print(x.grad)          # [6.]

x1 = Tensor([2.0], requires_grad=True)
x2 = Tensor([3.0], requires_grad=True)
z = x1 * x2 + x1
z.backward()
print(x1.grad)         # [4.]
print(x2.grad)         # [2.]

w = Tensor([2.0], requires_grad=True)
v = 3 * w ** 2 - w
v.backward()
print(w.grad)          # [11.]