from tinygrad import Device, Tensor, dtypes

print(f"{Device.DEFAULT = }")

# print("\n*** Part 1 - Tensor - uOPS - Lazy ***\n")
#
# _tensor = Tensor([1, 2, 3, 4])
#
# print(f"{_tensor.device == Device.DEFAULT = }\n")
# print(f"{_tensor.dtype == dtypes.int = }\n")
# print(f"{_tensor.shape == (4,) = }\n")
# print(f"{_tensor = }\n")
# print(f"{_tensor.uop = }\n")
#
# # Before realize its a copy
# print(f"{_tensor.realize() = }\n")
# # After realize its a buffer
# print(f"{_tensor.uop = }\n")
#
# # Compute
# _tensor_mul_2 = _tensor * 2
# print(f"{_tensor_mul_2.uop = }\n")
# print(f"{_tensor_mul_2.tolist() == [2, 4, 6, 8] = }\n")
# print(f"{_tensor_mul_2.realize() = }\n")
# print(f"{_tensor_mul_2.uop = }\n")
#
# # UOPs are both immutable and globally unique, leading to elegant computational deduplication
# # No recompute
# A = _tensor * 4
# B = _tensor * 4
#
# # Different Python objects
# print(f"{A is not B = }\n")
#
# # Same computational specification
# print(f"{A.uop is B.uop = }\n")
# print(f"{A.uop = }\n")
#
# A.realize()
#
# # Both tensors now point to the same realized buffer
# print(f"{A.uop is B.uop = }\n")
# print(f"{A.uop = }\n")
#
# print(f"{B.tolist() = }\n")

print("\n*** Part 2 - Autograd ***\n")

# make sure that Leaf Tensor requires gradient
# in tinygrad int are considered not trainable

a = Tensor.rand()
b = Tensor.rand()

INPUT, TARGET, LR, STEPS = Tensor(40), Tensor(3.14), 5e-4, 20
print(f"{INPUT.item() = :.4f}")
print(f"{TARGET.item() = :.4f}")

for i in range(STEPS):
    a.grad = None
    b.grad = None

    z = a * INPUT + b
    loss = (z - TARGET).square().sum()
    # propagate the gradient by following the chain rule
    # you can look it with the base AST of the VIZ=1
    loss.backward()

    # print(f"{z.grad.item() = :.4f}, {b.grad.item() = :.4f}, {a.grad.item() = :.4f}")

    # optimizer
    a = a - LR * a.grad
    b = b - LR * b.grad

    print(f"{z.item() = :.4f},      {b.item() = :.4f},      {a.item() = :.4f}")
    # print(f"{loss.item() = }")


# print("\nPart 3 - Scheduling - Rangify\n")
#
# # in this part we want to see Scheduling how do we represent that ?
# # does Rangify still exist ? is it about axis ?
#
#
# class Network:
#     def __init__(self):
#         self.l1 = Tensor.randint((4,))
#         self.l2 = Tensor.randint((4,))
#
#     def __call__(self, x: Tensor) -> Tensor:
#         x = self.l1 @ x
#         x = self.l2 * x
#         return x
#
#
# model = Network()
# inputs = Tensor([10, 9, 8, 7.0])
#
# print(f"{model.l1.tolist() = }")
# print(f"{model.l1 = }")
# print(f"{model.l1.uop = }")
#
# result = model(inputs)
#
# print(f"{result.tolist() = }")
# model.l1.realize()
# print(f"{model.l1.uop = }")


# print("\nPart X - Lowering - Get an executable for each kernel\n")
# print("\nPart X - Rendering - Compilation\n")
