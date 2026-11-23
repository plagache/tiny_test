from tinygrad import Device, Tensor, dtypes

print(f"{Device.DEFAULT = }")

print("\n*** Part 1 - Tensor - uOPS - Lazy ***\n")

t = Tensor([1, 2, 3, 4])

print(f"{t.device == Device.DEFAULT = }\n")
print(f"{t.dtype == dtypes.int = }\n")
print(f"{t.shape == (4,) = }\n")
print(f"{t = }\n")
print(f"{t.uop = }\n")

# Before its a copy
t.realize()
# After its a buffer
print(f"{t.uop = }\n")

# Compute
t_times_2 = t * 2
print(f"{t_times_2.uop = }\n")
print(f"{t_times_2.tolist() == [2, 4, 6, 8] = }\n")
print(f"{t_times_2.uop = }\n")

# UOPs are both immutable and globally unique, leading to elegant computational deduplication
# No recompute
A = t * 4
B = t * 4

# Different Python objects
print(f"{A is not B = }\n")

# Same computational specification
print(f"{A.uop is B.uop = }\n")
print(f"{A.uop = }\n")

A.realize()

# Both tensors now point to the same realized buffer
print(f"{A.uop is B.uop = }\n")
print(f"{A.uop = }\n")

print(f"{B.tolist() = }\n")

print("\n*** Part 2 - Autograd ***\n")

x = Tensor([2.0])
y = x**2 + 3 * x + 1
loss = y.sum()

print(f"{x.item() = }")
print(f"{y.item() = }")

loss.backward()
print(f"{x.grad.item() = }")

# Tinygrad calculate the gradient by following the chain rule
# you can look it with the base AST of the VIZ=1

# print("\nPart X - Scheduling - Rangify\n")
# print("\nPart X - Lowering - Get an executable for each kernel\n")
# print("\nPart X - Rendering - Compilation\n")
