import time

from tinygrad import Device, Tensor, dtypes


def calculate_flops():
    # from 3 secondes with 256 to 25sec with 1024
    S = 256
    A = Tensor.randn(S, S)
    B = Tensor.randn(S, S)

    st = time.monotonic()
    print(f"Start time: {st}")
    C = A @ B
    C.realize()
    et = time.monotonic()
    print(f"End time: {et}")
    print(f"{et - st}")
    print(f"final container: {C}")

    # number of floating point operation is equal to S^2 with 2S for each
    flops = (S * S) * (2 * S)
    tflops = flops / (et - st) / 1e12

    return tflops


if __name__ == "__main__":

    flops = calculate_flops()
    print(f"{flops:.4f} TFLOP/S on {Device.DEFAULT}")

    # D = np.matrix([[1, 2], [3, 4]])
    # M = np.matrix([[5, 6], [7, 8]])
    # inner = np.inner(D, M)
    # print(D)
    # print(M)
    # # print(inner)
    # # print(D @ M)
    # print(M @ D)
