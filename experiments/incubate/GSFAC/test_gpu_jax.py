import jax
import jax.numpy as jnp
from jax import random, jit
import time

# 配置随机数生成器
key = random.PRNGKey(0)

# 定义矩阵的大小，尽量使用较大的尺寸来测试性能
MATRIX_SIZE = 8192  # 可以调整到 8192x8192 或更大

# 生成两个大矩阵
A = random.normal(key, (MATRIX_SIZE, MATRIX_SIZE))
B = random.normal(key, (MATRIX_SIZE, MATRIX_SIZE))

# 使用 jit 编译矩阵乘法，确保 JAX 会使用 GPU
@jit
def matmul(A, B):
    return jnp.dot(A, B)

# 计算矩阵乘法，确保运行若干次来测试性能
print(f"Testing GPU performance with matrix size: {MATRIX_SIZE}x{MATRIX_SIZE}")

# 热身运行，触发 JIT 编译
print("Warm-up run to trigger JIT compilation...")
C = matmul(A, B).block_until_ready()

# 开始性能测试
start_time = time.time()

# 运行多次以确保 GPU 满载
for i in range(1000):  # 调整此值以让测试运行足够长的时间
    C = matmul(A, B).block_until_ready()

end_time = time.time()

# 计算总时间
total_time = end_time - start_time
print(f"Total time for 10 matrix multiplications: {total_time:.4f} seconds")
print(f"Average time per multiplication: {total_time / 10:.4f} seconds")