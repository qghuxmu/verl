import torch

# 检查GPU是否可用
if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device('cpu')
    print("Warning: Using CPU - 没有检测到可用的GPU!")

# 创建两个随机矩阵（默认在CPU）
matrix_a = torch.randn(3, 4)  # 3行4列
matrix_b = torch.randn(4, 5)  # 4行5列

# 将矩阵转移到GPU
matrix_a_gpu = matrix_a.to(device)
matrix_b_gpu = matrix_b.to(device)

# 进行矩阵乘法运算（GPU加速）
result_gpu = torch.mm(matrix_a_gpu, matrix_b_gpu)  # 等效写法：matrix_a_gpu @ matrix_b_gpu

# 将结果转回CPU（如果后续需要numpy操作）
result_cpu = result_gpu.cpu()

# 打印结果
print("\n矩阵A（GPU）:\n", matrix_a_gpu)
print("\n矩阵B（GPU）:\n", matrix_b_gpu)
print("\n乘法结果（GPU -> CPU）:\n", result_cpu)