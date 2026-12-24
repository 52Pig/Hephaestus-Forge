# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# os.environ["FORCE_CUDA"]="1"
# os.environ["TORCH_CUDA_ARCH_LIST"]="12.0"  # 强制启用sm_120支持
#
#
#
#
#
# import torch
#
# print(f"PyTorch版本: {torch.__version__}")
# print(f"CUDA可用: {torch.cuda.is_available()}")
# print(f"GPU名称: {torch.cuda.get_device_name(0)}")
# print(f"CUDA版本: {torch.version.cuda}")
# print(f"CuDNN版本: {torch.backends.cudnn.version()}")
#
# # 显存测试
# tensor = torch.randn(10000, 10000).cuda()
# print(f"已分配显存: {torch.cuda.memory_allocated()/1e9:.2f} GB")
#
#
#
#
# # import torch
# # from pynvml import *
# #
# # nvmlInit()
# # handle = nvmlDeviceGetHandleByIndex(0)
# # info = nvmlDeviceGetMemoryInfo(handle)
# #
# # print(f"真实总显存: {info.total/1e9:.2f} GB")
# # print(f"已使用显存: {info.used/1e9:.2f} GB")
# # print(f"剩余显存: {info.free/1e9:.2f} GB")





# import torch
# from torch.backends import cudnn
#
# print(f"CUDA可用: {torch.cuda.is_available()}")
# print(f"cuDNN版本: {cudnn.version() if cudnn.is_available() else '不可用'}")
#
# # 测试卷积加速
# x = torch.rand(1, 3, 256, 256).cuda()
# conv = torch.nn.Conv2d(3, 64, 3).cuda()
# y = conv(x)
# print(f"测试输出: {y.mean().item()}")




# import torch
# from torch.backends import cudnn
#
# print("="*50)
# print(f"CUDA可用: {torch.cuda.is_available()}")
# print(f"cuDNN可用: {cudnn.is_available()}")
# print(f"cuDNN版本: {cudnn.version() if cudnn.is_available() else 'N/A'}")
#
# # 性能测试
# if torch.cuda.is_available():
#     x = torch.rand(10000, 10000).cuda()
#     y = x @ x.t()
#     print(f"GPU计算测试: {y.mean().item():.4f}")
# else:
#     print("CUDA不可用，请检查配置")

