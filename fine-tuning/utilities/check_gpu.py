import torch

dash_line = '-'.join('' for x in range(100))
line = f'\n{dash_line}\n'

print(line)
print("CHECKING CUDA ABAILABILITY AND TORCH VERSION")
print(line)

print(torch.cuda.is_available())
print(f"\n{torch.__version__}")
print("\n")

print(line)
print(f"Number of available GPUs: {torch.cuda.device_count()}")
print(line)

print("\n")

print(line)
print("SCANNING COMPLETED")
print(line)
