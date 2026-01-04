import torch
import open3d as o3d
import numpy as np

print("Torch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("Open3D:", o3d.__version__)
print("NumPy:", np.__version__)