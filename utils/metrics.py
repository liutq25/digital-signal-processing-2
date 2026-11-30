import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_fn

def calculate_psnr(img1, img2, data_range=1.0):
    """
    计算两幅图像之间的峰值信噪比 (PSNR)
    img1, img2: [0, 1] 范围的图像 (numpy array 或 torch.Tensor)
    """
    if isinstance(img1, torch.Tensor):
        img1 = img1.detach().cpu().numpy()
    if isinstance(img2, torch.Tensor):
        img2 = img2.detach().cpu().numpy()
    
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return float(10.0 * np.log10((data_range ** 2) / mse))

def calculate_ssim(img1, img2, data_range=1.0):
    """
    计算两幅图像之间的结构相似性指数 (SSIM)
    img1, img2: [C, H, W] 或 [H, W, C] 或 [H, W] (numpy array 或 torch.Tensor)
    """
    if isinstance(img1, torch.Tensor):
        img1 = img1.detach().cpu().numpy()
    if isinstance(img2, torch.Tensor):
        img2 = img2.detach().cpu().numpy()
    
    # 转换为 [H, W, C] 或 [H, W]
    if img1.ndim == 3 and img1.shape[0] in [1, 3]:
        img1 = np.transpose(img1, (1, 2, 0))
        img2 = np.transpose(img2, (1, 2, 0))
    
    if img1.ndim == 3 and img1.shape[2] == 1:
        img1 = img1.squeeze(2)
        img2 = img2.squeeze(2)
        channel_axis = None
    elif img1.ndim == 3:
        channel_axis = 2
    else:
        channel_axis = None
        
    return float(ssim_fn(img1, img2, data_range=data_range, channel_axis=channel_axis))
