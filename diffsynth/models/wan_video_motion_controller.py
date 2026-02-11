"""
WanVideo 运动控制模块（Motion Controller）。

本文件提供一个轻量级网络 `WanMotionControllerModel`，用于：
1. **把离散的 motion bucket id 映射到连续的控制 embedding**：
   - 先使用 `sinusoidal_embedding_1d` 对 `motion_bucket_id * 10` 做一维正弦位置编码；
   - 再通过 MLP（多层 Linear + SiLU）映射到维度为 `dim * 6` 的向量；
   - 这 6 份向量通常会被拆分成 (shift, scale, gate) 等多组参数，用于调制 DiT 中的注意力与 FFN。
2. **保持与基础模型初始行为一致**：
   - `init()` 方法会把最后一层 Linear 的权重归零，使得在未训练时，Motion 控制对主干几乎「无影响」，
     便于在已有模型上做增量训练。
3. **权重转换工具**：
   - `WanMotionControllerModelDictConverter` 目前只是占位实现，直接返回传入的 state_dict，
     但预留了从 diffusers / civitai 等来源做格式转换的接口。

在 `WanVideoPipeline` 中，如果启用了 motion 控制（如 S2V / Motion buckets 等场景），
会从该模型取 embedding 并拼到时间/风格条件中，用于统一控制视频的运动风格与强度。
"""

import torch
import torch.nn as nn
from .wan_video_dit import sinusoidal_embedding_1d


class WanMotionControllerModel(torch.nn.Module):
    def __init__(self, freq_dim=256, dim=1536):
        super().__init__()
        self.freq_dim = freq_dim
        self.linear = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim * 6),
        )

    def forward(self, motion_bucket_id):
        emb = sinusoidal_embedding_1d(self.freq_dim, motion_bucket_id * 10)
        emb = self.linear(emb)
        return emb

    def init(self):
        state_dict = self.linear[-1].state_dict()
        state_dict = {i: state_dict[i] * 0 for i in state_dict}
        self.linear[-1].load_state_dict(state_dict)

    @staticmethod
    def state_dict_converter():
        return WanMotionControllerModelDictConverter()
    
    

class WanMotionControllerModelDictConverter:
    def __init__(self):
        pass

    def from_diffusers(self, state_dict):
        return state_dict
    
    def from_civitai(self, state_dict):
        return state_dict

