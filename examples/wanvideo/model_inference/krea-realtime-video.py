"""
Krea Realtime Video 推理示例。

该脚本展示了如何在 DiffSynthStudio 的 WanVideoPipeline 中：
1. 使用社区实时视频模型 `krea/krea-realtime-video` 作为 diffusion 主干；
2. 复用 Wan2.1 系列的文本编码器和 VAE；
3. 通过较少的采样步数（如 6 步）实现快速视频生成。
"""

import torch
from diffsynth import save_video
from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig


# 1. 构建 WanVideoPipeline
pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        # 主 diffusion 模型来自 Krea Realtime Video 仓库
        ModelConfig(
            model_id="krea/krea-realtime-video",
            origin_file_pattern="krea-realtime-video-14b.safetensors",
            offload_device="cpu",
        ),
        # 复用 Wan2.1 T2V 的文本编码器
        ModelConfig(
            model_id="Wan-AI/Wan2.1-T2V-14B",
            origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
            offload_device="cpu",
        ),
        # 复用 Wan2.1 的 VAE
        ModelConfig(
            model_id="Wan-AI/Wan2.1-T2V-14B",
            origin_file_pattern="Wan2.1_VAE.pth",
            offload_device="cpu",
        ),
    ],
)

# 2. 开启显存管理，便于在单卡上做实时推理
pipe.enable_vram_management()

# 3. 文生视频推理
#    - num_inference_steps: 采样步数，数值越小速度越快，但质量可能略降；
#    - num_frames: 生成视频帧数；
#    - cfg_scale: CFG 比例，一般实时场景会设置较小值以降低推理成本；
#    - sigma_shift: 控制噪声分布平移，影响运动感与稳定性。
video = pipe(
    prompt="a cat sitting on a boat",
    num_inference_steps=6,
    num_frames=81,
    seed=0,
    tiled=True,
    cfg_scale=1,
    sigma_shift=20,
)

# 4. 保存结果
save_video(video, "video1.mp4", fps=15, quality=5)
