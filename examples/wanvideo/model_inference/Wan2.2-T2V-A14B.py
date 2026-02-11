import torch
from diffsynth import save_video
from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig

"""
Wan2.2-T2V-A14B 推理示例（Text-to-Video，高低噪声模型组合）。

与 Wan2.1 不同，Wan2.2 将 diffusion 模型拆分为：
  - high_noise_model：负责高噪声阶段的扩散反演；
  - low_noise_model：负责低噪声阶段的细节恢复。

本脚本说明：
1. 如何在 `model_configs` 中同时注册高噪声 / 低噪声 UNet；
2. 如何复用 Wan2.1 版本的文本编码器和 VAE；
3. 如何调用管线完成一次 T2V 推理并保存结果。
"""

# 1. 构建 WanVideoPipeline
pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        # 高噪声段 diffusion 模型
        ModelConfig(
            model_id="Wan-AI/Wan2.2-T2V-A14B",
            origin_file_pattern="high_noise_model/diffusion_pytorch_model*.safetensors",
            offload_device="cpu",
        ),
        # 低噪声段 diffusion 模型
        ModelConfig(
            model_id="Wan-AI/Wan2.2-T2V-A14B",
            origin_file_pattern="low_noise_model/diffusion_pytorch_model*.safetensors",
            offload_device="cpu",
        ),
        # 文本编码器仍然沿用 Wan2.1 系列
        ModelConfig(
            model_id="Wan-AI/Wan2.2-T2V-A14B",
            origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
            offload_device="cpu",
        ),
        # VAE 也沿用 Wan2.1 版权重
        ModelConfig(
            model_id="Wan-AI/Wan2.2-T2V-A14B",
            origin_file_pattern="Wan2.1_VAE.pth",
            offload_device="cpu",
        ),
    ],
)

# 2. 同样开启显存管理，以在单卡上运行 14B 模型
pipe.enable_vram_management()

# 3. 文生视频推理
video = pipe(
    prompt="Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
    negative_prompt=(
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
        "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，"
        "畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
    ),
    seed=0,
    tiled=True,
)

# 4. 保存生成结果
save_video(video, "video1.mp4", fps=15, quality=5)
