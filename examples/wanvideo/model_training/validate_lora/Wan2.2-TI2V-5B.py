"""
Wan2.2-TI2V-5B LoRA 验证脚本（Text/Image to Video）。

该脚本的主要目的：
1. 加载 Wan2.2-TI2V-5B 的 **基础模型**（扩散模型 + 文本编码器 + VAE）；
2. 在指定模块（`pipe.dit`）上加载已经训练好的 **LoRA 权重**，并设置强度 `alpha`；
3. 使用一张输入图像 + 文本提示词，生成一段短视频，用于快速检查 LoRA 微调效果。
"""

import torch
from PIL import Image
from diffsynth import save_video, VideoData, load_state_dict
from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig
from modelscope import dataset_snapshot_download


# 1. 构建 WanVideoPipeline 基础模型
#    - torch_dtype: 使用 bfloat16 提升算力利用率；
#    - device: 主推理设备为 CUDA；
#    - model_configs: 描述从哪个模型仓库加载哪些组件。
pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        # 文本编码器（T5 / UMT5 等）
        ModelConfig(
            model_id="Wan-AI/Wan2.2-TI2V-5B",
            origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
            offload_device="cpu",
        ),
        # 主 diffusion 模型（用于 TI2V 任务）
        ModelConfig(
            model_id="Wan-AI/Wan2.2-TI2V-5B",
            origin_file_pattern="diffusion_pytorch_model*.safetensors",
            offload_device="cpu",
        ),
        # VAE（编码/解码视频帧到潜空间）
        ModelConfig(
            model_id="Wan-AI/Wan2.2-TI2V-5B",
            origin_file_pattern="Wan2.2_VAE.pth",
            offload_device="cpu",
        ),
    ],
)

# 2. 在 diffusion 模块（通常是时序 DiT）上加载 LoRA 权重
#    - pipe.dit: Wan2.2-TI2V 中的主时序扩散模块；
#    - epoch-4.safetensors: 训练好的 LoRA checkpoint；
#    - alpha: LoRA 强度（1 表示完全应用 LoRA 学到的增量）。
pipe.load_lora(pipe.dit, "models/train/Wan2.2-TI2V-5B_lora/epoch-4.safetensors", alpha=1)

# 3. 开启显存管理，以便更好地在单卡上运行 5B 级别模型
pipe.enable_vram_management()

# 4. 准备输入图像
#    - VideoData: 这里用一个视频文件作为数据来源；
#    - 通过索引 [0] 取出第一帧作为静态图像输入。
input_image = VideoData("data/example_video_dataset/video1.mp4", height=480, width=832)[0]

# 5. 进行 TI2V 推理
#    - prompt: 文本提示，描述期望的时间变化和场景内容；
#    - negative_prompt: 反向提示，用于抑制不希望出现的画面特征；
#    - input_image: 指定起始图像（可理解为 I2V 起始帧）；
#    - num_frames: 要生成的视频帧数；
#    - seed: 随机种子，便于结果复现；
#    - tiled: 开启空间/时间切块推理，降低显存占用。
video = pipe(
    prompt="from sunset to night, a small town, light, house, river",
    negative_prompt=(
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
        "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，"
        "畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
    ),
    input_image=input_image,
    num_frames=49,
    seed=1,
    tiled=True,
)

# 6. 保存生成视频到本地，便于肉眼对比不同 LoRA 或不同配置的效果
save_video(video, "video_Wan2.2-TI2V-5B.mp4", fps=15, quality=5)
