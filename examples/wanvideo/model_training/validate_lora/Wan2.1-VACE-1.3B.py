"""
Wan2.1-VACE-1.3B LoRA 验证脚本（Video As Conditional Editing，VACE）。

该脚本用于快速验证在 Wan2.1-VACE-1.3B 上训练得到的 LoRA 权重是否工作正常：
1. 加载基础的 VACE 模型（扩散 + 文本编码器 + VAE）；
2. 将 LoRA 加载到 VACE 分支（`pipe.vace`）上；
3. 使用「软边缘引导视频 + 参考帧 + 文本」进行条件编辑生成一段视频。
"""

import torch
from PIL import Image
from diffsynth import save_video, VideoData
from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig


# 1. 构建 WanVideoPipeline 基础 VACE 模型
#    - model_id: Wan-AI/Wan2.1-VACE-1.3B，表示 1.3B 规模的 VACE 模型；
#    - 三个 ModelConfig 分别对应：扩散模型 / 文本编码器 / VAE。
pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        # VACE 任务的时空扩散网络
        ModelConfig(
            model_id="Wan-AI/Wan2.1-VACE-1.3B",
            origin_file_pattern="diffusion_pytorch_model*.safetensors",
            offload_device="cpu",
        ),
        # 文本编码器，用于将 prompt 编码成条件特征
        ModelConfig(
            model_id="Wan-AI/Wan2.1-VACE-1.3B",
            origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
            offload_device="cpu",
        ),
        # VAE：负责像素空间与潜空间的互相转换
        ModelConfig(
            model_id="Wan-AI/Wan2.1-VACE-1.3B",
            origin_file_pattern="Wan2.1_VAE.pth",
            offload_device="cpu",
        ),
    ],
)

# 2. 在 VACE 分支上加载 LoRA 权重
#    - pipe.vace: WanVideoPipeline 中专门负责 VACE 的子模块；
#    - epoch-4.safetensors: 已训练好的 LoRA 权重文件；
#    - alpha: LoRA 强度系数。
pipe.load_lora(pipe.vace, "models/train/Wan2.1-VACE-1.3B_lora/epoch-4.safetensors", alpha=1)

# 3. 开启显存管理，降低单卡显存压力
pipe.enable_vram_management()

# 4. 准备 VACE 输入：
#    - vace_video: 通常是某种「结构/边缘/语义」引导视频，这里使用 softedge 视频；
#    - vace_reference_image: 参考图像（如原始 RGB 帧），提供外观信息。
video = VideoData("data/example_video_dataset/video1_softedge.mp4", height=480, width=832)
# 将 VideoData 对象切成前 49 帧，保证与 num_frames 对齐
video = [video[i] for i in range(49)]
reference_image = VideoData("data/example_video_dataset/video1.mp4", height=480, width=832)[0]

# 5. 进行 VACE 推理
#    - prompt: 文本描述希望「从日落到夜晚，小镇灯光、房屋、河流」这样的变化；
#    - negative_prompt: 反向提示，用于压制不想要的图像特征；
#    - vace_video: 作为条件输入的视频，控制运动结构或边缘信息；
#    - vace_reference_image: 参考图像，提供内容/风格；
#    - num_frames: 输出视频帧数，需与 vace_video 长度匹配；
#    - seed / tiled: 控制随机性与显存策略。
video = pipe(
    prompt="from sunset to night, a small town, light, house, river",
    negative_prompt=(
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
        "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
        "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
    ),
    vace_video=video,
    vace_reference_image=reference_image,
    num_frames=49,
    seed=1,
    tiled=True,
)

# 6. 保存结果视频，方便与不同 LoRA / 不同配置进行对比
save_video(video, "video_Wan2.1-VACE-1.3B.mp4", fps=15, quality=5)
