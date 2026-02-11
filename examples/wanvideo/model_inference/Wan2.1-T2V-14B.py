import torch
from PIL import Image
from diffsynth import save_video, VideoData
from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig

"""
Wan2.1-T2V-14B 推理示例脚本（Text-to-Video）。

该脚本演示了如何：
1. 使用 `WanVideoPipeline.from_pretrained` 从 Wan-AI Hub 上加载 Wan2.1 文生视频模型；
2. 通过 prompt / negative_prompt 构造文本条件，调用管线生成视频；
3. 使用 `save_video` 将生成结果保存为 mp4 文件。

你可以把它当作最小可运行示例，在此基础上修改提示词、参数或封装为接口服务。
"""

# 1. 构建 WanVideoPipeline
# - torch_dtype: 使用 bfloat16 以更好利用高端 GPU 的 TensorCore；
# - device: 把主干推理放在 CUDA GPU 上；
# - model_configs: 描述从哪个仓库加载哪些文件，WanVideoPipeline 内部会根据 pattern 自动匹配文件。
pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        # diffusion 主模型（时空 UNet）
        ModelConfig(model_id="Wan-AI/Wan2.1-T2V-14B", origin_file_pattern="diffusion_pytorch_model*.safetensors", offload_device="cpu"),
        # 文本编码器（T5 / UMT5 等）
        ModelConfig(model_id="Wan-AI/Wan2.1-T2V-14B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth", offload_device="cpu"),
        # 图像 / 视频 VAE，用于像素空间与潜空间之间的编码 / 解码
        ModelConfig(model_id="Wan-AI/Wan2.1-T2V-14B", origin_file_pattern="Wan2.1_VAE.pth", offload_device="cpu"),
    ],
)

# 2. 开启显存管理策略
#    enable_vram_management 会对内部各个模块做「按需在显存和 CPU 之间迁移」，
#    以在保持速度的同时尽量降低峰值显存占用，非常适合 14B 这类大模型单卡推理。
pipe.enable_vram_management()

# 3. 文生视频推理（Text-to-Video）
#    这里只展示最核心的几个参数：
#    - prompt / negative_prompt: 正向和反向提示词；
#    - seed: 控制随机性；
#    - tiled: 是否开启空间/时间切块推理以进一步节省显存。
video = pipe(
    prompt=(
        "一名宇航员身穿太空服，面朝镜头骑着一匹机械马在火星表面驰骋。"
        "红色的荒凉地表延伸至远方，点缀着巨大的陨石坑和奇特的岩石结构。"
        "机械马的步伐稳健，扬起微弱的尘埃，展现出未来科技与原始探索的完美结合。"
        "宇航员手持操控装置，目光坚定，仿佛正在开辟人类的新疆域。"
        "背景是深邃的宇宙和蔚蓝的地球，画面既科幻又充满希望，让人不禁畅想未来的星际生活。"
    ),
    negative_prompt=(
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
        "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
        "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
        "三条腿，背景人很多，倒着走"
    ),
    seed=0,
    tiled=True,
)

# 4. 保存视频到本地文件
# - fps: 每秒帧数，直接影响视频播放速度；
# - quality: 编码质量，数值越大质量越好、文件越大。
save_video(video, "video1.mp4", fps=15, quality=5)
