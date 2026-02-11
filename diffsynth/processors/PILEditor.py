"""
PIL 图像增强类视频处理器（对比度、锐度）。

本模块提供基于 PIL.ImageEnhance 的轻量级视频后处理，对每一帧做对比度或锐度调整：

1. **ContrastEditor**
   - 使用 `ImageEnhance.Contrast(image).enhance(rate)` 对每帧做对比度增强/减弱；
   - `rate`：大于 1 提高对比度，小于 1 降低；默认 1.5；
   - `from_model_manager`：不依赖 model_manager，仅用 **kwargs 传入参数（如 rate），便于配置化创建。

2. **SharpnessEditor**
   - 使用 `ImageEnhance.Sharpness(image).enhance(rate)` 对每帧做锐化/柔化；
   - `rate` 含义同上；常用于生成视频的轻微锐化以提升观感。

两者均实现 VideoProcessor 接口：`__call__(rendered_frames, **kwargs)` 返回处理后的 PIL.Image 列表。
"""
from PIL import ImageEnhance
from .base import VideoProcessor


class ContrastEditor(VideoProcessor):
    def __init__(self, rate=1.5):
        self.rate = rate

    @staticmethod
    def from_model_manager(model_manager, **kwargs):
        return ContrastEditor(**kwargs)
    
    def __call__(self, rendered_frames, **kwargs):
        rendered_frames = [ImageEnhance.Contrast(i).enhance(self.rate) for i in rendered_frames]
        return rendered_frames


class SharpnessEditor(VideoProcessor):
    def __init__(self, rate=1.5):
        self.rate = rate

    @staticmethod
    def from_model_manager(model_manager, **kwargs):
        return SharpnessEditor(**kwargs)
    
    def __call__(self, rendered_frames, **kwargs):
        rendered_frames = [ImageEnhance.Sharpness(i).enhance(self.rate) for i in rendered_frames]
        return rendered_frames
