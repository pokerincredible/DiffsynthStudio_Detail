"""
视频后处理器的抽象基类。

本模块定义所有「视频帧后处理」组件的统一接口：

- `VideoProcessor`：抽象基类，子类需实现 `__call__(self, rendered_frames, **kwargs)`，
  接收生成/渲染得到的帧列表（如 `list[PIL.Image]` 或 `list[np.ndarray]`），返回处理后的帧列表；
  用于在 Pipeline 生成视频后做平滑、对比度/锐度调整、插帧等后处理，与 `SequencialProcessor`、
  `AutoVideoProcessor` 及具体实现（RIFE、FastBlend、PILEditor）配合使用。
"""


"""
视频后处理器的抽象基类。

本模块定义所有视频后处理器（如插帧、平滑、调色）的统一接口：

- **VideoProcessor**：抽象基类；
  - `__call__(self, ...)` 需在子类中实现，通常签名为 `(self, rendered_frames, **kwargs)`，
    输入为生成/渲染得到的帧列表（如 PIL.Image 或 numpy 数组），返回处理后的帧列表；
  - 用于在 Pipeline 生成视频后对帧序列做二次处理（RIFE 插帧、FastBlend 平滑、PILEditor 对比度/锐度等）。

子类示例：见 `SequencialProcessor`、`RIFESmoother`、`FastBlendSmoother`、`ContrastEditor`、`SharpnessEditor` 等。
"""


class VideoProcessor:
    def __init__(self):
        pass

    def __call__(self):
        raise NotImplementedError
