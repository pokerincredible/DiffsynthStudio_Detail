"""
视频处理器的工厂与顺序组合。

本模块提供两类组件：

1. **AutoVideoProcessor**
   - 静态方法 `from_model_manager(model_manager, processor_type, **kwargs)` 根据 `processor_type` 字符串
     实例化具体处理器：`"FastBlend"` → FastBlendSmoother，`"Contrast"`/`"Sharpness"` → PILEditor 的对应 Editor，
     `"RIFE"` → RIFESmoother；均从 model_manager 取模型/设备等，便于 Pipeline 配置化加载。

2. **SequencialProcessor**
   - 持有一个 `processors` 列表，`__call__(rendered_frames, **kwargs)` 时按顺序依次调用每个 processor，
     将上一级输出作为下一级输入，用于串联「插帧 → 平滑 → 对比度/锐度」等多步后处理；
   - `from_model_manager(model_manager, configs)`：根据 configs（每项含 processor_type 与 config）批量创建处理器并组成顺序链。
"""

"""
顺序视频处理器与按类型自动创建处理器。

本模块提供两类 VideoProcessor：

1. **AutoVideoProcessor**
   - 静态方法 `from_model_manager(model_manager, processor_type, **kwargs)`：根据 `processor_type` 字符串
     创建对应的处理器实例；
   - 支持类型："FastBlend"（FastBlendSmoother）、"Contrast"（ContrastEditor）、"Sharpness"（SharpnessEditor）、
     "RIFE"（RIFESmoother）；其他类型抛出 ValueError。

2. **SequencialProcessor**
   - 将多个 VideoProcessor 按顺序组合：`__call__(rendered_frames, **kwargs)` 时依次对帧列表执行每个 processor，
     前一个的输出作为后一个的输入；
   - `from_model_manager(model_manager, configs)`：根据 configs 列表（每项含 processor_type 与 config）
     通过 AutoVideoProcessor 创建一串处理器并封装为 SequencialProcessor。

用途：在生成视频后串联「插帧 → 平滑 → 对比度/锐度」等后处理步骤，由配置驱动，无需手写多段逻辑。
"""
from .base import VideoProcessor


class AutoVideoProcessor(VideoProcessor):
    def __init__(self):
        pass

    @staticmethod
    def from_model_manager(model_manager, processor_type, **kwargs):
        if processor_type == "FastBlend":
            from .FastBlend import FastBlendSmoother
            return FastBlendSmoother.from_model_manager(model_manager, **kwargs)
        elif processor_type == "Contrast":
            from .PILEditor import ContrastEditor
            return ContrastEditor.from_model_manager(model_manager, **kwargs)
        elif processor_type == "Sharpness":
            from .PILEditor import SharpnessEditor
            return SharpnessEditor.from_model_manager(model_manager, **kwargs)
        elif processor_type == "RIFE":
            from .RIFE import RIFESmoother
            return RIFESmoother.from_model_manager(model_manager, **kwargs)
        else:
            raise ValueError(f"invalid processor_type: {processor_type}")


class SequencialProcessor(VideoProcessor):
    def __init__(self, processors=[]):
        self.processors = processors

    @staticmethod
    def from_model_manager(model_manager, configs):
        processors = [
            AutoVideoProcessor.from_model_manager(model_manager, config["processor_type"], **config["config"])
            for config in configs
        ]
        return SequencialProcessor(processors)
    
    def __call__(self, rendered_frames, **kwargs):
        for processor in self.processors:
            rendered_frames = processor(rendered_frames, **kwargs)
        return rendered_frames
