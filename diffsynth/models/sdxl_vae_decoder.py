"""
Stable Diffusion XL（SDXL）的 VAE 解码器。

本文件在 SD 1.x VAE 解码器基础上做 SDXL 适配：

1. **与 SD 1.x 的差异**
   - 继承 `SDVAEDecoder`，仅覆盖 `scaling_factor = 0.13025`，与 sdxl_vae_encoder 一致；
   - 可选 `upcast_to_float32` 在解码时提升数值稳定性，由 state_dict_converter 返回的 config 控制。

2. **用途**
   - 在 SDXL Pipeline 中，扩散采样得到的潜变量经本解码器还原为 RGB 图像输出。
"""
from .sd_vae_decoder import SDVAEDecoder, SDVAEDecoderStateDictConverter


class SDXLVAEDecoder(SDVAEDecoder):
    def __init__(self, upcast_to_float32=True):
        super().__init__()
        self.scaling_factor = 0.13025

    @staticmethod
    def state_dict_converter():
        return SDXLVAEDecoderStateDictConverter()
    

class SDXLVAEDecoderStateDictConverter(SDVAEDecoderStateDictConverter):
    def __init__(self):
        super().__init__()

    def from_diffusers(self, state_dict):
        state_dict = super().from_diffusers(state_dict)
        return state_dict, {"upcast_to_float32": True}
    
    def from_civitai(self, state_dict):
        state_dict = super().from_civitai(state_dict)
        return state_dict, {"upcast_to_float32": True}
