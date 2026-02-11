"""
Stable Diffusion XL（SDXL）的 VAE 编码器。

本文件在 SD 1.x VAE 编码器基础上做 SDXL 适配：

1. **与 SD 1.x 的差异**
   - 继承 `SDVAEEncoder`，仅覆盖 `scaling_factor = 0.13025`（SDXL 标准），与 sdxl_vae_decoder 一致；
   - 可选 `upcast_to_float32` 在编码时提升数值稳定性（由 state_dict_converter 返回的 config 传入）。

2. **用途**
   - 在 SDXL Pipeline 中，RGB 图像经本编码器得到潜变量，再送入 sdxl_unet 做扩散；解码使用 sdxl_vae_decoder。
"""
from .sd_vae_encoder import SDVAEEncoderStateDictConverter, SDVAEEncoder


class SDXLVAEEncoder(SDVAEEncoder):
    def __init__(self, upcast_to_float32=True):
        super().__init__()
        self.scaling_factor = 0.13025
    
    @staticmethod
    def state_dict_converter():
        return SDXLVAEEncoderStateDictConverter()


class SDXLVAEEncoderStateDictConverter(SDVAEEncoderStateDictConverter):
    def __init__(self):
        super().__init__()

    def from_diffusers(self, state_dict):
        state_dict = super().from_diffusers(state_dict)
        return state_dict, {"upcast_to_float32": True}
    
    def from_civitai(self, state_dict):
        state_dict = super().from_civitai(state_dict)
        return state_dict, {"upcast_to_float32": True}
