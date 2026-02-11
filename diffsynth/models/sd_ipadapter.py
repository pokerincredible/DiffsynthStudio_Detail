"""
Stable Diffusion 1.x 的 IP-Adapter 实现（图像条件注入）。

本文件实现 SD 1.x 上的 IP-Adapter，通过「参考图」条件控制生成风格/内容：

1. **图像编码与投影**
   - `IpAdapterCLIPImageEmbedder`：继承 SVDImageEncoder，用 CLIPImageProcessor 预处理图像后得到 CLIP 视觉特征；
   - 输出维度与 SD 1.x 的 cross_attention_dim（768）兼容，供 image_proj 使用。

2. **SDIpAdapter**
   - `image_proj`：将 CLIP 图像 embedding 投影为多组 token（IpAdapterImageProjModel），对应 cross_attention_dim=768、clip_extra_context_tokens=4；
   - `ipadapter_modules`：多组 to_k_ip / to_v_ip（IpAdapterModule），按 call_block_id 注入到 sd_unet 的指定 Transformer block；
   - forward 时对每个目标 block 生成 ip_k、ip_v，在 Pipeline 中与文本 k/v 拼接或加权，实现图像条件控制。

3. **与 SDXL 的关系**
   - 本模块复用 sdxl_ipadapter 的 IpAdapterImageProjModel、IpAdapterModule 类，但 shape_list 与 call_block_id 按 SD 1.x UNet 的层与维度配置。
"""
from .svd_image_encoder import SVDImageEncoder
from .sdxl_ipadapter import IpAdapterImageProjModel, IpAdapterModule, SDXLIpAdapterStateDictConverter
from transformers import CLIPImageProcessor
import torch


class IpAdapterCLIPImageEmbedder(SVDImageEncoder):
    def __init__(self):
        super().__init__()
        self.image_processor = CLIPImageProcessor()

    def forward(self, image):
        pixel_values = self.image_processor(images=image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(device=self.embeddings.class_embedding.device, dtype=self.embeddings.class_embedding.dtype)
        return super().forward(pixel_values)


class SDIpAdapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        shape_list = [(768, 320)] * 2 + [(768, 640)] * 2 + [(768, 1280)] * 5 + [(768, 640)] * 3  + [(768, 320)] * 3 + [(768, 1280)] * 1
        self.ipadapter_modules = torch.nn.ModuleList([IpAdapterModule(*shape) for shape in shape_list])
        self.image_proj = IpAdapterImageProjModel(cross_attention_dim=768, clip_embeddings_dim=1024, clip_extra_context_tokens=4)
        self.set_full_adapter()

    def set_full_adapter(self):
        block_ids = [1, 4, 9, 12, 17, 20, 40, 43, 46, 50, 53, 56, 60, 63, 66, 29]
        self.call_block_id = {(i, 0): j for j, i in enumerate(block_ids)}

    def set_less_adapter(self):
        # IP-Adapter for SD v1.5 doesn't support this feature.
        self.set_full_adapter()

    def forward(self, hidden_states, scale=1.0):
        hidden_states = self.image_proj(hidden_states)
        hidden_states = hidden_states.view(1, -1, hidden_states.shape[-1])
        ip_kv_dict = {}
        for (block_id, transformer_id) in self.call_block_id:
            ipadapter_id = self.call_block_id[(block_id, transformer_id)]
            ip_k, ip_v = self.ipadapter_modules[ipadapter_id](hidden_states)
            if block_id not in ip_kv_dict:
                ip_kv_dict[block_id] = {}
            ip_kv_dict[block_id][transformer_id] = {
                "ip_k": ip_k,
                "ip_v": ip_v,
                "scale": scale
            }
        return ip_kv_dict

    @staticmethod
    def state_dict_converter():
        return SDIpAdapterStateDictConverter()


class SDIpAdapterStateDictConverter(SDXLIpAdapterStateDictConverter):
    def __init__(self):
        pass
