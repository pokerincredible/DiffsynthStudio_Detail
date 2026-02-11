"""
LoRA 权重通用加载器。

本模块提供 `GeneralLoRALoader`，用于将 LoRA 权重直接 **合并到原始模型权重中**（权重打补丁），而不是以额外模块方式注入：

1. **命名约定解析**
   - `get_name_dict` 会从 LoRA state_dict 中解析出目标层名与对应的 `.lora_B.` / `.lora_A.` 键；
   - 会去掉中间的 `lora_B` 片段与末尾的权重名，并可忽略前缀 `diffusion_model.`，得到真实模块路径。

2. **权重合并策略**
   - `load` 对每个匹配模块执行：`W_new = W_orig + alpha * (W_B @ W_A)`；
   - 对卷积层，会先 squeeze 掉卷积核的空间维，再恢复为 (out, in, k, k) 形状；
   - 支持指定 `device` 与 `torch_dtype`，方便在 CPU/GPU、fp16/bf16 等环境下快速注入 LoRA。

3. **适用场景**
   - 将训练好的 LoRA 永久合并进底模，用于推理部署或导出单一 ckpt/safetensors；
   - 支持绝大多数遵循 “lora_A/lora_B 命名规范” 的 LoRA 权重（如 SD/SDXL/Wan 等模型的 LoRA）。 
"""

import torch


class GeneralLoRALoader:
    def __init__(self, device="cpu", torch_dtype=torch.float32):
        self.device = device
        self.torch_dtype = torch_dtype
    
    
    def get_name_dict(self, lora_state_dict):
        lora_name_dict = {}
        for key in lora_state_dict:
            if ".lora_B." not in key:
                continue
            keys = key.split(".")
            if len(keys) > keys.index("lora_B") + 2:
                keys.pop(keys.index("lora_B") + 1)
            keys.pop(keys.index("lora_B"))
            if keys[0] == "diffusion_model":
                keys.pop(0)
            keys.pop(-1)
            target_name = ".".join(keys)
            lora_name_dict[target_name] = (key, key.replace(".lora_B.", ".lora_A."))
        return lora_name_dict


    def load(self, model: torch.nn.Module, state_dict_lora, alpha=1.0):
        updated_num = 0
        lora_name_dict = self.get_name_dict(state_dict_lora)
        for name, module in model.named_modules():
            if name in lora_name_dict:
                weight_up = state_dict_lora[lora_name_dict[name][0]].to(device=self.device, dtype=self.torch_dtype)
                weight_down = state_dict_lora[lora_name_dict[name][1]].to(device=self.device, dtype=self.torch_dtype)
                if len(weight_up.shape) == 4:
                    weight_up = weight_up.squeeze(3).squeeze(2)
                    weight_down = weight_down.squeeze(3).squeeze(2)
                    weight_lora = alpha * torch.mm(weight_up, weight_down).unsqueeze(2).unsqueeze(3)
                else:
                    weight_lora = alpha * torch.mm(weight_up, weight_down)
                state_dict = module.state_dict()
                state_dict["weight"] = state_dict["weight"].to(device=self.device, dtype=self.torch_dtype) + weight_lora
                module.load_state_dict(state_dict)
                updated_num += 1
        print(f"{updated_num} tensors are updated by LoRA.")
