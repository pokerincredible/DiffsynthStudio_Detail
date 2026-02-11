"""
Flow Matching / Rectified Flow 风格的采样调度器（FlowMatchScheduler）。

该调度器实现了一种 **基于 sigma 轨迹的流匹配调度**：\n
- 通过 `sigma_max`、`sigma_min` 与 `shift` 等参数构造一条单调变化的 `sigmas`；\n
- 支持多种变体：反向时间、反向 sigma、额外一拍 (`extra_one_step`)、指数 shift (`exponential_shift`) 以及终端 shift 校正等；\n
- 提供适配 Flow Matching 训练目标的 `training_target` 与基于时间分布的 `training_weight`。

主要接口：

1. 初始化与时间表\n
   - 初始化时指定 `num_inference_steps`、`num_train_timesteps`、`shift`、`sigma_max`、`sigma_min` 等超参，并立即调用 `set_timesteps`；\n
   - `set_timesteps`：\n
     - 先在 \([ \sigma_{\min}, \sigma_{\max} ]` 内线性插值得到一个从高到低的 sigma 列表，并可选 `extra_one_step`；\n
     - 再根据 `inverse_timesteps` / `reverse_sigmas` / `exponential_shift` / `shift_terminal` 对曲线做重排与变形；\n
     - 最终 `timesteps = sigmas * num_train_timesteps` 作为连续时间刻度。\n
     - 若 `training=True`，还会为每个 timestep 计算一组高斯形状的权重 `linear_timesteps_weights`，用于采样分布加权训练。

2. `step(model_output, timestep, sample, to_final=False, **kwargs)`\n
   - 在当前 `timestep` 邻近的 sigma 处，按最简单的一阶流匹配公式：\n
     \[
       x_{t'} = x_t + (\\sigma' - \\sigma) \\cdot f_\\theta(x_t, t)
     \]\n
   - 其中 \(\sigma'\) 为下一步或终止 sigma（取决于 `to_final`、`inverse_timesteps`、`reverse_sigmas` 等标志）。

3. `return_to_timestep` / `add_noise`\n
   - `return_to_timestep`：在给定「当前 sample 与稳定状态 sample_stablized」下，反推出当前 timestep 的 model_output；\n
   - `add_noise`：在给定 timestep，将原图与噪声按 `sigma` 做线性插值（1-sigma 与 sigma 权重）。

4. 训练相关\n
   - `training_target`：Flow Matching 风格通常用 \(v = noise - sample\) 作为目标；\n
   - `training_weight`：根据 `linear_timesteps_weights` 返回当前 timestep 的权重，用于非均匀采样的损失缩放。\n

该调度器是 WanVideo 等 Pipeline 的默认 scheduler 之一，特别适合与 flow-matching/rectified-flow 训练目标配合使用。
"""

import torch, math



class FlowMatchScheduler():

    def __init__(
        self,
        num_inference_steps=100,
        num_train_timesteps=1000,
        shift=3.0,
        sigma_max=1.0,
        sigma_min=0.003/1.002,
        inverse_timesteps=False,
        extra_one_step=False,
        reverse_sigmas=False,
        exponential_shift=False,
        exponential_shift_mu=None,
        shift_terminal=None,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.inverse_timesteps = inverse_timesteps
        self.extra_one_step = extra_one_step
        self.reverse_sigmas = reverse_sigmas
        self.exponential_shift = exponential_shift
        self.exponential_shift_mu = exponential_shift_mu
        self.shift_terminal = shift_terminal
        self.set_timesteps(num_inference_steps)


    def set_timesteps(self, num_inference_steps=100, denoising_strength=1.0, training=False, shift=None, dynamic_shift_len=None, exponential_shift_mu=None):
        if shift is not None:
            self.shift = shift
        sigma_start = self.sigma_min + (self.sigma_max - self.sigma_min) * denoising_strength
        if self.extra_one_step:
            self.sigmas = torch.linspace(sigma_start, self.sigma_min, num_inference_steps + 1)[:-1]
        else:
            self.sigmas = torch.linspace(sigma_start, self.sigma_min, num_inference_steps)
        if self.inverse_timesteps:
            self.sigmas = torch.flip(self.sigmas, dims=[0])
        if self.exponential_shift:
            if exponential_shift_mu is not None:
                mu = exponential_shift_mu
            elif dynamic_shift_len is not None:
                mu = self.calculate_shift(dynamic_shift_len)
            else:
                mu = self.exponential_shift_mu
            self.sigmas = math.exp(mu) / (math.exp(mu) + (1 / self.sigmas - 1))
        else:
            self.sigmas = self.shift * self.sigmas / (1 + (self.shift - 1) * self.sigmas)
        if self.shift_terminal is not None:
            one_minus_z = 1 - self.sigmas
            scale_factor = one_minus_z[-1] / (1 - self.shift_terminal)
            self.sigmas = 1 - (one_minus_z / scale_factor)
        if self.reverse_sigmas:
            self.sigmas = 1 - self.sigmas
        self.timesteps = self.sigmas * self.num_train_timesteps
        if training:
            x = self.timesteps
            y = torch.exp(-2 * ((x - num_inference_steps / 2) / num_inference_steps) ** 2)
            y_shifted = y - y.min()
            bsmntw_weighing = y_shifted * (num_inference_steps / y_shifted.sum())
            self.linear_timesteps_weights = bsmntw_weighing
            self.training = True
        else:
            self.training = False


    def step(self, model_output, timestep, sample, to_final=False, **kwargs):
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        if to_final or timestep_id + 1 >= len(self.timesteps):
            sigma_ = 1 if (self.inverse_timesteps or self.reverse_sigmas) else 0
        else:
            sigma_ = self.sigmas[timestep_id + 1]
        prev_sample = sample + model_output * (sigma_ - sigma)
        return prev_sample
    

    def return_to_timestep(self, timestep, sample, sample_stablized):
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        model_output = (sample - sample_stablized) / sigma
        return model_output
    
    
    def add_noise(self, original_samples, noise, timestep):
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        sample = (1 - sigma) * original_samples + sigma * noise
        return sample
    

    def training_target(self, sample, noise, timestep):
        target = noise - sample
        return target
    

    def training_weight(self, timestep):
        timestep_id = torch.argmin((self.timesteps - timestep.to(self.timesteps.device)).abs())
        weights = self.linear_timesteps_weights[timestep_id]
        return weights
    
    
    def calculate_shift(
        self,
        image_seq_len,
        base_seq_len: int = 256,
        max_seq_len: int = 8192,
        base_shift: float = 0.5,
        max_shift: float = 0.9,
    ):
        m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
        b = base_shift - m * base_seq_len
        mu = image_seq_len * m + b
        return mu
