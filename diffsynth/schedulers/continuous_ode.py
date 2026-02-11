"""
连续 ODE 风格的采样调度器（Continuous ODE Scheduler）。

该调度器将扩散过程看成一条随 \(\sigma\) 变化的 **常微分方程轨迹**：\n
- 在 \([\sigma_{\max}, \sigma_{\min}]\) 上构造一条平滑的噪声曲线；\n
- 将模型输出视为 ODE 右端项，对样本沿这条曲线进行积分，从而完成去噪。

主要接口：

1. `set_timesteps(num_inference_steps, denoising_strength=1.0, ...)`\n
   - 先在 \([1-\text{strength}, 1]\) 上均匀采样 ramp；\n
   - 在线性空间对 \(\sigma^{1/\rho}\) 做插值，再取 \(\rho\) 次方得到 `self.sigmas`；\n
   - `self.timesteps = log(self.sigmas) * 0.25`：作为模型输入的连续时间标量。

2. `step(model_output, timestep, sample, to_final=False)`\n
   - 根据当前 `timestep` 最近的 index 查到 `sigma` 与下一步 `sigma_`；\n
   - 先将 sample 还原为「稳定表征」 estimated_sample，再按 ODE 近似公式积分到下一个 `sigma_`；\n
   - 当 `to_final=True` 或已经到达最后一个时间步时，直接返回 estimated_sample 作为最终结果。

3. `add_noise` / `training_target` / `training_weight`\n
   - `add_noise`：在给定 timestep 对原始样本加上对应方差的噪声；\n
   - `training_target`：给出在该 sigma 下模型应拟合的目标（结合 sample 与 noise）；\n
   - `training_weight`：返回每个 timestep 的损失权重，通常与 \( (1 + \sigma^2)^{1/2} / \sigma \) 成正比。

适合希望使用连续时间视角（如部分 ODE/Flow Matching 论文中的设定）来统一训练与采样时使用。
"""

import torch


class ContinuousODEScheduler():

    def __init__(self, num_inference_steps=100, sigma_max=700.0, sigma_min=0.002, rho=7.0):
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.rho = rho
        self.set_timesteps(num_inference_steps)


    def set_timesteps(self, num_inference_steps=100, denoising_strength=1.0, **kwargs):
        ramp = torch.linspace(1-denoising_strength, 1, num_inference_steps)
        min_inv_rho = torch.pow(torch.tensor((self.sigma_min,)), (1 / self.rho))
        max_inv_rho = torch.pow(torch.tensor((self.sigma_max,)), (1 / self.rho))
        self.sigmas = torch.pow(max_inv_rho + ramp * (min_inv_rho - max_inv_rho), self.rho)
        self.timesteps = torch.log(self.sigmas) * 0.25


    def step(self, model_output, timestep, sample, to_final=False):
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        sample *= (sigma*sigma + 1).sqrt()
        estimated_sample = -sigma / (sigma*sigma + 1).sqrt() * model_output + 1 / (sigma*sigma + 1) * sample
        if to_final or timestep_id + 1 >= len(self.timesteps):
            prev_sample = estimated_sample
        else:
            sigma_ = self.sigmas[timestep_id + 1]
            derivative = 1 / sigma * (sample - estimated_sample)
            prev_sample = sample + derivative * (sigma_ - sigma)
            prev_sample /= (sigma_*sigma_ + 1).sqrt()
        return prev_sample
    

    def return_to_timestep(self, timestep, sample, sample_stablized):
        # This scheduler doesn't support this function.
        pass
    
    
    def add_noise(self, original_samples, noise, timestep):
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        sample = (original_samples + noise * sigma) / (sigma*sigma + 1).sqrt()
        return sample
    

    def training_target(self, sample, noise, timestep):
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        target = (-(sigma*sigma + 1).sqrt() / sigma + 1 / (sigma*sigma + 1).sqrt() / sigma) * sample + 1 / (sigma*sigma + 1).sqrt() * noise
        return target
    

    def training_weight(self, timestep):
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        weight = (1 + sigma*sigma).sqrt() / sigma
        return weight
