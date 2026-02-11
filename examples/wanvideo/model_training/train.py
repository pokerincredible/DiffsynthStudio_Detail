import torch, os, json
from diffsynth import load_state_dict
from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig
from diffsynth.trainers.utils import DiffusionTrainingModule, ModelLogger, launch_training_task, wan_parser
from diffsynth.trainers.unified_dataset import UnifiedDataset, LoadVideo, LoadAudio, ImageCropAndResize, ToAbsolutePath

# 关闭 HuggingFace tokenizer 的多进程，否则在多进程训练时容易产生
# 无意义的警告信息（并且几乎不会带来性能收益）
os.environ["TOKENIZERS_PARALLELISM"] = "false"



class WanTrainingModule(DiffusionTrainingModule):
    """
    WanVideo 训练模块封装。

    该类继承自通用的 `DiffusionTrainingModule`，主要负责：

    1. **从配置加载 WanVideoPipeline**：
       - 利用 `ModelConfig` 描述各个子模型（UNet、VAE、文本编码器、音频编码器等）的来源。
       - 根据 `model_paths` 或 `model_id_with_origin_paths` 构造出完整的 `model_configs` 列表。
    2. **切换到训练模式 / LoRA 训练**：
       - 通过 `switch_pipe_to_training_mode` 冻结或解冻指定模块参数。
       - 当指定 `lora_base_model` 时，会为对应模块注入 LoRA 层，仅训练 LoRA 权重。
    3. **接收来自 `UnifiedDataset` 的原始样本并做预处理**：
       - 在 `forward_preprocess` 中，把数据集样本字典转换为 WanVideoPipeline `training_loss` 所需的参数。
       - 对 CFG 正向 / 负向提示词做拆分，并补齐其他共享输入（视频、分辨率、时间长度等）。
    4. **真正计算 loss**：
       - 在 `forward` 中收集 `pipe.in_iteration_models` 对应的子模型，并调用 `pipe.training_loss` 得到标量 loss。

    因为训练循环（优化器、梯度累积、分布式等）在 `launch_training_task` 中统一处理，
    该模块只关心「一次前向计算如何从样本得到 loss」。
    """
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None, audio_processor_config=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="q,k,v,o,ffn.0,ffn.2", lora_rank=32, lora_checkpoint=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
    ):
        super().__init__()
        # ===== 1. 根据传入参数解析模型配置并构建 Pipeline =====
        # 这里会把用户通过命令行指定的：
        #   - model_paths: 本地权重路径（例如 *.safetensors / *.pth）
        #   - model_id_with_origin_paths: Hub 模型仓库 + 权重文件 pattern
        # 统一转换为一个列表，每个元素是 ModelConfig，用于告诉 WanVideoPipeline 如何加载各个子模块。
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, enable_fp8_training=False)

        # 如果需要音频条件（如 TTA / A2V 等任务），这里将 audio_processor 配置转换为 ModelConfig
        # 约定格式：`model_id:origin_file_pattern`
        if audio_processor_config is not None:
            audio_processor_config = ModelConfig(model_id=audio_processor_config.split(":")[0], origin_file_pattern=audio_processor_config.split(":")[1])

        # 从预训练权重中构建 WanVideoPipeline。
        # - 默认 dtype 为 bfloat16，以便在 A100 / H100 等 GPU 上获得更好的性能与数值稳定性；
        # - 这里先把模型初始化在 CPU 上，然后后续由训练框架负责放到正确的设备（单卡/多卡）。
        self.pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cpu", model_configs=model_configs, audio_processor_config=audio_processor_config)
        
        # ===== 2. 切换到训练模式并配置可训练参数 / LoRA =====
        # 该函数会根据：
        #   - trainable_models: 需要参与训练的模块名称列表（例如 "unet,vae"）
        #   - lora_base_model / lora_target_modules / lora_rank: LoRA 训练相关配置
        # 来决定：
        #   - 哪些模块需要解冻梯度；
        #   - 是否在对应模块上注入 LoRA 层，仅训练低秩适配器参数。
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint=lora_checkpoint,
            enable_fp8_training=False,
        )
        
        # ===== 3. 缓存训练过程中需要用到的其他配置 =====
        # 是否使用 Gradient Checkpointing（以显存换计算）
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        # 额外输入键名，例如 "input_image,end_image,reference_image" 等，
        # 这些键会从数据样本中提取并传入 Pipeline。
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        # 控制训练时的时间步采样区间（用于自定义训练噪声调度）
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        
        
    def forward_preprocess(self, data):
        """
        将数据集样本 `data` 转换为 WanVideoPipeline 训练所需的输入参数。

        参数说明：
        - data: 由 `UnifiedDataset` 返回的一个字典，一般包含：
            - "prompt": 文本提示词（字符串）
            - "video": 视频帧列表，每一帧是 PIL.Image / Tensor
            - 可能还包含如 "reference_image"、"input_audio" 等额外键。

        返回值：
        - 一个新的 dict，包含 CFG 正向 / 负向提示词以及所有共享参数，
          会直接展开传入 `self.pipe.training_loss(**models, **inputs)`。
        """
        # ===== 1. CFG 相关参数（对正向 / 负向分开处理） =====
        # 正向分支：使用真实的 prompt
        inputs_posi = {"prompt": data["prompt"]}
        # 负向分支：如需使用 negative_prompt，可在上游 Dataset 或这里扩展
        inputs_nega = {}
        
        # ===== 2. 与 CFG 无关的共享参数 =====
        inputs_shared = {
            # 在训练场景下，`data["video"]` 通常是一个长度为 T 的列表，包含 T 帧图像。
            "input_video": data["video"],
            # 高度 / 宽度从第一帧推断，这里的 unit 仍是像素单位。
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            # 帧数也从列表长度推断
            "num_frames": len(data["video"]),
            # ===== 以下参数影响噪声、采样和显存策略，如无特别需求不建议修改 =====
            # CFG scale：一般在训练 loss 中会固定为 1，由 loss 内部处理条件 / 无条件分支
            "cfg_scale": 1,
            # 是否对视频进行切块推理 / 训练以降低显存开销
            "tiled": False,
            # 随机数设备，与 Pipeline 当前所在设备保持一致
            "rand_device": self.pipe.device,
            # Gradient Checkpointing / Offload 相关开关
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            # 是否在训练时合并不同 CFG 分支的中间结果
            "cfg_merge": False,
            # VACE 相关系数，控制 edit 强度等
            "vace_scale": 1,
            # 在 [min_timestep_boundary, max_timestep_boundary] 范围内采样时间步，
            # 便于自定义训练 Region（例如仅在中高噪声阶段训练）。
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        
        # ===== 3. 处理额外输入 =====
        # 用户可以通过命令行指定 `--extra_inputs`，例如：
        #   --extra_inputs input_image,end_image,reference_image
        # 这里根据约定从 `data` 中取出对应字段，并转换为 Pipeline 期望的格式。
        for extra_input in self.extra_inputs:
            if extra_input == "input_image":
                # 把整段视频的第一帧作为图像条件（典型的 I2V / VACE 场景）
                inputs_shared["input_image"] = data["video"][0]
            elif extra_input == "end_image":
                # 把整段视频的最后一帧作为目标图像（例如指定结尾姿态）
                inputs_shared["end_image"] = data["video"][-1]
            elif extra_input == "reference_image" or extra_input == "vace_reference_image":
                # reference_image 往往以列表形式存储，这里只取第一张
                inputs_shared[extra_input] = data[extra_input][0]
            else:
                # 其他键名直接透传，例如 "input_audio"、"pose_video" 等
                inputs_shared[extra_input] = data[extra_input]
        
        # ===== 4. 依次经过 Pipeline 中定义的各个 unit =====
        # WanVideoPipeline 内部由多个 "unit" 组成（如文本处理单元、视频预处理单元、时域 / 空域模块等）。
        # 这里通过统一的 `unit_runner` 接口依次处理输入参数：
        #   - 每个 unit 可以按需读写 `inputs_shared / inputs_posi / inputs_nega`；
        #   - 例如：文本编码 unit 会把 prompt 编码成 hidden states；视频预处理 unit 会把帧列表转成 tensor。
        for unit in self.pipe.units:
            inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(unit, self.pipe, inputs_shared, inputs_posi, inputs_nega)

        # 最终把所有需要传给 `training_loss` 的参数合并成一个 dict 返回。
        return {**inputs_shared, **inputs_posi}
    
    
    def forward(self, data, inputs=None):
        """
        标准的训练前向接口。

        - data: 由 `UnifiedDataset` 返回的单个样本（或 micro-batch）。
        - inputs: 可选，如果上游已经做过 `forward_preprocess`，可以直接传入以避免重复处理。

        返回：
        - loss: 单个 batch 的训练 loss（标量 Tensor）。
        """
        # 如未显式传入 `inputs`，则先根据 data 做一次完整预处理。
        if inputs is None:
            inputs = self.forward_preprocess(data)

        # 从 Pipeline 上收集训练过程中需要参与前向的所有子模块，
        # 名称由 `self.pipe.in_iteration_models` 给出，例如：
        #   ["unet", "vae", "text_encoder", ...]
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}

        # 调用 WanVideoPipeline 内部实现的 `training_loss`，得到最终的噪声预测 / V-pred loss。
        loss = self.pipe.training_loss(**models, **inputs)
        return loss


if __name__ == "__main__":
    # ==========================
    #  命令行入口：WanVideo 训练
    # ==========================
    # 1. 解析命令行参数（见 diffsynth.trainers.utils.wan_parser）
    #    典型参数包括：
    #      - dataset_*：数据集根路径、元数据 json、重复次数等；
    #      - model_paths / model_id_with_origin_paths：预训练模型权重路径或模型仓库；
    #      - trainable_models / lora_*：控制全参微调还是 LoRA 微调；
    #      - max_timestep_boundary / min_timestep_boundary：控制训练时的时间步采样范围。
    parser = wan_parser()
    args = parser.parse_args()

    # 2. 构建统一数据集 UnifiedDataset
    #    该数据集支持多模态字段（视频 / 图像 / 音频等），并通过 operator 链的方式进行预处理。
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        # data_file_keys 一般指定元数据中用作「主数据」的键名，例如 "video_path"
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=UnifiedDataset.default_video_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
            num_frames=args.num_frames,
            time_division_factor=4,
            time_division_remainder=1,
        ),
        special_operator_map={
            # 处理「人脸动画」相关任务时，使用单独的 operator：
            #   - 先把路径转换为绝对路径；
            #   - 然后加载视频，并把每一帧裁剪 / resize 到 512x512。
            "animate_face_video": ToAbsolutePath(args.dataset_base_path) >> LoadVideo(args.num_frames, 4, 1, frame_processor=ImageCropAndResize(512, 512, None, 16, 16)),
            # 对音频字段使用专门的 LoadAudio 操作，将文件路径转换为波形 / 特征。
            "input_audio": ToAbsolutePath(args.dataset_base_path) >> LoadAudio(sr=16000),
        }
    )

    # 3. 构建 WanTrainingModule，负责一次前向传播（从样本到 loss）
    model = WanTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        audio_processor_config=args.audio_processor_config,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
    )
    # 4. 构建 ModelLogger，用于：
    #    - 保存 / 加载 checkpoint；
    #    - 记录训练过程中的指标和日志。
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt
    )
    # 5. 启动训练任务：
    #    - 内部会根据 args 配置分布式、混合精度、梯度累积等；
    #    - 并在给定频率上保存 checkpoint 和日志。
    launch_training_task(dataset, model, model_logger, args=args)
