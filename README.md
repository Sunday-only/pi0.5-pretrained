# Evo-RL 机械臂训练项目

基于 [Evo-RL](https://github.com/MINT-SJTU/Evo-RL)（LeRobot 框架），训练双机械臂 PiPER pick-and-place 策略。

## 项目结构

```
.
├── Evo-RL/              # Evo-RL 训练框架（基于 LeRobot）
│   └── pi05_base/       # 下载模型权重后出现（约 14GB，不纳入 git）
└── README.md
```

> `dataset/` 和 `pi05_base/` 不纳入 git，实际目录结构会在下载后自动形成。

## 前置准备

### 1. 环境配置

```bash
conda create -y -n evo-rl python=3.10
conda activate evo-rl

# 安装 Evo-RL
cd Evo-RL
pip install -e .
cd ..
```

### 2. 下载模型权重

本项目使用 π0.5 (Pi0.5) 模型。从 HuggingFace 下载预训练权重：

```bash
cd Evo-RL
hf download physical-intelligence/pi0_5 --local-dir pi05_base
cd ..
```

> 注意：π0.5 的 tokenizer 基于 `google/paligemma-3b-pt-224`，这是一个 gated 模型。
> 需要先在 https://huggingface.co/google/paligemma-3b-pt-224 接受 License，
> 然后配置 HuggingFace Token：`export HF_TOKEN=<your_token>`

### 3. 数据集

数据集已托管在 HuggingFace Hub（`sunday-only/bi_piper_pick_and_place`），训练时自动下载，无需手动准备。

## 训练命令

### 快速测试（200 步，验证流程）

```bash
conda activate evo-rl
cd Evo-RL

lerobot-train \
  --policy.type=pi05 \
  --dataset.repo_id=sunday-only/bi_piper_pick_and_place \
  --policy.pretrained_path=pi05_base \
  --output_dir=outputs/pi05_quick_test \
  --steps=200 \
  --batch_size=1 \
  --dataset.video_backend=pyav \
  --policy.push_to_hub=false \
  --policy.train_expert_only=true \
  --policy.freeze_vision_encoder=true \
  --rename_map='{"observation.images.left_wrist":"observation.images.left_wrist_0_rgb","observation.images.right_wrist":"observation.images.right_wrist_0_rgb","observation.images.right_top":"observation.images.base_0_rgb"}'
```

### 正式训练

```bash
conda activate evo-rl
cd Evo-RL

lerobot-train \
  --policy.type=pi05 \
  --dataset.repo_id=sunday-only/bi_piper_pick_and_place \
  --policy.pretrained_path=pi05_base \
  --output_dir=outputs/pi05_train \
  --steps=30000 \
  --batch_size=2 \
  --save_freq=5000 \
  --log_freq=100 \
  --dataset.video_backend=pyav \
  --policy.push_to_hub=false \
  --policy.train_expert_only=true \
  --policy.freeze_vision_encoder=true \
  --rename_map='{"observation.images.left_wrist":"observation.images.left_wrist_0_rgb","observation.images.right_wrist":"observation.images.right_wrist_0_rgb","observation.images.right_top":"observation.images.base_0_rgb"}'
```

## 可调参数说明

| 参数 | 说明 | 建议值 |
|------|------|--------|
| `--steps` | 总训练步数 | 测试 200，正式 30000+ |
| `--batch_size` | 每步样本数 | 24G 显存设 1-2，更大显存可设 4-8 |
| `--save_freq` | checkpoint 保存间隔 | 5000 |
| `--log_freq` | 日志打印间隔 | 100 |
| `--policy.train_expert_only` | 只训练 Action Expert，冻结 VLM | `true` 省显存 |
| `--policy.freeze_vision_encoder` | 冻结视觉编码器 | `true` 省显存 |
| `--policy.device` | 训练设备 | `cuda` 或 `cpu` |
| `--num_workers` | 数据加载进程数 | 默认 4 |
| `--wandb.enable` | 启用 WandB 日志 | 默认 `false` |

### 多 GPU 训练

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
  --multi_gpu \
  --num_processes=4 \
  --mixed_precision=bf16 \
  $(which lerobot-train) \
  --batch_size=8 \
  ... <其他参数同上>
```

## 从 Checkpoint 恢复训练

```bash
lerobot-train \
  ... <同上参数> ...
  --resume=true \
  --config_path=<checkpoint_dir>/train_config.json
```

## 数据集详情

| 项目 | 值 |
|------|-----|
| 机器人 | 双机械臂 PiPER (bi_piper) |
| 任务 | Pick and Place |
| Episodes | 50 |
| 总帧数 | 18,290 |
| FPS | 30 |
| 动作空间 | 14 DoF（6 关节 + 1 夹爪 × 2 臂） |
| 摄像头 | left_wrist, right_wrist, right_top (640×480) |

## 显存参考

| batch_size | 约需显存 (train_expert_only) |
|------------|---------------------------|
| 1 | ~16GB |
| 2 | ~20GB |
| 4 | ~28GB |
| 8 | ~40GB+ |

## 常见问题

| 问题 | 解决方法 |
|------|----------|
| Output dir already exists | 删除旧目录或换新 `--output_dir` |
| CUDA out of memory | 减小 `--batch_size`，启用 `train_expert_only` 和 `freeze_vision_encoder` |
| Image features missing | 检查 `--rename_map` 是否与数据集 camera 名匹配 |
| Tokenizer 401 错误 | 检查 `HF_TOKEN` 和 PaliGemma license 授权 |
| Repo id 格式错误 | `--dataset.repo_id` 填名字（如 `my_data`），路径用 `--dataset.root` 指定 |
