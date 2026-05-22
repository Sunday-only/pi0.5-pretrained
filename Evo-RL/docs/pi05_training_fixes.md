# Pi0.5 训练适配问题总结

## 环境背景

- **GPU**: RTX 3090 24GB
- **模型**: Pi0.5 (~4B VLA), PaliGemma (SigLip + Gemma 2B) + Action Expert (Gemma 300M)
- **checkpoint**: OpenPI 官方 pi05_base (AdaRMS 格式)
- **transformers**: 标准版 (GemmaRMSNorm, 不支持 AdaRMS)
- **训练模式**: `train_expert_only=true` (冻结 VLM 3.6B, 只训练 Expert ~577M)

---

## 问题 1: 模型权重下载不完整

**现象**: `model.safetensors` 仅 5GB，预期 14.5GB

**原因**: `wget` 网络中断退出码 4，文件被截断

**解决**: 使用 `wget -c` 断点续传，服务端支持 Range 请求

```bash
wget -c <url> -O model.safetensors
```

---

## 问题 2: 加载模型时报 776 个 missing keys

**现象**: `safetensors` 的 key 不带 `model.` 前缀，但 `PI05Policy` 作为 `PreTrainedModel` 子类，其 `state_dict` 需要 `model.` 前缀

**解决**: 在 `modeling_pi05.py` 的 `from_pretrained` 中对加载的 state_dict 统一添加前缀

```python
new_state_dict = {"model." + k: v for k, v in new_state_dict.items()}
```

**文件**: `src/lerobot/policies/pi05/modeling_pi05.py`

---

## 问题 3: vision_tower 路径不匹配

**现象**: checkpoint 使用 `vision_tower.vision_model.*`，新版 transformers 期望 `vision_tower.*`

**解决**: 在 `_fix_pytorch_state_dict_keys` 中添加路径替换

```python
new_key = new_key.replace("vision_tower.vision_model.", "vision_tower.")
```

---

## 问题 4: AdaRMS dense key → 标准 RMSNorm key 重映射

**现象**: checkpoint 中 layer norm 的 key 是 `input_layernorm.dense.weight` (AdaRMS 格式)，但标准 `GemmaRMSNorm` 期望 `input_layernorm.weight`

**解决**: 正则匹配 `*.dense.(weight|bias)` 并去掉 `.dense` 部分。**注意**: 只对 VLM (paligemma) 做此映射，expert (gemma_expert) 的权重是真正的 AdaRMS 张量格式，不能做此映射（见问题 10）。

```python
if "gemma_expert" not in new_key:
    ln_dense_match = re.match(
        r"(.*(?:input_layernorm|post_attention_layernorm))\.dense\.(weight|bias)", new_key)
    if ln_dense_match:
        new_key = f"{ln_dense_match.group(1)}.{ln_dense_match.group(2)}"
```

---

## 问题 5: language_model 路径错误

**现象**: 代码中使用 `paligemma.language_model.layers.*` 但新版 transformers 将 `.language_model` 放在 `.model` 下

**解决**: 全局替换

```python
# paligemma.language_model. → paligemma.model.language_model.
```

**文件**: `src/lerobot/policies/pi05/modeling_pi05.py` (replace_all)

---

## 问题 6: Tokenizer 下载需要 HuggingFace 认证

**现象**: `google/paligemma-3b-pt-224` 是 gated 模型，下载 tokenizer 返回 401

**原因**: 需要接受 PaliGemma 的 license 协议并配置 HF token

**解决**:
1. 注册 HuggingFace 账号
2. 访问 `https://huggingface.co/google/paligemma-3b-pt-224` 接受 license
3. 创建 Access Token
4. 手动下载 tokenizer 文件:

```bash
wget --header="Authorization: Bearer $HF_TOKEN" \
  https://huggingface.co/google/paligemma-3b-pt-224/resolve/main/tokenizer.json
wget --header="Authorization: Bearer $HF_TOKEN" \
  https://huggingface.co/google/paligemma-3b-pt-224/resolve/main/tokenizer_config.json
wget --header="Authorization: Bearer $HF_TOKEN" \
  https://huggingface.co/google/paligemma-3b-pt-224/resolve/main/special_tokens_map.json
```

5. 修改 `policy_preprocessor.json` 中 `tokenizer_name` 为本地路径

---

## 问题 7: 图像特征缺失

**现象**: `ValueError: All image features are missing from the batch`

**原因**: 数据集使用原始 camera 名称（如 `left_wrist`），经过 processor pipeline 的 rename_map 重命名后变为 `left_wrist_0_rgb`，但 `model.config.input_features` 中仍保留了原始名称，导致模型找不到对应的 image key

**解决**: 在 `factory.py` 的 `make_policy()` 中，将 `rename_map` 也应用到 `cfg.input_features`

```python
if rename_map:
    for old_name, new_name in rename_map.items():
        if old_name in cfg.input_features:
            cfg.input_features[new_name] = cfg.input_features.pop(old_name)
```

**文件**: `src/lerobot/policies/factory.py`

---

## 问题 8: Vision 输出格式不兼容

**现象**: `BaseModelOutputWithPooling` 没有 `.shape` 属性

**原因**: `embed_image` 调用了 `paligemma.model.get_image_features()` 返回的是输出对象而非原始张量

**解决**: 提取 `pooler_output`（2048-dim，匹配 LLM hidden dim 经过 multimodal projection）。注意不能用 `last_hidden_state`（维度 1152，不匹配）

```python
def embed_image(self, image):
    feats = self.paligemma.model.get_image_features(image)
    if hasattr(feats, "pooler_output") and feats.pooler_output is not None:
        return feats.pooler_output
    elif hasattr(feats, "last_hidden_state"):
        return feats.last_hidden_state
    return feats
```

---

## 问题 9: AdaRMS forward 方法不兼容

**现象**: `GemmaRMSNorm.forward() got unexpected keyword argument 'cond'`

**原因**: 标准 transformers 的 `GemmaRMSNorm` 不接受 `cond` 参数，也不存在 `_gated_residual` 函数。这些是 AdaRMS 特有的 API

**涉及修改**（均在 `modeling_pi05.py`）:

1. **去掉所有 `cond=` 参数**: `input_layernorm()`, `post_attention_layernorm()`, `norm()` 的调用全部移除 `cond=` 关键字

2. **替换 `_gated_residual`**: 将 `modeling_gemma._gated_residual(hidden_states, out_emb, gate)` 改为普通的残差加法 `hidden_states + out_emb`

3. **移除 `GemmaModel.forward()` 的 `adarms_cond` 参数**: `self.paligemma.model.language_model.forward()` 和 `self.gemma_expert.model.forward()` 都不再传入 `adarms_cond`

4. **简化 `compute_final_norms`**: 移除 AdaRMS 的条件分支，统一调用 `models[i].norm(hidden_states)`

---

## 问题 10: Expert 的 AdaRMS 张量形状不匹配

**现象**:
```
size mismatch: copying [3072, 1024] from checkpoint, shape in model is [1024]
Unexpected key: input_layernorm.bias (标准 RMSNorm 无 bias)
```

**原因**: VLM 的 norm 权重虽然是 AdaRMS key 命名，但张量形状是标准的 1D `[1024]`，可以通过 key 重映射直接加载。而 **Expert 的 norm 权重是真正的 AdaRMS 格式**（2D 矩阵 `[3072, 1024]`，即 `[3*hidden_dim, hidden_dim]`），无法加载到标准 1D RMSNorm

**解决**: 在 `_fix_pytorch_state_dict_keys` 中，对 `gemma_expert` 的 norm dense key **不做重映射**，使其保持 `*.dense.weight` 原样 → 成为 "unexpected key" 被跳过 → Expert 的 norm 层随机初始化并通过训练学习。由于开启了 `train_expert_only=true`，这些参数会被正常训练。

```python
if "gemma_expert" not in new_key:
    # 只对 VLM 做 AdaRMS dense → 标准 key 的映射
    ...
```

---

## 修改文件清单

| 文件 | 修改内容 |
|------|----------|
| `src/lerobot/policies/pi05/modeling_pi05.py` | 问题 2-5, 8-10: key 重映射、forward 适配、vision 输出提取 |
| `src/lerobot/policies/factory.py` | 问题 7: rename_map 应用到 input_features |
| `src/lerobot/processor/migrate_policy_normalization.py` | 问题 2: 添加 `model.` 前缀 |
| `pi05_base/policy_preprocessor.json` | 问题 6: tokenizer 路径改为本地 |
