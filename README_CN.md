<p align="center">
  <a href="./README.md"><kbd>English</kbd></a>
  <a href="./README_CN.md"><kbd>简体中文</kbd></a>
</p>

# C.C. H3 Nested Latent I/O for ComfyUI

这是一个专门用于 MiniMax H3 的 ComfyUI 节点包，可以把完整的音视频
`NestedTensor` 直接保存为一个安全的 `.latent` 文件，并在加载时恢复成可继续接入
H3 工作流的联合 AV LATENT。

## 为什么需要这个项目

MiniMax H3 的 LATENT 不是常见的单一 tensor。它的 `samples` 是一个联合
`NestedTensor((video, audio))`，内部包含：

```text
video: [B, 24, T_video, H, W]
audio: [B, 32, 2, T_audio]
```

当前 ComfyUI 原生 **Save Latent** 会直接对 `samples["samples"]` 调用
`.contiguous()`。ComfyUI 的 `NestedTensor` 没有这个方法，因此直接连接 H3
联合 latent 会报错。当前原生 **Load Latent** 也不会把读取到的内容重新构造成
H3 的联合 AV `NestedTensor`。

先用 Separate AV 拆开，再分别保存音频和视频当然可以，但会产生两个文件，管理时
容易把某次生成的视频 checkpoint 和另一次的音频 checkpoint 配错。本项目专门解决
这些问题：

- H3 联合 LATENT 可以直接连接，无需 Separate AV；
- video、audio、流顺序和精确 shape 存进同一个 `.latent`；
- 加载后自动重建 `NestedTensor((video, audio))`；
- 只使用 safetensors，不回退到 pickle；
- 提供持久素材库下拉框，以及系统文件上传和拖拽加载；
- 使用原子写入，保存中断不会用半截文件覆盖一个有效 checkpoint。

## 节点名称

节点分类位于 `C.C. / MiniMax H3 / latent`：

- **C.C. H3 Save Latent (Minimax H3 AV)**
- **C.C. H3 Load Latent (Minimax H3 AV)**

## 环境要求

- 较新的 ComfyUI，环境中需要存在 `comfy.nested_tensor`，以及
  `comfy.utils.pack_latents` / `unpack_latents`。
- MiniMax H3 的联合 AV latent，当前推理支持 batch size 1。
- 不需要额外运行 `pip install`；PyTorch 和 safetensors 已由 ComfyUI 提供。

## 安装方式

### 手动安装或 ZIP 安装

把整个项目文件夹放到：

```text
ComfyUI/custom_nodes/ComfyUI-C.C.-H3-Nested-Latent-IO
```

如果使用 ComfyUI Portable，通常是：

```text
ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI-C.C.-H3-Nested-Latent-IO
```

然后重启 ComfyUI、刷新浏览器，搜索 `C.C. H3`。

### Git 安装

把仓库直接克隆到 `ComfyUI/custom_nodes`：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/SmilingDumbass/ComfyUI-C.C.-H3-Nested-Latent-IO.git
```

然后重启 ComfyUI、刷新浏览器，并搜索 `C.C. H3`。

如果之前安装过预发布目录 `ComfyUI-H3-Nested-Latent-IO`，请替换或重命名它，
不要同时启用两个副本，因为两个副本会注册相同的内部工作流节点 ID。

## 保存节点

可以直接连接任意一个公开 latent 输出：

```text
SamplerCustomAdvanced.output
    -> C.C. H3 Save Latent (Minimax H3 AV).samples
```

或者：

```text
SamplerCustomAdvanced.denoised_output
    -> C.C. H3 Save Latent (Minimax H3 AV).samples
```

保存节点返回的 `samples` 是未修改的原始输入 LATENT，因此可以把它插在现有接线
中间，不会改变后续采样数据。

### 自定义文件名、子文件夹和自动编号

`filename_prefix` 使用 ComfyUI 通用的保存前缀规则。默认值是：

```text
h3_latents/C.C._H3
```

实际生成：

```text
ComfyUI/output/h3_latents/C.C._H3_00001_.latent
ComfyUI/output/h3_latents/C.C._H3_00002_.latent
ComfyUI/output/h3_latents/C.C._H3_00003_.latent
```

字符串里的斜杠会创建子文件夹。例如：

```text
h3_latents/project_alpha/shot_07/checkpoint
```

会得到：

```text
ComfyUI/output/h3_latents/project_alpha/shot_07/checkpoint_00001_.latent
```

自动编号使用和 ComfyUI 原生保存节点相同的 `get_save_image_path` 机制。建议希望被
加载节点素材库自动索引的 checkpoint 都放在 `h3_latents/` 下面；这样不需要遍历
可能包含海量序列帧的整个 output 目录。保存到该目录以外仍然有效，但不会出现在
`library_file` 下拉框里。

## 加载节点

加载后输出的是真正重建好的 H3 联合 LATENT：

```text
C.C. H3 Load Latent (Minimax H3 AV).h3_av_latent
    -> SamplerCustomAdvanced.latent_image
```

共有四种加载入口：

1. 从 `library_file` 选择文件。它会递归索引
   `ComfyUI/output/h3_latents` 和 `ComfyUI/input/h3_latents` 中的 `.latent`。
2. 点击节点上的 **Upload / drag .latent** 选择文件。
3. 从系统资源管理器把 `.latent` 直接拖到节点上。上传文件会持久复制到
   `ComfyUI/input/h3_latents`，不是临时目录，重启后仍然存在。
4. 如果要在同一工作流里“保存后立即加载”，可把加载节点的 `uploaded_file`
   widget 转换为输入，然后连接保存节点的 `saved_file` STRING 输出。

上传过文件后，只要重新选择一个 `library_file`，节点就会自动清空上传路径的优先级。
不再保留没有实际必要的 `Use library selection` 按钮。

不要使用当前 ComfyUI 原生 **Load Latent** 加载本插件生成的联合文件。它只会得到
压扁后的 tensor，不会重建 H3 AV。

## 常用接线方式

### 保存非零 sigma 的 `output`，以后继续采样

保存：

```text
Sampler 1.output -> C.C. H3 Save Latent.samples
```

恢复：

```text
C.C. H3 Load Latent.h3_av_latent -> Sampler 2.latent_image
DisableNoise                     -> Sampler 2.noise
完全匹配的 low_sigmas            -> Sampler 2.sigmas
```

文件只保存 latent 状态，不会把当前 sigma 写进 latent。要正确续采，仍然必须使用
相同的 H3 model sampling shift、scheduler、分割边界、conditioning、空间尺寸，
并确保恢复时 `low_sigmas[0]` 精确等于保存时的边界 sigma。

### 保存 `denoised_output`，以后重新放大精修

```text
Sampler 1.denoised_output
    -> C.C. H3 Save Latent
    -> 以后用 C.C. H3 Load Latent 加载
    -> 支持 H3 clean latent 的放大节点
    -> Sampler 2：一次新的 RandomNoise + 一条新的低 sigma 调度
```

这是基于 clean 预测重新加噪的 restart/refine，并不是原 noisy solver 轨迹的连续续采。
不要先显式 Add Noise，然后又给 Sampler 连接 RandomNoise，否则会重复加噪。

## 非标准帧数和时间长度

这个 I/O 节点不会要求 video latent 必须满足标准 `2 + 5k` 时间网格，也不要求必须
是 5 秒、10 秒、15 秒等常见时长，更不会在保存阶段强制套用一条音视频时长对应
公式。只要 `T_video`、`T_audio` 和空间维都是正数，节点就会记录真实 shape，并在
加载时原样重建。因此单 token、非标准时间维、音频和视频不同长度的 latent 都能
完成文件往返。

这里保证的是“序列化后数据不丢失”，不是“所有模型和第三方节点一定支持这种时长”。
特定 H3 工作流、VAE、guide、封装节点或第三方 latent upscaler 可能有自己的长度
假设；故意不匹配的 AV 时长也可能导致音画不同步或偏离训练分布，但保存/加载节点
不会擅自拒绝或修改它们。

## `.latent` 文件格式

扩展名是 `.latent`，实际内容是 safetensors，不是 pickle：

```text
latent_tensor           # 打包后的 video + audio 数据
latent_shape_0          # 精确 video shape，int64
latent_shape_1          # 精确 audio shape，int64
latent_format_version_0 # ComfyUI latent 格式标记
```

布局遵循当前 [ComfyUI PR #15711](https://github.com/Comfy-Org/ComfyUI/pull/15711)
提出的 Nested latent 草案。README 编写时该 PR 仍未合并，因此这里不会把它描述成
已经发布的官方功能。在此之前请使用本项目的加载节点。本节点也能识别若干其他 H3
工具使用的安全双流 safetensors key，但永远不会回退到 `torch.load`/pickle。

除非 ComfyUI 使用 `--disable-metadata` 启动，否则文件 metadata 中还会保存 workflow
和 prompt 信息。

## 文件不会保存哪些状态

本插件专门持久化 LATENT 字典里的 `samples`，不会额外保存：

- 当前或剩余 SIGMAS；
- model、scheduler、H3 shift、conditioning 或 seed；
- 多步求解器的历史导数；
- SDE/ancestral RNG 或 Brownian-tree 状态；
- `noise_mask`、`batch_index` 等 LATENT 辅助字段。

所以非零 sigma checkpoint 并不是完全自描述文件；重新启动一个 sampler 调用也不
保证与一次不中断的 multistep/SDE 采样逐位一致。重要 checkpoint 应同时保留原工作流
和对应的剩余 sigma 调度。

## 安全性与排错

- 保存使用原子替换：safetensors 完整写完后才会替换目标文件。
- 加载路径必须位于 ComfyUI 的 `input` 或 `output` 内，并且从不使用 pickle fallback。
- 加载时会验证 H3 双流数量、rank、通道布局、batch、正维度、dtype 和 packed 总长度。
- 当前 MiniMax H3 推理只支持 batch size 1，因此更大 batch 会在 I/O 边界提前报错。
- 拖拽/上传大小受 ComfyUI `--max-upload-size` 限制。HTTP 413 表示需要提高该参数，
  或者手动把文件放进 `ComfyUI/input/h3_latents`。
- 安装后如果搜索不到节点，请确认目录名正确并真正重启 ComfyUI；只刷新浏览器不够。

## 测试

项目包含单元测试和真实 ComfyUI runtime smoke test。测试会构造联合
`NestedTensor`、保存一个 `.latent`、重新加载，并用 `torch.equal` 分别检查 video
和 audio。runtime 测试特意使用了非标准时间维，以避免未来误加固定时长限制。

## 许可证

本项目使用 [MIT License](./LICENSE) 开源。
