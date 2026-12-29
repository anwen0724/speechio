# 本地运行与验证

本文适用于 [0.5.0 开发版](../README.md#使用开发版)。使用 [PyPI 已发布版](../README.md#从-pypi-安装)时，请按所装版本的说明准备模型和依赖。

在仓库根目录[同步环境](../README.md#本地开发)后，可直接使用 SDK 源码开发和验证模型。以下目录相对运行目录；源码示例和专项脚本从仓库根目录执行。模型文件保留在本项目，不链接其他项目的缓存或虚拟环境。

```text
.runtime/models/
├── SenseVoiceSmall/  # config.yaml、model.pt、am.mvn、chn_jpn_yue_eng_ko_spectok.bpe.model
└── VoxCPM2/          # config.json、tokenizer.json、tokenizer_config.json、model.safetensors、audiovae.pth
```

保持每个模型同一来源、同一版本的一套完整文件。保留仓库原有的配置、分词器辅助文件及许可说明，不要把一个模型的权重与另一个版本的配置混合。下载来源及示例：[SenseVoiceSmall](recognition.md)、[VoxCPM2](synthesis.md)。实际运行只需要所用模型目录和对应依赖。

## 环境选择

本版在 Windows x64、Python 3.12.14 和本地模型上验证。基础安装用 NumPy 与 SoundFile；模型输入的必要采样率转换使用 soxr。模型库不是基础包依赖。测试的本地组合：

| 接入 | 可选项 | 组合与已验证条件 |
| --- | --- | --- |
| iic/SenseVoiceSmall | `sensevoice` | FunASR 1.3.1，torch、torchaudio 2.8.0，CPU 与 CUDA 12.8 构建的短段中文识别和对齐 |
| OpenBMB/VoxCPM2 | `voxcpm` | voxcpm 2.0.3，Transformers 5.3.0，torch、torchaudio 2.8.0，torchcodec 0.7.0，safetensors 0.8.0。CPU 已试普通合成、克隆特征提取及带参考文本复用；完整合成专项验证用 CUDA 12.8 构建和 RTX 5060 Ti 16 GB |

准备权重前可用 [`list_models()`](runtime.md#查询支持的模型) 查看当前 SDK 支持的全部模型，用 `support(model_id)` 查询指定模型。两者列出的 `cpu` 和 `cuda` 是可选设备，不代表本机已满足运行条件。

没有专门验证其他系统或 Python 版本。合成在 CPU 上可能需要几分钟。实际资源消耗受文本长度、设备、模型和并发实例数影响；请预留权重加载时的额外主机内存。没有固定延迟保证。

### 在仓库中运行

在仓库根目录执行 `uv sync --locked`。SDK、模型脚本和 Playground 共用根环境，运行模型不依赖页面或应用进程。[项目配置](../pyproject.toml)的默认开发组启用两个模型可选项。Windows x64、Python 3.12 下只有 torch 和 torchaudio 使用 PyTorch 官方 CUDA 12.8 索引；该构建也能在 CPU 上执行。其他组合使用默认索引，运行条件需自行验证。仓库的索引设置不进入 SDK 发行依赖。

按 [README 的环境命令](../README.md#准备与诊断环境)核对导入位置、依赖和 CUDA 状态。修改依赖后同步根环境。修改 Python 代码后重启使用它的进程。

### 在独立环境验收 Wheel

基础安装由[发行验证](../README.md#构建与发行验证)完成。按 [README 的独立环境步骤](../README.md#独立验收模型可选项)安装本次 Wheel，核对实际导入路径和设备。此时应使用测试环境中 `site-packages` 下的 SDK。

如果最后的可用性检查为 False，请检查驱动和 torch 构建，或主动改为 CPU。CPU 与 CUDA 共用同一套 API。若遇到内存不足，关闭不再使用的实例和占用资源的进程，不要自动重试或隐式换设备。宿主可在启动前设置 `TQDM_DISABLE=1` 减少模型进度条。模型库可能输出加载路径、设备和弃用提示，不要把含私有路径的终端信息公开。

## 离线运行

首次准备发行包、可选依赖和模型文件与推理是两件事。在联网机器上备齐后，可以在不访问网络的条件下执行本地任务。使用可信权重和配置，不启用远程模型代码，不依赖 WebUI。可在启动进程前设 `HF_HUB_OFFLINE=1`、`HF_HUB_DISABLE_TELEMETRY=1`。需要将库缓存也放入项目时可指定 `HF_HOME`、`MODELSCOPE_CACHE` 等环境变量。SDK 不改写应用的全局下载策略。

## 实际模型专项验证

开发联调使用 [README 中的专项命令](../README.md#专项验证)。独立安装验收使用对应测试环境中的解释器。脚本不下载模型、不调用语音服务，禁止执行期间的 Python 套接字连接、地址解析与数据报发送；这项检查不是操作系统级网络沙箱。识别需要自己准备一段已知内容的短录音。合成输出目录必须尚不存在，含生成录音和敏感音色数据；使用结束后由运行者管理。CPU 环境省略 `--device cuda`。

- 识别：分别用普通话和混读样本运行脚本，核对短语、识别单元与正文、各时间区间、粒度、来源、全零输入、选项拒绝、实例复用和关闭。已知自动识别应返回普通话时加 `--expected-language zh`；`--language` 只设置第二次转写的语言提示。另用 `examples/recognize.py` 加 `--timestamps` 对照原录音核查文字、标点与回听位置。
- 合成：对照文稿试听一次性调用 `plain`、带指令的 `slow` 和同一实例在设计后不指定声音或选项的 `default-after-design`；以 `design` 的合成声音为参考，分别听 `ref`、`both` 和两个 `-reuse` 的正文、发音及声音相似性。只有拿到文件并不能说明克隆正确。随机生成存在差异，表达引导不保证精确速度、音色或相同波形。试听至文件结束，记录停顿后的额外发声。

### 两个本地模型联合验证

在同时安装两个可选项且资源足够的环境，分别打开识别与合成实例。使用已保存的音色合成一句新文稿。确认实例处于 `BUSY` 后再次提交，应立即收到 `BusyError`。将首次结果直接交给识别实例，核对正文、时间信息及两个实例的状态。

再次合成，任务占用期间请求关闭合成实例。检查进入 `CLOSING` 后拒绝新任务，在途调用仍能交付，随后转为 `CLOSED`。使用仍然打开的识别实例分别转写新音频的字节和第一次的音频快照，确认结果未被改写。若任务在观察到占用前结束，不能据此判定竞争路径已验证。
