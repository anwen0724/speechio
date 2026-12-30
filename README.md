# SpeechIO

SpeechIO 是一款 Python 语音处理 SDK。通过同一套公共接口，你可以读取音频、把录音转成带时间的文字、为文稿配音，也可以从参考录音创建音色并在其他项目里复用。所有任务都可以在 Python 进程内完成。

**本文适用于 0.5.0**，与 0.4.0 的接口不兼容。已有项目请先看[版本变更与迁移](https://github.com/anwen0724/speechio/blob/v0.5.0/CHANGELOG.md)。可安装的版本以 [PyPI 发行历史](https://pypi.org/project/speechio/#history)为准。

[安装](#从-pypi-安装) · [快速开始](#第一次转写和配音) · [音频读写](#读取和保存音频) · [Python 示例](#运行示例) · [Playground](#运行-playground) · [本地开发](#本地开发) · [专项验证](#专项验证) · [构建发行](#构建与发行验证)

## 从 PyPI 安装

基础包要求 Python 3.12 或更高版本。使用本地模型推荐 Python 3.12，模型依赖还需匹配系统和设备。按任务选择**一条**命令：

```sh
python -m pip install "speechio==0.5.0"                       # 基础音频处理、模型查询、音色文件读写
python -m pip install "speechio[sensevoice]==0.5.0"           # 另加语音识别
python -m pip install "speechio[voxcpm]==0.5.0"              # 另加语音合成与音色创建
python -m pip install "speechio[sensevoice,voxcpm]==0.5.0"   # 以上全部
```

用 `python -m pip show speechio` 核对安装版本。如果 PyPI 尚未列出 0.5.0，可[从源码运行](#使用开发版)或[安装本地 Wheel](#本地-wheel-安装)。使用 0.4.0 请查阅[对应的使用说明](https://pypi.org/project/speechio/0.4.0/)。

安装命令只安装 SDK 和所选依赖，**模型文件需另行下载**。只准备所需的模型，使用可信来源的权重和配置，并遵守各模型的许可条款。

| 任务 | 模型标识 | 权重来源与使用说明 |
| --- | --- | --- |
| 录音转写、识别单元时间定位 | `iic/SenseVoiceSmall` | [ModelScope](https://modelscope.cn/models/iic/SenseVoiceSmall) · [识别指南](https://github.com/anwen0724/speechio/blob/v0.5.0/docs/recognition.md) |
| 朗读、表达控制、音色设计与克隆 | `OpenBMB/VoxCPM2` | [Hugging Face](https://huggingface.co/openbmb/VoxCPM2) · [合成指南](https://github.com/anwen0724/speechio/blob/v0.5.0/docs/synthesis.md) |

## 第一次转写和配音

只安装基础包即可查询支持的模型。查询返回的是当前 SDK 支持的能力，不会扫描本地文件或加载模型。

```python
from speechio import list_models

for info in list_models():
    print(info.model_id, info.devices)
```

把选定的 `model_id` 和模型文件目录传给 `LocalModel`。下面的两个例子可以分别运行，路径相对于运行目录。

**转写录音**：准备一段不超过 30 秒的单声道录音 `speech.wav`。

```python
from speechio import LocalModel, recognize

listener = LocalModel("iic/SenseVoiceSmall", ".runtime/models/SenseVoiceSmall")
result = recognize("speech.wav", model=listener, timestamps="token")
print(result.text if result.has_speech else "未识别到语音")
for unit in result.timestamps or ():
    print(unit.start_ms, unit.end_ms, unit.text)
```

**生成配音**：指定文稿和表达指令，保存为 WAV。保存成功会替换已有目标文件。

```python
from speechio import LocalModel, synthesize

speaker = LocalModel("OpenBMB/VoxCPM2", ".runtime/models/VoxCPM2")
audio = synthesize("你好，欢迎收听。", model=speaker, instruction="轻快自然")
audio.save("welcome.wav")
```

**用同一音色连续朗读**：沿用上面的 `speaker`，准备一段已获授权的单人录音 `ref.wav`。在同一实例中提取一次声音特征，供后续各段使用。

```python
from speechio import VoiceReference, create_voice, synthesize

with speaker.open() as instance:
    voice = create_voice(model=instance, reference=VoiceReference("ref.wav"))
    for i, text in enumerate(["雨刚刚停了。", "我们出去走走吧。"], start=1):
        synthesize(text, model=instance, voice=voice).save(f"part-{i}.wav")
voice.save("narrator.siov")
```

下次从 `speechio` 导入 `VoiceData`，用 `VoiceData("narrator.siov")` 加载，直接传给 `synthesize` 的 `voice` 参数。音色文件包含可复用的声音特征，请限制访问。

默认使用 CPU。选用 CUDA 前请核对[运行条件](https://github.com/anwen0724/speechio/blob/v0.5.0/docs/local-models.md)。0.5.0 以同步方式处理单段输入；长文稿由应用分段。更多用法见[模型查询与实例管理](https://github.com/anwen0724/speechio/blob/v0.5.0/docs/runtime.md)、[识别与时间定位](https://github.com/anwen0724/speechio/blob/v0.5.0/docs/recognition.md)和[合成与音色复用](https://github.com/anwen0724/speechio/blob/v0.5.0/docs/synthesis.md)。

## 读取和保存音频

基础安装即可读取 WAV（含 WAVEX）、FLAC、MP3、M4A（AAC/ALAC）、AAC（ADTS）、WebM（Opus）和 Ogg（Opus/Vorbis）。使用 PyAV 官方二进制包时无需单独安装 FFmpeg，也不需要模型。例如，查看录音信息并保存原始文件：

```python
from speechio import Audio

audio = Audio("input.wav")  # 或 Audio(编码文件的完整 bytes)
print(audio.format, audio.subtype, audio.sample_rate, audio.channels, audio.duration)
audio.save("copy.wav")  # 原样保存，成功后替换已有目标；不会按扩展名转码
```

`audio.data` 是独立的文件字节。`audio.samples()` 返回形状为（帧数，声道数）的 float64 数组副本。`Audio.from_samples(array, sample_rate)` 将一维单声道或二维浮点采样按原 float32/64 精度封装为 WAV（可使用 WAVEX 扩展头）。时长单位为秒，采样率为 Hz。一次读取上限 64 MiB、1600 万个标量采样、8 声道、192 kHz；编码后的 WAV 也受文件大小限制。格式或采样错误见 `speechio.errors.InputError`，文件操作失败见 `StorageError`。

## 使用开发版

要运行仓库中的示例、Playground 或工程命令，使用 Python 3.12 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)，在仓库根目录执行 `uv sync --locked`。下文的仓库命令使用 PowerShell。已验证 Python 3.12.14 和 uv 0.12.15。模型文件按[本地运行说明](https://github.com/anwen0724/speechio/blob/v0.5.0/docs/local-models.md)准备。

如果要在另一个本地 uv 项目中联调，在**那个项目**的根目录执行以下命令，把路径换成 SpeechIO 仓库的实际位置：

```powershell
uv add --editable "../speechio[sensevoice,voxcpm]"
```

只使用一个模型时保留对应的可选项。VoxCPM 上游依赖 FunASR、Gradio 等库，但合成不需要识别模型或界面。需要离线安装或验收构建产物时，见[本地 Wheel 安装](#本地-wheel-安装)。

## 运行示例

[examples/](https://github.com/anwen0724/speechio/tree/v0.5.0/examples) 中的脚本展示公共接口用法，可直接修改文稿和参数。把 `input.wav` 和 `speech.wav` 换成自己的录音。输出文件可能被覆盖，请选用新路径。

```powershell
# 查看音频信息并原样保存
uv run --locked python examples/audio.py input.wav copy.wav

# 直接调用本地模型，不需要启动 Playground
uv run --locked python examples/recognize.py .runtime/models/SenseVoiceSmall speech.wav --timestamps
uv run --locked python examples/synthesize.py .runtime/models/VoxCPM2 artifacts/read --device cuda
uv run --locked python examples/voice.py .runtime/models/VoxCPM2 artifacts/narration --device cuda
```

三个模型示例均可用 `--device cpu` 或 `--device cuda`，默认 CPU。识别可加 `--language zh`（默认自动识别）、`--timestamps`（输出时间）和 `--mix-down`（允许多声道取平均）。合成示例输出两段 WAV；音色示例生成试听、克隆、音色文件和重新加载后的配音。各脚本加 `--help` 查看参数。

## 运行 Playground

[Playground](https://github.com/anwen0724/speechio/tree/v0.5.0/apps/playground) 是随源码提供的本地示例应用，用于体验 SDK 的转写、配音和音色创建。它不包含在 SDK 发行包中，开发和使用 SDK 不需要启动它。

在 Windows 上双击仓库根目录的 [playground.bat](https://github.com/anwen0724/speechio/blob/v0.5.0/playground.bat)，即可打开浏览器转写、配音和管理音色。首次启动会按锁文件准备环境，可能下载数 GB 依赖，无需手动打包 SDK。

| 任务 | 模型目录 |
| --- | --- |
| 录音转写、自动填写参考文本 | [SenseVoiceSmall](https://github.com/anwen0724/speechio/blob/v0.5.0/docs/recognition.md)：`.runtime/models/SenseVoiceSmall/` |
| 语音合成、音色设计与克隆 | [VoxCPM2](https://github.com/anwen0724/speechio/blob/v0.5.0/docs/synthesis.md)：`.runtime/models/VoxCPM2/` |

**Windows 快捷启动**（任选一条）：

```powershell
.\playground.bat                          # 默认 CUDA，自动打开浏览器
.\playground.bat --device cpu             # 没有可用的 NVIDIA GPU
.\playground.bat --port 8766 --no-open-browser
```

**直接用 uv 启动**（不依赖批处理脚本）：

```powershell
uv run -m apps.playground
uv run --locked -m apps.playground --device cuda --open-browser
uv run --locked -m apps.playground --help
```

打开 <http://127.0.0.1:8765/>。用 **Ctrl+C** 停止服务；关闭网页不会停止进程。端口占用时先关闭原进程或改用其他端口。启动器会把以下参数传给应用：

| 参数 | 直接运行模块的默认值 | 说明 |
| --- | --- | --- |
| `--device cpu` / `--device cuda` | `cpu` | 初始设备，Windows 双击默认选 CUDA。也可在页面切换 |
| `--models 路径` | `.runtime/models` | 包含模型子目录的根目录 |
| `--data 路径` | `.data/playground` | 私有音色库目录，换目录会打开另一套数据 |
| `--port 端口` | `8765` | 只监听本机回环地址 |
| `--open-browser` / `--no-open-browser` | 不自动打开 | 服务绑定成功后才尝试打开页面 |

首次执行任务才加载模型；切换模型或设备后，下一次执行会更换实例。

- **语音识别**：选取或拖入不超过 16 MiB 的录音。请求时间信息后，可点击识别单元回听。可复制正文、下载 TXT，或把正文送到文稿区、把录音送到克隆区。
- **语音合成**：输入文稿，可直接生成，也可从音色栏选用已有声音。继续写下一段时保留选择。回听、下载、恢复文稿和设置分别操作。
- **音色**：按描述生成几段试听，选中一段进行克隆并换句复听；也可直接用已获授权的参考录音克隆。带参考文本时不支持表达指令。确认后可临时用于合成，或命名保存，在下次启动时继续使用。

“查看 Python 示例”可复制对应操作的调用代码。独立执行前准备示例所需的同名录音或导出的音色文件，核对本地模型目录和输出路径。刷新或关闭页面会清空草稿、临时音色与生成记录，不会取消已受理的任务。先下载要保留的音频。

**本机音色库**：首次读取时，Playground 在项目根目录下创建 `.data/playground/voices.sqlite3`，保存音色和样音。清理模型或重建开发环境时请保留 `.data/`。如果旧版已在 `.runtime/playground-data/` 保存过音色，用 `.\playground.bat --data .runtime/playground-data` 打开旧库。切换目录不会自动迁移或合并数据。

交换单项音色请使用“更多操作 → 导出 .siov”；音色文件不含样音，导入时可选生成。音色数据能复现声音，带参考文本时包含原文，未加密。仅在可信个人电脑本机使用，限制目录和导出文件的访问，不转发端口。

## 本地开发

首次开发或锁文件变更后，在仓库根目录执行：

```powershell
uv sync --locked
```

SDK 开发、新模型接入、真实推理、Playground 和测试共用根目录的 `.venv/`。[pyproject.toml](https://github.com/anwen0724/speechio/blob/v0.5.0/pyproject.toml) 声明依赖，[uv.lock](https://github.com/anwen0724/speechio/blob/v0.5.0/uv.lock) 锁定版本。默认开发组启用 SpeechIO 的 `sensevoice` 和 `voxcpm` 可选项，并安装检查工具和 Playwright。其他项目安装 SDK 时仍按需选择模型。

uv 以可编辑方式安装当前仓库。**修改 SDK 或应用的 Python 代码后，重启应用即可**；只改静态页面时刷新浏览器。开发和运行都不需要构建 Wheel。

### 准备与诊断环境

```powershell
uv --version
uv pip check
uv run --locked python -c "import sys, speechio; print(sys.prefix, speechio.__file__)"
uv run --locked python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

前两条 Python 路径应分别指向本仓库的 `.venv/` 和 `src/speechio/__init__.py`。Windows x64、Python 3.12 下使用 torch 和 torchaudio 的 CUDA 12.8 构建，CPU 推理也可使用。若 CUDA 检查返回 False，请选 CPU 或核对驱动。

### 日常检查

```powershell
uv run --locked python tools/check.py    # SDK 必检项，不运行 Playground 检查
uv run --locked ruff format              # 全仓库格式化，会改写文件
uv run --locked ruff format --check      # 全仓库格式检查
uv run --locked ruff check               # 全仓库静态分析
uv run --locked pyright                  # SDK 默认类型检查范围
uv run --locked pytest                   # 常规测试，无需真实模型、浏览器或云服务
```

[SDK 检查](https://github.com/anwen0724/speechio/blob/v0.5.0/tools/check.py)覆盖源码、测试、工程工具、Python 示例、类型声明和共用测试夹具。修改 SDK 公共接口时，还要核对受影响的示例调用。按需排查时可单独运行：

```powershell
uv run --locked pytest tests/architecture
uv run --locked pytest tests/packaging
uv run --locked pytest tests/test_audio.py tests/test_audio_boundaries.py tests/test_audio_storage.py
uv run --locked pytest tests/test_asr.py
uv run --locked pytest tests/test_tts.py tests/test_voice.py
uv run --locked pytest tests/test_lifecycle.py tests/test_model_failures.py
uv run --locked pytest tests/architecture/test_import.py::test_import_without_network_or_child_processes
```

开发环境和模型文件准备好后，可在当前 PowerShell 会话中限制 uv 和 Hugging Face Hub 的网络访问。设置只对当前会话生效：

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
uv run --offline --locked -m apps.playground --device cuda
```

### 调整依赖

只在准备修改依赖时执行。把 `PACKAGE` 换成实际包名，按用途选择一组命令。添加和移除是相反的操作。

```powershell
uv add PACKAGE                         # SDK 基础依赖
uv remove PACKAGE
uv add --dev PACKAGE                   # 仅本仓库开发和测试使用
uv remove --dev PACKAGE
uv add --optional sensevoice PACKAGE   # 模型专用依赖，合成用 voxcpm
uv remove --optional sensevoice PACKAGE
```

已有模型的版本约束只维护在对应可选项。接入新模型时，在 `project.optional-dependencies` 声明其专用依赖；需要随仓库默认安装时，将该可选项加入 `dev` 中的 `speechio[...]`。不需要修改 Playground 才能运行 SDK 测试。

`uv add` 和 `uv remove` 会更新锁文件。手工修改依赖声明时按顺序执行：

```powershell
uv lock
uv lock --check
uv sync --locked
```

检查根目录的配置和锁文件差异后，执行完整工程检查及受影响的专项验证。

## 专项验证

**Playground 专项**用于修改示例应用或其运行环境后验证。完整检查需要本机 Chrome，包含格式、静态分析、类型、应用及浏览器测试。测试使用隔离数据、临时端口和可控模型替身，无需提前启动应用或加载真实模型。两套检查都固定 Pyright 运行环境、隔离测试目录，必检用例跳过视为失败。

```powershell
uv run --locked python tools/check.py --playground     # 仅检查示例应用

# 按需单独排查
uv run --locked pytest apps/playground/tests/test_playground.py  # SDK 调用、本机接口及存储
uv run --locked pytest apps/playground/tests/test_browser.py     # Chrome 页面交互
uv run --locked pytest apps/playground/tests                     # 两组测试
```

**真实模型验证**直接运行 SDK 脚本，无需启动应用。识别请准备有已知正文的短录音，替换文件名和期望短语。合成输出目录必须尚不存在。省略 `--device cuda` 使用 CPU。

```powershell
uv run --locked python tools/verify_sensevoice.py .runtime/models/SenseVoiceSmall speech.wav "录音中已知的短语" --expected-language zh --language zh
uv run --locked python tools/verify_voxcpm.py .runtime/models/VoxCPM2 artifacts/listen --device cuda
```

识别的 `--expected-language` 用于核对自动识别结果，非普通话样本按需调整或省略；`--language` 是第二次转写的提示。合成脚本检查音频和音色复用，音质及相似度仍需[按文稿试听](https://github.com/anwen0724/speechio/blob/v0.5.0/docs/local-models.md#实际模型专项验证)。两个模型的[联合验证](https://github.com/anwen0724/speechio/blob/v0.5.0/docs/local-models.md#两个本地模型联合验证)包括忙碌拒绝和关闭，按步骤执行。专项脚本均支持 `--help`。

## 构建与发行验证

```powershell
uv build                                 # 只构建，不做安装验收
uv run --locked python tools/verify_package.py
# 已备好适合本机的基础依赖及间接依赖 Wheel 时，可用下面这条替代上一条
uv run --locked python tools/verify_package.py --wheelhouse artifacts/wheels
```

[发行验证](https://github.com/anwen0724/speechio/blob/v0.5.0/tools/verify_package.py)从源码包构建 Wheel，检查内容和依赖声明，再用独立环境的 pip 离线安装基础包，核对依赖、导入位置及类型标记。默认先下载基础依赖 Wheel；`--wheelhouse` 只替代这一步。需要 Python 提供 `venv` 和 `ensurepip`。临时目录不可写时先检查权限和占用。

成功后 `dist/` 包含源码包 `speechio-0.5.0.tar.gz` 和标准 Python 安装包 `speechio-0.5.0-py3-none-any.whl`。上述命令都不发布。

### 本地 Wheel 安装

已有本地构建产物时，可以在目标项目的独立环境中按需选择一条命令，替换为实际文件路径。仅有 SpeechIO 的 Wheel 不足以离线安装：还需备齐所选依赖及其间接依赖的 Wheel，并在命令中加上 `--no-index --find-links 依赖包目录`。

```sh
python -m pip install "./dist/speechio-0.5.0-py3-none-any.whl"
python -m pip install "./dist/speechio-0.5.0-py3-none-any.whl[sensevoice]"
python -m pip install "./dist/speechio-0.5.0-py3-none-any.whl[voxcpm]"
python -m pip install "./dist/speechio-0.5.0-py3-none-any.whl[sensevoice,voxcpm]"
```

### 独立验收模型可选项

<details>
<summary>用 Wheel 验证 Windows x64 上的 CUDA 运行组合</summary>

若要在 Windows x64、Python 3.12 上复核发行包的 CUDA 模型组合，另选一个尚不存在的临时验收目录，使用已验证的 Wheel 和匹配的 PyTorch 构建。以下 PowerShell 命令只用于独立安装，不覆盖开发环境：

```powershell
uv venv --python 3.12 artifacts/wheel-test
$py = "artifacts/wheel-test/Scripts/python.exe"
uv pip install --python $py --index https://download.pytorch.org/whl/cu128 --no-deps "torch==2.11.0+cu128" "torchaudio==2.11.0+cu128"
uv pip install --python $py "dist/speechio-0.5.0-py3-none-any.whl[sensevoice,voxcpm]"
uv pip check --python $py
& $py -I -c "import speechio, torch; print(speechio.__file__, torch.__version__, torch.cuda.is_available())"
```

先确认导入路径位于新环境的 `site-packages`，CUDA 可用，再替换录音、期望短语和输出目录。使用 `-I` 隔离当前目录和用户级 Python 配置。

```powershell
& $py -I tools/verify_sensevoice.py .runtime/models/SenseVoiceSmall speech.wav "录音中已知的短语" --device cuda
& $py -I tools/verify_voxcpm.py .runtime/models/VoxCPM2 artifacts/wheel-listen --device cuda
```

音色特征及录音按私有数据处理。保留需要的试听资料后，清理本次创建的临时验收目录；日常开发不执行此步骤。

</details>

## 许可证

SpeechIO 采用 [MIT 许可证](https://github.com/anwen0724/speechio/blob/v0.5.0/LICENSE)。第三方依赖及模型权重分别适用各自的许可证。
