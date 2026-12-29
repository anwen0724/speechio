# SpeechIO

SpeechIO 0.5.0 是面向 Python 应用的语音处理 SDK。用本地 SenseVoiceSmall 把录音转成文本，用本地 VoxCPM2 朗读、设计声音或根据参考录音配音。可以只用音频读写，也可以在同一进程中组合使用。无需先启动界面或部署服务。

## 安装到自己的项目

使用 Python 3.12，在独立虚拟环境中安装本地 Wheel。尚未发布到包索引；没有 Wheel 时按[本地开发](#本地开发)中的打包命令构建。以下安装命令**按需选择一条**，把路径换成发行包的实际位置。

```sh
python -m pip install "./dist/speechio-0.5.0-py3-none-any.whl"
python -m pip install "./dist/speechio-0.5.0-py3-none-any.whl[sensevoice]"
python -m pip install "./dist/speechio-0.5.0-py3-none-any.whl[voxcpm]"
python -m pip install "./dist/speechio-0.5.0-py3-none-any.whl[sensevoice,voxcpm]"
```

第一条只安装基础能力，后面依次是识别、合成与音色、两者一起。安装依赖可能需要网络和数 GB 磁盘空间。运行时从指定目录加载本地文件，权重不打包，SDK 不代为下载。VoxCPM 上游本身声明了 FunASR、Gradio 等依赖，但无需准备识别模型或启动界面才能合成。

## 第一次转写和配音

先按[识别模型清单](docs/recognition.md)和[合成模型清单](docs/synthesis.md)准备要用的模型。以下路径相对于运行目录，项目内的权重放在 `.runtime/models/`，不进入 Git。可改用自己项目中的绝对路径。只需一个任务时，用对应可选依赖并运行对应部分。

```python
from speechio import LocalModel, recognize, synthesize

listener = LocalModel("iic/SenseVoiceSmall", ".runtime/models/SenseVoiceSmall")
result = recognize("speech.wav", model=listener)
print(result.text if result.has_speech else "未识别到语音")

speaker = LocalModel("OpenBMB/VoxCPM2", ".runtime/models/VoxCPM2")
audio = synthesize("你好，欢迎收听。", model=speaker, instruction="轻快自然")
audio.save("welcome.wav")
```

默认在 CPU 上运行。模型和依赖准备好后可离线调用。首版仅支持同步短段；不自动切分、拼接、重试或切换模型。输入录音建议选 30 秒以内的单声道语音。保存会替换目标文件，请选用新的输出名。

- [运行条件与模型专项验证](docs/local-models.md)：设备、依赖、离线检查和使用限制。
- [配置与公共接口](docs/runtime.md)：能力查询、实例复用、忙碌、关闭与异常恢复。
- [识别](docs/recognition.md)：语言、对齐时间与无语音结果；[工作示例](examples/recognize.py)。
- [合成和音色](docs/synthesis.md)：表达控制、两种克隆条件、音色设计、导出和加载；[连续朗读](examples/synthesize.py)与[音色复用](examples/voice.py)。

## 读取和保存音频

基础安装可直接读取 WAV、FLAC 和 MP3，不需要模型。在源码仓库可运行[示例](examples/audio.py)：`python examples/audio.py input.wav copy.wav`。

```python
from speechio import Audio

audio = Audio("input.wav")  # 或 Audio(编码文件的完整 bytes)
print(audio.format, audio.subtype, audio.sample_rate, audio.channels, audio.duration)
audio.save("copy.wav")  # 原样保存，成功后替换已有目标；不会按扩展名转码
```

`audio.data` 是独立的文件字节。`audio.samples()` 返回形状为（帧数，声道数）的 float64 数组副本。`Audio.from_samples(array, sample_rate)` 将一维单声道或二维浮点采样按原 float32/64 精度封装为 WAV。时长单位为秒，采样率为 Hz。一次读取上限 64 MiB、1600 万个标量采样、8 声道、192 kHz；编码后的 WAV 也受文件大小限制。格式或采样错误见 `speechio.errors.InputError`，文件操作失败见 `StorageError`。

## 运行 Playground

[示例应用](apps/playground/)随源码提供，不包含在 SDK Wheel 中。使用装好相应可选依赖和 SpeechIO 的 Python，在仓库根目录运行：

```sh
python tools/playground.py
```

用本机浏览器打开 <http://127.0.0.1:8765/>，按 Ctrl+C 停止。可用 `--models .runtime/models` 指定包含两个模型子目录的根目录，`--device cuda` 设置默认设备，`--port 8766` 更换端口。首次调用加载所选模型，切换任务或设备后下一次执行会更换实例。只安装一项可选依赖也能试用对应页面。

- **语音识别**：选取或拖入不超过 16 MiB 的录音。请求时间信息后，可点击识别单元回听。可复制正文、下载 TXT，或把正文送到文稿区、把录音送到克隆区。
- **语音合成**：输入文稿，可直接生成，也可从音色栏选用已有声音。继续写下一段时保留选择。回听、下载、恢复文稿和设置分别操作。
- **音色**：按描述生成几段试听，选中一段进行克隆并换句复听；也可直接用已获授权的参考录音克隆。带参考文本时不支持表达指令。确认后可临时用于合成，或命名保存，在下次启动时继续使用。

“查看 Python 示例”可复制对应操作的调用代码。独立执行前准备示例所需的同名录音或导出的音色文件，核对本地模型目录和输出路径。刷新或关闭页面会清空草稿、临时音色与生成记录，不会取消已受理的任务。先下载要保留的音频。

保存的音色和样音默认位于项目的 `.runtime/playground-data/`，可用 `--data` 指定私有目录。交换单项音色请使用“更多操作 → 导出 .siov”；音色文件不含样音，导入时可选生成。音色数据能复现声音，带参考文本时包含原文，未加密。仅在可信个人电脑本机使用，限制目录和导出文件的访问，不转发端口。

## 本地开发

在项目根目录执行。本工程使用 Python 3.12（开发版本见 `.python-version`）和 uv，已验证的 uv 版本为 `0.12.15`。首次同步需要取得对应的 Python 和锁定依赖。已有同名虚拟环境时，先确认它属于本工程，避免同步时移除其他项目的包。

```sh
uv sync --locked
uv run --locked python tools/check.py
uv run --locked python tools/verify_package.py
```

- **日常检查**：依次检查格式、静态规则、类型和常规测试。正式源码使用 Pyright 严格模式，示例应用、开发工具和测试使用标准模式。常规测试无需模型、凭据或云端服务，跳过必检用例会使检查失败。
- **打包验证**：从源码发行包构建 Wheel，核对两份产物的文件及依赖声明，再用独立 Python 环境的 pip 离线安装基础包，检查依赖、元数据、导入位置和类型标记。成功后将本次产物写入 `dist/`，不发布。需要 Python 提供 `venv` 和 `ensurepip`。

主动格式化用 `uv run --locked ruff format src tests tools apps examples typings`。只排查一个测试时可用 `uv run --locked pytest tests/architecture/test_import.py`。工程检查本身不自动改写源码。

依赖声明在 `pyproject.toml`。有意调整依赖后运行 `uv lock`，核对 `uv.lock` 的变更，再按上面的步骤验证。开发工具及其依赖只用于开发，不随 SDK 安装。

## 打包验证条件

默认按锁文件单独下载适用于当前平台的基础依赖 Wheel，再离线安装。可在打包验证命令后追加 `--wheelhouse <本地目录>`，直接提供基础依赖及间接依赖的 Wheel。验证不请求安装可选能力，也不从开发环境复制依赖。

验证优先使用系统临时目录。若系统临时目录落在工程内，脚本会在 `artifacts/` 下创建独立工作区并报告位置。工作区只用于本次验证，结束后清理。遇到权限或文件占用错误时，检查报错路径，或将 `TMPDIR` 指向工程外可写的临时目录后重试。
