# SpeechIO 版本变更

## 0.5.0

本版重新设计了 Python 公共接口，**与 0.4.0 不兼容**。以下说明适用于从旧版迁移的项目。发行日期和可下载文件见 [PyPI 发行历史](https://pypi.org/project/speechio/#history)。

### 本版提供的能力

- 基础包使用 PyAV 读取单音轨 WAV/WAVEX、FLAC、MP3、M4A、AAC（ADTS）、WebM 和 Ogg。可原样保存文件、将浮点采样封装为 WAV 或 WAVEX、查询模型支持范围和读写音色文件。
- 使用 SenseVoiceSmall 转写本地录音，可取得相对原录音的识别单元时间。
- 使用 VoxCPM2 朗读文本、控制表达、按描述设计声音或按参考录音克隆。可单独创建音色数据，保存后在兼容的项目中复用。

### 从 0.4.0 迁移

Python 最低版本从 3.11 提高到 3.12。建议先保留原项目和锁文件，在新的 Python 3.12 环境中按[安装说明](README.md#从-pypi-安装)选择依赖。模型权重另行准备。

| 原用法 | 0.5.0 的使用方式 |
| --- | --- |
| 按旧模型名称安装可选依赖，传入旧版配置 | 选用 `sensevoice` 或 `voxcpm`，用 `list_models()` 查询模型标识，再用 [LocalModel](docs/runtime.md#选择并准备模型) 指定目录和设备 |
| `transcribe_audio` | 调用 [recognize](docs/recognition.md)，读取 `result.text`；需要定位时传 `timestamps="token"`，起止时间单位为毫秒 |
| `synthesize`、`clone_voice` | 按[新合成接口](docs/synthesis.md)传入文稿和模型，返回 `Audio`。单次配音可直接提供参考录音，需要复用时用 `create_voice` 创建 `VoiceData` |
| 分别管理转写与合成对象 | 一次性调用传模型配置；连续任务用 `with model.open() as instance:` 复用实例。按[异常类型](docs/runtime.md#按异常处理恢复不匹配消息文本)处理失败 |

音频导入按[容器与编码组合](docs/runtime.md)检查。原来依赖自动选择第一条音轨、从视频取音或读取特殊压缩 WAV（如 ADPCM）的应用，请先提取单音轨或转换为受支持的 PCM WAV。

0.5.0 提供本地、同步的单段处理。旧版的云端调用、流式和异步接口、麦克风采集、唤醒与会话管理不在本版中。Whisper、Nemotron、Qwen3-TTS 和 Kokoro 的旧接入不能通过改写可选项名称迁移。换用其他模型前请保留原录音与音色数据，旧模型的音色不能直接当作 VoxCPM2 音色使用。

依赖旧功能的应用可继续使用 [0.4.0](https://pypi.org/project/speechio/0.4.0/)，将依赖固定为 `speechio==0.4.0`，保留原有可选项。迁移后如需恢复，使用原应用代码、依赖锁定配置和对应模型文件重建原环境。
