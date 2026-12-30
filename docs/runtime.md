# 选择本地模型并管理实例

以下接口适用于 [SpeechIO 0.5.0](../README.md#从-pypi-安装)。从 0.4.0 迁移请先阅读[版本变更说明](../CHANGELOG.md)。

公共入口从 `speechio` 导入，异常从 `speechio.errors` 导入。音频、转写、合成和音色数据分别见 [Audio](../README.md#读取和保存音频)、[识别](recognition.md)、[合成与音色](synthesis.md)。

## 在任务间传递完整音频

| 接口 | 约定 |
| --- | --- |
| `Audio(source)` | `str` 或 `pathlib.Path` 指向本地普通文件，`bytes` 为包含文件头的完整音频。构造时读取独立快照和元信息，不接收裸 PCM 字节 |
| `Audio.from_samples(samples, sample_rate)` | NumPy float32 / float64，按帧排列，一维为单声道，二维为（帧数，声道数）。采样必须有限；掩码数组须由应用先处理缺失值并转换为普通数组。采样率为正整数 Hz，返回相同浮点精度的 WAV，扩展头报告为 WAVEX |
| `data`、`format`、`subtype` | 完整编码字节、实际容器或格式、采样编码。例如 WAV 与 FLOAT，不能仅凭扩展名推断 |
| `sample_rate`、`channels`、`frames`、`duration` | 采样率（Hz）、声道数、每声道帧数、时长（秒）。帧数乘声道数为标量采样总数 |
| `samples()` | 解码为独立的二维 float64 数组；单声道也是（帧数，1）。不可解码或非有限值抛出 `InputError` |
| `save(path)` | 写出原编码字节，不按扩展名转码。成功返回 `None`；不会创建缺失的父目录 |

例如，手机录音可直接传入 `Audio("memo.m4a")`，也可以把同一份文件字节用于识别或克隆。只接受单音轨录音，允许内嵌封面。多音轨、视频、依赖外部资源的容器和不支持的编码会触发 `InputError`。

| `format` | `subtype` |
| --- | --- |
| WAV、WAVEX | PCM_U8、PCM_16、PCM_24、PCM_32、FLOAT、DOUBLE、ALAW、ULAW |
| FLAC | PCM_S8、PCM_16、PCM_24 |
| MP3 | MPEG_LAYER_III |
| M4A | AAC、ALAC |
| AAC（ADTS） | AAC |
| WEBM | OPUS |
| OGG | OPUS、VORBIS |

帧数按解码后实际可用的信号计算。没有可靠长度时，构造快照会逐块解码计数。没有明确标记的编码填充不会被猜测性裁剪，因此时长可能与采集时不同。能从文件结构判定的截断在读取时报告。读取成功后，查看属性和原样保存不要求完整解码。仅在解码时才发现的损坏会使取采样或准备任务输入失败，原编码字节仍可取出和保存。

`Audio.save` 和 `VoiceData.save` 都需要文件名。直接传入 `"copy.wav/"` 等以路径分隔符结尾的字符串会收到 `InputError`。如果先构造 `Path("copy.wav/")`，末尾分隔符已经消失，保存时会按 `copy.wav` 处理并可能替换已有文件。接收用户输入时，建议将目标字符串直接传给 `save`。

例如，`recognize(synthesize(text, model=speaker), model=listener)` 通过内存直接传递。仍须满足[识别时长限制](recognition.md#输入与选择)，识别结果不能代替试听。应用无须为了传给模型而先保存到磁盘。

## 先判断支持，再检查本机能否使用

### 查询支持的模型

用 `list_models() -> tuple[ModelSupport, ...]` 取得当前 SDK 版本支持的全部模型。每个模型标识只出现一次。按能力筛选后，直接把选中的 `model_id` 传给 `LocalModel`，无需猜测目录名或依赖返回顺序。

```python
from speechio import list_models

for info in list_models():
    if info.synthesis is not None:
        print(info.model_id, info.devices)
```

已知模型标识时，`support(model_id) -> ModelSupport` 返回与列表中该项一致的支持信息。标识须为区分大小写的字符串，类型不符或未找到时抛出 `ConfigurationError`。

两个查询只读取 SDK 的支持声明。只安装基础包即可使用，不联网、不加载推理库或模型，也不扫描本地目录或探测设备。即使本机没有权重，列表仍包含该模型。

### 选择并准备模型

例如，查询识别模型是否支持所需的时间粒度，再准备实例并转写录音：

```python
from speechio import LocalModel, State, recognize, support

info = support("iic/SenseVoiceSmall")
print(info.library, info.devices)
if info.recognition and "token" in info.recognition.time_units:
    local = LocalModel(info.model_id, ".runtime/models/SenseVoiceSmall", device="cpu")
    with local.open() as instance:
        instance.prepare()
        print(instance.device, instance.state, instance.capabilities.model_id)
        result = recognize("speech.wav", model=instance, timestamps="token")
    print(instance.state == State.CLOSED, result.text)
```

0.5.0 的两种本地接入分别提供以下能力：

- `iic/SenseVoiceSmall`：`recognition` 提供 `languages`、`time_units`、`sample_rate`、`min_seconds`、`max_seconds`。
- `OpenBMB/VoxCPM2`：`synthesis` 提供 `sample_rate`、`instruction`、`max_tokens`、`steps`（最少、最多）和 `default_steps`。其 `voice` 按用途列出声音条件：

  - `direct`：可直接合成。包括 `unspecified`（不指定音色）、`design`（声音描述）、`reference`（仅参考音频）和 `with_text`（参考音频及参考文本）。`voice.design` 等同于 `"design" in voice.direct`。
  - `creation`：可单独[创建音色数据](synthesis.md#创建音色数据)。当前只有 `reference` 和 `with_text`。可用录音的条件见 `sample_rate`、`min_seconds`、`max_seconds`。`presets` 为空元组，表示无预设音色。
  - 复用已有数据时，核对模型标识和特征格式 `reference_codec` 或 `with_text_codec`。带参考文本的克隆及其复用均受 `instruction_with_text` 限制，当前不能与表达指令同时使用。

不具备的任务对应字段为 `None`。向任务明确传入语言、时间粒度、声音或控制组合，就是要求满足这些条件，不会自动换用其他条件。加载前不能仅靠支持声明判断驱动、内存、权重和分词结果是否符合要求。

## 检查合成与创建条件

直接使用 `support(model_id)`、`list_models()` 中的单项或 `instance.capabilities`。下面的检查不读录音、不加载权重，文件可以尚未准备好。

```python
from speechio import VoiceReference, support
from speechio.errors import UnsupportedError

info = support("OpenBMB/VoxCPM2")
source = VoiceReference("ref.wav")
info.check_synthesis(reference=source, instruction="轻声说")
info.check_voice_creation(reference=source)
try:
    info.check_synthesis(reference=source, description="低沉", instruction="轻声说")
except UnsupportedError as error:
    print(error)  # 本接入不允许在参考声音上附加声音描述
```

- `check_synthesis(*, voice=None, reference=None, description=None, instruction=None, options=None)` 检查这些条件能否同时用于合成，不需要目标文本。
- `check_voice_creation(*, reference=None, description=None)` 判断能否单独取得可复用数据。
- 两者通过时返回 `None`。缺少必要输入或取值无效报 `InputError`，不支持组合报 `UnsupportedError`，已有音色的来源或格式不兼容报 `CompatibilityError`。实际提交时 SDK 再执行相同判断，并检查正文、素材内容与运行条件。

## 谁打开，谁关闭

`LocalModel(model_id, directory, device="cpu")` 是不可变的配置。选用 `cuda` 需要相符的 PyTorch 和驱动，不可用时不会退回 CPU。用配置直接调用会在此次任务结束时关闭。对多段任务使用 `with local.open() as instance:`，或在 `finally` 中 `instance.close()`。不同实例独立加载，注意内存及显存占用。

`open()` 要求模型标识和设备是受支持的字符串，目录是指向现有文件夹的非空字符串或 `pathlib.Path`。配置不符时抛出 `ConfigurationError`。成功时返回 `Instance`，其 `.capabilities` 是所选接入的支持范围，`.device` 是选定设备，`.state` 是即时状态。对同一实例的提交和关闭不用自行加锁，但状态查询不预留资源。用 `prepare()` 提前加载，或由第一次有效调用加载。

| State | 应用如何处理 |
| --- | --- |
| IDLE | 尚未加载，或初始化失败后已清理。修正缺失资源后可重新准备 |
| READY | 已加载，可继续提交 |
| BUSY | 初始化或任务正在占用，重复使用立即报忙，不排队 |
| CLOSING | 已拒绝新任务，待正在执行的调用结束后释放 |
| CLOSED | 已释放。重复关闭无副作用；新任务须打开新实例 |
| FAILED | 无法保证安全复用，关闭并重建。若关闭失败，检查资源并重试关闭 |

关闭释放实例持有的模型引用，不清空宿主全局分配器缓存，不撤销正在执行的任务。已交付的录音、音色数据和识别结果独立有效。若释放途中发生 `KeyboardInterrupt`，中断会继续传出。实例处于 `FAILED` 时可以再次调用 `close()` 完成清理。

## 按异常处理恢复，不匹配消息文本

所有 SDK 异常继承 `SpeechIOError`。识别、合成、创建音色以及实例准备和关闭报告这类错误时，保留应用调用位置和必要的清理说明，不附带内部模型调用栈及原生异常链。用具体类型决定下一步：

- `InputError`、`UnsupportedError`、`CompatibilityError`：分别修正内容或参数、改用支持的任务或组合、使用兼容的音色数据。不会自行退回到其他声音。
- `StorageError`：检查读写目标、权限、磁盘，必要时另存。保存成功才会替换目标。若保存失败且临时文件清理也失败，异常会同时说明保存失败原因和目标目录中的残留风险。排除故障后可用原快照重试。
- `ConfigurationError`、`DependencyError`：检查模型标识、目录、文件、设备及当前 Python 的依赖；改变配置后重新打开。
- `BusyError`：由应用选择稍后再试或使用另一个实例。`ClosedError`：实例已进入关闭流程或不再可用。
- `ResultError`：模型响应无法交付，属于 `ExecutionError` 的子类，须先捕获；若实例仍就绪可调整输入。`ExecutionError`：执行或释放失败，核对状态，关闭受影响的实例。出错不会自动改用其他模型或联网上传。
