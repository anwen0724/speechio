# 让文本发声

以下示例使用 [SpeechIO 0.5.0 开发版](../README.md#使用开发版)的合成和音色接口，不能直接用于 PyPI 上的 0.4.0。

安装带 `voxcpm` 的 SpeechIO，准备 [OpenBMB/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) 的本地模型。保留原始说明、许可证和同一版本的文件。至少需要 `config.json`、`tokenizer.json`、`tokenizer_config.json`、`model.safetensors`、`audiovae.pth`。使用本地分词器和模型库，不运行目录中的脚本。模型和素材只选可信来源。若准备时报告 `ConfigurationError`，即使文件齐全，也应检查权重是否完整且与配置匹配。修复原目录后，处于 `IDLE` 的实例可以重新 `prepare()`。

```python
from speechio import LocalModel, VoxCPMOptions, synthesize

model = LocalModel("OpenBMB/VoxCPM2", ".runtime/models/VoxCPM2")
with model.open() as speaker:
    first = synthesize("风慢慢停了。", model=speaker)
    second = synthesize(
        "雨还在下。", model=speaker,
        instruction="放慢语速，轻声讲故事", options=VoxCPMOptions(steps=10),
    )
first.save("first.wav")
second.save("second.wav")
```

## 一次合成一段

`synthesize(text, *, model, voice=None, reference=None, description=None, instruction=None, options=None) -> Audio`。省略声音即可普通合成，传模型配置会在返回前释放一次性实例。长稿由应用拆成适当的段落，复用实例可以省去反复加载。每段独立指定声音、指令及选项，上一段不会设置下一段的声音。先试听，再决定是否替换已有文件。

- 返回完整的 48 kHz 单声道 float32 WAV。可直接传给 `recognize`，也可读取 `.data`。没有检测到模型正常结束的依据、波形不完整或全零时抛出 `ResultError`。普通合成没有固定说话人。模型可能读错文字、漏读、偏离预期声音，甚至生成非语音；有一次短句搭配“轻快而温柔”指令时未听到目标句。使用完整语句、明确“用……语气说话”，并试听确认。SDK 不擅自调用识别模型判断内容或重做。
- `instruction` 是语速、语气、情绪、风格的自然语言提示，不是精确倍速。留空时传 `None`，不要传空字符串。描述和指令不加半角括号，SDK 会按模型约定添加。不要把模型指令写到正文起始的括号里。
- `VoxCPMOptions(steps=10)` 是模型专属能力，整数 4–20。步数影响速度和听感，建议先用默认值。
- SDK 合并连续空白，拒绝空文本、空字符、保留序列 `<|` 及无效 Unicode。目标（含描述、指令和分隔符）与参考文本分别最多 8192 字符、2000 个模型文本单元。还须满足 8192 的模型上下文及生成预算。字符数不等于模型单元数；过长时自行缩短。SDK 不自动拆分、改写数字或反复重试。

## 指定声音

以下代码沿用上面的 `model`。先按描述合成，也可用已有授权的独白替换这段合成参考。带文本时先听清并核对录音实际说了什么。

```python
from speechio import VoiceData, VoiceReference, create_voice

text = "傍晚的海面十分平静。远处，一艘白色的帆船正慢慢靠近码头。"
with model.open() as speaker:
    reference = synthesize(text, model=speaker, description="低沉的男中音")
    direct = synthesize("海风吹过灯塔。", model=speaker,
                        reference=VoiceReference(reference), instruction="平静地说")
    direct.save("clone.wav")
    voice = create_voice(model=speaker, reference=VoiceReference(reference, text=text))
voice.save("narrator.siov")

# 在另一个实例中复用，不再需要原始录音
loaded = VoiceData("narrator.siov")
synthesize("岸边的灯亮了。", model=model, voice=loaded).save("next.wav")
```

用 `description` 描述想要的声音，用 `instruction` 指定这次怎么读。用 `reference` 提供素材，用 `voice` 复用已有音色数据。能否同时使用这些条件取决于接入。以下是 **本地 VoxCPM2** 的范围：

| 合成时提供的参数 | 结果 | 可同时指定 instruction | 可用 create_voice 提取数据 |
| --- | --- | --- | --- |
| `description="低沉的男中音"` | 按声音描述生成，不保证下次是同一声音 | 是 | 否 |
| `reference=VoiceReference(audio)` | 只用参考声音 | 是 | 是 |
| `reference=VoiceReference(audio, text=caption)` | 同时用参考声音及续接条件，不拼入参考录音 | 否 | 是 |
| `voice=loaded` | 复用已提取的特征 | 与提取方式相同 | 无须再提取 |

本接入不接受 `voice` 与 `reference` 同用，也不接受在两者任一项上追加 `description`。例如，录音配合声音描述和表达指令时会报 `UnsupportedError`，不会忽略描述继续合成。可[预先检查组合](runtime.md#检查合成与创建条件)，再自行决定是否修改要求。

参考音频可用 `Audio`、路径或已编码文件字节。建议一段 5–10 秒清晰、无伴奏的单人语音，接受 0.16–30 秒，自动适配 16 kHz。多声道只在明确指定 `VoiceReference(audio, mix_down=True)` 时混音。仅在你有权这样使用声音时进行克隆。

## 创建音色数据

`create_voice(*, model, reference=None, description=None) -> VoiceData` 不需要目标文本，至少提供一种创建条件，否则报 `InputError`。本地 VoxCPM2 只支持上述两种录音条件，不能仅凭描述或录音加描述创建数据。把 `VoiceReference` 直接交给 `synthesize` 只得到音频，每次都会重新提取。要连续朗读，可以创建一次音色数据，再将它作为每次合成的 `voice`，不必先存盘。

如果喜欢某次音色设计生成的声音，可选定那段音频作为参考，另行克隆。这样得到的是一次新的克隆结果。保存声音描述或试听 WAV 都不能代替保存音色数据。

## 保存和加载音色数据

已有的版本 1 音色文件无需转换。`.siov` 路径先交给 `VoiceData`，再将对象传入 `voice`。

- **本地文件**：用 `voice.save(path)` 保存完整数据，成功后替换目标。用 `VoiceData(path)` 加载。推荐扩展名为 `.siov`。
- **应用自己的存储**：把 `voice.data` 的完整字节写入数据库或其他存储。需要复用时，取出原字节传给 `VoiceData(data)`。名称、归属和样音由应用另行保存。

保存和加载无需启动模型。加载时检查封装版本和完整性；`.model_id` 表示模型来源，`.codec` 表示特征格式。能加载不代表能用于所选模型，合成时还会检查来源和实际特征。不兼容时，请使用匹配的模型或从原素材重新创建。若恢复音色时因内存不足收到 `ExecutionError`，请关闭实例，释放资源后重新打开，仍可用原文件重试。

版本 1 封装上限为 1 MiB。`vox2-ref-1` 只含参考特征，`vox2-ref-text-1` 还含续接特征和参考文本，复用时仍不能附加表达指令。两种格式限于兼容权重和本地 VoxCPM2 接入，未设到期时间。文件未加密，请限制访问并仅加载可信来源的数据。

可运行示例（会写入输出目录）：

```sh
uv run --locked python examples/synthesize.py .runtime/models/VoxCPM2 artifacts/read
uv run --locked python examples/voice.py .runtime/models/VoxCPM2 artifacts/narration
```
