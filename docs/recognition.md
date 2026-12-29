# 从本地录音取得正文

以下示例使用 [SpeechIO 0.5.0 开发版](../README.md#使用开发版)的识别接口，不能直接用于 PyPI 上的 0.4.0。

安装带 `sensevoice` 可选依赖的 SpeechIO，在应用目录准备 [iic/SenseVoiceSmall](https://modelscope.cn/models/iic/SenseVoiceSmall) 的模型文件。下例假设保存在 `.runtime/models/SenseVoiceSmall`。目录中须有 `config.yaml`、`model.pt`、`am.mvn`、`chn_jpn_yue_eng_ko_spectok.bpe.model`，保留下载包的许可和说明。只加载自己信任的模型文件。库不下载缺失文件。

```python
from speechio import LocalModel, recognize

model = LocalModel("iic/SenseVoiceSmall", ".runtime/models/SenseVoiceSmall")
result = recognize("speech.wav", model=model)
if result.has_speech:
    print(result.language, result.text)
else:
    print("未识别到语音")
```

一次性调用结束会释放实例。连续转写时复用实例：

```python
from pathlib import Path

with model.open() as instance:
    instance.prepare()  # 可省略；默认在首次使用时加载
    first = recognize("speech.wav", model=instance, language="zh", timestamps="token")
    second = recognize(Path("another.flac").read_bytes(), model=instance)
for unit in first.timestamps or ():
    print(unit.start_ms, unit.end_ms, unit.text)
```

## 输入与选择

- `recognize(audio, *, model, language="auto", timestamps=None, mix_down=False)` 接受本地路径、完整文件字节或 `Audio`。每次 0.025–30 秒；整段处理，不自动切分。模型使用 16 kHz 单声道，自动适配采样率。多声道仅在指定 `mix_down=True` 时等权平均，反相声道可能相互抵消。
- `language` 支持自动识别与提示普通话 zh、粤语 yue、英语 en、日语 ja、韩语 ko。它不执行翻译，也不强制输出该语种。专有名词、中英混读、标点和数字可能有误，结果经过模型文本规整。
- `timestamps="token"` 要求返回带时间的识别单元，默认不请求。SenseVoiceSmall 的单元可能是汉字、英文单词、数字或标点，不承诺语义分词、精确字幕切点或句级时间。其他粒度在推理前拒绝。

## 判读 Recognition

`text` 是去除控制标记后的最终正文；`language` 是模型报告的语言，没有可靠值时为 `None`。`has_speech` 表示是否返回了非空正文，不是语音活动检测。适配后的模型输入全零时直接判为无语音，不做响度阈值过滤。非零噪声可能让模型输出标点甚至不存在的字词，此时仍保留识别文本，不能用这个字段证明录音中有人说话。

需要回听时，先判断 `timestamps`：

- `None`：未请求时间，`time_unit` 和 `time_source` 也为 `None`。
- `()`：已请求时间，但未识别到语音，没有可定位的文字。
- 非空元组：每个 `TimeSpan` 包含识别单元的文本和相对原录音起点的 `start_ms`、`end_ms`。默认打印时间单元只显示时间，读取文字请用 `.text`。起点为 0 表示从录音开头回听。末单元在模型帧取整范围内收至原录音边界。

请求时间时，`time_unit="token"` 表示时间粒度，起止数值的单位是毫秒。`time_source` 区分模型对齐（`SenseVoiceSmall CTC`）与全零输入判断（`digital silence`）。保存全文直接使用 `result.text`，拼接识别单元可能丢失空格。模型未提供正文所需的时间对应关系时抛出 `ResultError`，不以空序列代替。

可运行 [examples/recognize.py](../examples/recognize.py)。在仓库根目录执行：

```sh
uv run --locked python examples/recognize.py .runtime/models/SenseVoiceSmall speech.wav --timestamps
```
