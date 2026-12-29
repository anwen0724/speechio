# SpeechIO

SpeechIO 是面向 Python 应用的语音处理 SDK。新版处于基础工程建设阶段，尚未提供语音处理功能或发布正式版本。

## 本地开发

在项目根目录执行。本工程使用 Python 3.12（开发版本见 `.python-version`）和 uv，已验证的 uv 版本为 `0.12.15`。首次同步需要取得对应的 Python 和锁定依赖。已有同名虚拟环境时，先确认它属于本工程，避免同步时移除其他项目的包。

```sh
uv sync --locked
uv run --locked python tools/check.py
uv run --locked python tools/verify_package.py
```

- **日常检查**：依次检查格式、静态规则、类型和常规测试。正式源码使用 Pyright 严格模式，开发工具和测试使用标准模式。常规测试无需模型、凭据或云端服务，跳过必检用例会使检查失败。
- **打包验证**：从源码发行包构建 Wheel，核对两份产物的文件及依赖声明，再用独立 Python 环境的 pip 离线安装基础包，检查依赖、元数据、导入位置和类型标记。成功后将本次产物写入 `dist/`，不发布。需要 Python 提供 `venv` 和 `ensurepip`。

主动格式化用 `uv run --locked ruff format src tests tools`。只排查一个测试时可用 `uv run --locked pytest tests/architecture/test_import.py`。工程检查本身不自动改写源码。

依赖声明在 `pyproject.toml`。有意调整依赖后运行 `uv lock`，核对 `uv.lock` 的变更，再按上面的步骤验证。开发工具及其依赖只用于开发，不随 SDK 安装。

## 打包验证条件

当前基础包无需第三方运行依赖。若需从本地安装基础依赖，可在打包验证命令后追加 `--wheelhouse <本地目录>`，提供适用于目标平台的依赖及其间接依赖的 Wheel。验证不请求安装可选能力，也不从开发环境复制依赖。

验证优先使用系统临时目录。若系统临时目录落在工程内，脚本会在 `artifacts/` 下创建独立工作区并报告位置。工作区只用于本次验证，结束后清理。遇到权限或文件占用错误时，检查报错路径，或将 `TMPDIR` 指向工程外可写的临时目录后重试。
