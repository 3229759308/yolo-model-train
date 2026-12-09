# 原始录像播放器

播放器递归浏览同一目录下带有 `record.csv` 和 `record.raw` 的录像。它按 CSV 中的偏移和长度读取画面，用录像时间戳安排播放，并在 RAW 尾部截断时提示可播放的范围。

## 启动

开发容器沿用 `armor_labeler` 的 PySide6 桌面环境。在任意目录运行 `video-player`，默认浏览 `/workspace/data/video`。

```bash
video-player
```

`--videos` 可指定录像根目录、单段录像的目录，或直接指定 `record.csv`、`record.raw`。`--output` 可预设抽帧目录，`--model` 可指定兼容 Shenzhen 0526 格式的 ONNX 模型。

```bash
video-player \
  --videos '/workspace/data/video/旧步兵3/蓝旧3_2m_正常/record.csv' \
  --output /workspace/data/picture
```

在 Zsh 中输入 `vid` 后按 Tab 可补全命令名，输入 `video-player --` 后按 Tab 可补全选项。`video-player --help` 可查看全部参数。已有容器若需要加载补全配置，可在当前 Zsh 运行 `source /workspace/.script/template/env_setup.zsh`。

启动脚本依次使用 `VIDEO_PLAYER_PYTHON`、`ARMOR_LABELER_PYTHON`、仓库内 `.venv-video-player-cuda/bin/python` 和 `python3`。在开发容器外可用虚拟环境安装依赖。桌面窗口需要可用的 X11 或 Wayland 会话。Ubuntu 上可用 `armor_labeler` 的脚本安装 Qt 系统库和中文字体。[system-deps.sh](../armor_labeler/system-deps.sh)

```bash
python3 -m venv /workspace/.venv-video-player
/workspace/.venv-video-player/bin/python -m pip install -r /workspace/tools/video_player/requirements.txt
VIDEO_PLAYER_PYTHON=/workspace/.venv-video-player/bin/python /workspace/tools/video_player/start.sh
```

## 播放与抽帧

- 在左侧选择录像，用空格播放或暂停。拖动时间线或输入帧序号可以定位画面。
- 拖动画面下方的「离线曝光」滑块可调整当前窗口的预览。范围为 0.0 至 5.0 EV，0.0 EV 为原始曝光，向右拖动可提亮画面。
- 在画面上滚动鼠标滚轮，以指针位置为中心缩放 100%（适应画布）至 1000%。播放和逐帧时保留当前视图，切换录像时恢复 100%。
- 放大后，在画面上按住鼠标左键或右键拖动，可以移动视图。
- 倍速可选 0.25×、0.5×、0.75×、1×、1.25×、1.5×、2×、3×、4×。
- `A` 暂停并查看上一帧，`D` 暂停并查看下一帧。
- `W` / `S` 按左侧列表顺序切换上一段 / 下一段录像，可跨文件夹。
- `Shift+W` / `Shift+S` 切换上一组 / 下一组录像文件夹，并打开其中第一段录像。切换到列表边界时停在当前录像。
- `J` 暂停并将当前画面按原分辨率保存为 PNG。已有同名文件会保留。
- 默认输出到 `/workspace/data/picture`，可在窗口内更换输出目录。

输出按录像源目录的层级保存，文件名里的帧序号从 0 开始。例如 `data/video/旧步兵3/蓝旧3_2m_正常` 的第一帧默认写到 `data/picture/旧步兵3/蓝旧3_2m_正常/蓝旧3_2m_正常_f0000000.png`。

## 批量抽帧

在右侧「批量抽帧」中选择间隔 5、10、15、30 或 60 帧，也可选择「自定义」并输入间隔。默认每 10 帧抽一张。按 `K` 或点击「开始批量抽帧」，程序会从当前录像的第 0 帧开始，每隔所选帧数保存一张原分辨率 PNG。重复抽帧会覆盖本次抽中的同名 PNG，其余已有帧会保留。抽帧时可再按 `K` 或点击「停止抽帧」，已完成写入的图片会保留。

批量输出默认为 `/workspace/data/autoextract picture`，可在右侧更换目录。文件按录像源目录层级保存，沿用 `<录像名>_f<七位帧序号>.png` 命名。按 `J` 保存当前帧时，默认写入 `/workspace/data/picture`，已有同名文件会保留。

## 整段录像识别

1. 在左侧选择录像，按 `F` 或点击右侧「识别整段录像」。默认加载 `/workspace/models/teacher/shenzhen-0526.onnx`。
2. 识别在后台逐帧进行，播放、拖动和手动逐帧都可继续使用。已处理的画面会显示四角轮廓、颜色、类别和置信度，可按 `E` 或点击「显示识别结果」切换显示。
3. 识别中按 `F` 或点击「停止识别」可保留当前进度，再按 `F` 或点击「继续识别」接着处理。识别结果随播放器会话保存在内存中。按 `J` 保存的 PNG 始终是叠加轮廓前的原始画面。

该模型接收 `float16[1,3,640,640]`，输出 `float32[1,25200,22]`。播放器按 Shenzhen 0526 的四角、置信度、颜色和类别顺序解码，并把四角坐标还原到原始画面。[Shenzhen 0526 张量格式](https://github.com/Alliance-Algorithm/rmcs_auto_aim_v2/blob/main/src/module/detector/models/shenzhen.hpp#L35-L69)

识别进度旁显示实际后端 `CUDA` 或 `CPU`。播放器优先使用 CUDA，GPU 版 ONNX Runtime 和对应的 CUDA、cuDNN 库均可加载时启用。容器外的 CPU 虚拟环境可单独安装识别依赖。[ONNX Runtime CUDA 依赖](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)

```bash
/workspace/.venv-video-player/bin/python -m pip install onnxruntime
```
