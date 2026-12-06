# 基于目标检测的手势操控

## 下载并运行

[下载 Windows 运行包（v1.1.0）](https://github.com/xxiaomu113-commits/gesture-mouse/releases/download/v1.1.0/gesture-mouse-windows.zip) · [发布页](https://github.com/xxiaomu113-commits/gesture-mouse/releases/tag/v1.1.0)

三指按住左键、拖拽和框选需要 v1.1.0 或更新版本。解压后使用该目录下的启动脚本。

需要 Windows x64、摄像头、Python 3.11 x64，以及支持 PyTorch CUDA 12.4 的 NVIDIA 显卡和驱动。运行包包含项目训练的三个权重。首次启动需要联网安装 Python 依赖并下载 Google Hand Landmarker 模型。

### 1. 安装并确认 Python 3.11

在 PowerShell 执行下面的命令。已经安装 Python 3.11 的电脑可以跳过安装命令。安装完成后，关掉终端并重新打开 PowerShell，再检查版本。

```powershell
# 仅在缺少 Python 3.11 时执行，安装 64 位版本
winget install --id Python.Python.3.11 -e --source winget --architecture x64
```

```powershell
# 检查 Python 启动器能否找到 3.11，预期显示 Python 3.11.x
py -3.11 --version
```

### 2. 进入解压目录

先在文件资源管理器中解压 `gesture-mouse-windows.zip`。如果解压到了其他位置，把下面第一条命令中的路径改成实际目录。

```powershell
# 进入下载的运行包目录。这里用默认「下载」目录举例
Set-Location -LiteralPath "$env:USERPROFILE\Downloads\gesture-mouse-windows"

# 确认当前目录有启动脚本，预期显示 True
Test-Path -LiteralPath '.\Start-Desktop.ps1'
```

### 3. 检查安装和模型初始化

```powershell
# 首次创建独立 Python 环境并安装依赖，下载定位模型，然后检查模型和预览界面
# -Check 模式会在初始化后退出，此时摄像头保持关闭
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start-Desktop.ps1 -Check
```

首次安装时，PowerShell 可能在 `Installing collected packages` 暂时没有新输出。请等待当前命令完成。看到 `CUDA model and preview UI initialized; Camera unopened.`，表示检查通过。

### 4. 启动并验证鼠标操作

```powershell
# 正式启动。后续日常使用，在解压目录运行这一条即可
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start-Desktop.ps1
```

窗口打开后，依次点击 **Start camera** 和 **Enable desktop mouse**。可先在浏览器打开包内的 [测试页面](examples/desktop-test.html)，试一下单食指移动、单食指转握拳点击，以及 V 字向上和张掌向下滚动。按 **F8** 停用鼠标控制，按 **F12** 退出。

《深度学习实践》进阶第 1 题。输入单手图像，输出手势类别和原图大小的逐像素手部二值掩码。Windows 界面提供摄像头轮廓预览和指令状态。默认只记录拟动作。第 5 阶段历史实拍实际鼠标发送次数为 0，本人视频由提交者另行提供。

| ID | 手势 | 指令 |
|---:|---|---|
| 1 | `one` 单伸食指 | 掩码指尖控制光标 |
| 2 | `fist` 握拳 | 同手从稳定食指切换至稳定握拳后单击一次 |
| 3 | `peace` 食中两指张开 | 限频向上滚动 |
| 4 | `palm` 五指张开 | 限频向下滚动 |
| 桌面规则 | `thumbs_up` 竖起拇指，其余四指收拢 | 在当前光标处左键双击一次 |
| 桌面规则 | `joined_two` 食指和中指伸直并拢，其余手指收拢 | 在当前光标处右键单击一次 |
| 桌面规则 | `spread_three` 食指、中指和无名指伸直并分开，拇指和小指收拢 | 在当前光标处按住左键，保持三指移动手可拖拽或框选，解除后松开 |
| 0 / 拒识 | 无手、多手冲突、非目标姿势或低质量结果 | 停止拟动作 |

## Windows 桌面模式

从工作区 PowerShell 启动。这条命令使用原工作区的 `nlp` 环境并默认加载最终推荐配置。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_stage05.ps1 --desktop
```

使用窗口顶部的 **Start camera** 和 **Enable desktop mouse**。状态为 **DESKTOP MOUSE ON** 时，单食指才控制光标。摄像头预热时点启用，程序会短时等待新帧；F8 可以取消等待或停用鼠标。

在浏览器打开 [`examples/desktop-test.html`](examples/desktop-test.html)，点「到页面中段」。预览窗口点 **Start camera**，画面出现后点 **Enable desktop mouse**，再切回浏览器。模式会连续响应手势，光标范围覆盖 Windows 显示器布局。将光标停到页面的计数按钮上，从单食指直接转握拳，计数应加一。将光标放到页面内容上，V 字向上滚，张掌向下滚，手离镜后停止发送。

用单食指先把光标移到按钮上，再竖拇指或并拢双指。收拢食指转为竖拇指时，左键双击使用最后确认的瞄准位置。单独竖拇指时在当前光标处双击。并拢双指应打开浏览器右键菜单。持续保持只触发一次。稳定切到另一种明确姿势或让手完全离镜一小段时间后，才能再次触发。同一姿势的短暂识别抖动不会恢复点击资格。桌面规则手势沿用分割模型输出的像素轮廓。

拖拽时，先用单食指把光标移到目标上，再切换成三指。显示 **Left button held** 后保持三指姿势并移动整只手，光标从按下处随手移动。解除手势可放下，离镜、断流、F8 停用和退出也会松开左键。框选多个文件时，从文件列表的空白处开始同样的操作。模拟测试的轨迹和释放记录保存在本机 `artifacts/stage05/private/desktop_drag/`。

如需复查三指识别，在工作区运行下列命令并点击 **开始只读诊断**。界面每三秒提示从三指切换到 V 字、再到张掌，结束后自动保存到 `artifacts/stage05/private/three_pose_diagnostic/sessions/`。整个流程只记录画面，鼠标发送次数为零。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_stage05.ps1 --desktop --three-diagnostic
```

三指诊断通过离线回放记录手数、每指的伸展或收拢依据、两处指间距、三个指尖的掩码覆盖、各指缝和模拟动作确认。公开真人照片的前后对比和模拟 Windows 测试结果保存在本机 `artifacts/stage05/private/three_pose_diagnostic/`。

一次常用距离的本机只读诊断采集了 139 帧。按画面确认三指保持区间后，旧版识别 0/41 帧，本版识别 41/41 帧并生成一次拟按下。切到 V 字时生成一次拟抬起。V 字和张掌分别识别 36/36、23/23 帧，实际系统鼠标发送 0 次。

浏览器保持前台时可按 **F8** 停用鼠标，恢复时回到预览窗口再次点 **Enable desktop mouse**。按 **F12** 退出预览和摄像头。F8/F12 同时保有当前应用的键盘行为。持续断流会解除启用。桌面模式只在本地会话写动作日志。

左侧 **Live camera** 显示最新画面，右侧显示与分析帧对应的手部轮廓。分析有延迟时左侧继续刷新。单食指转握拳时，程序根据食指相对掌心的收缩锁定最后一次确认的光标坐标。保持伸指并移动整只手仍可上下移动光标。取消收指时，稳定伸指后恢复移动。

桌面模式把镜像后画面中间的活动区映射到显示器边缘。默认范围为横向 20% 至 80%、纵向 23% 至 64%。活动区外侧分别对应屏幕四边，顶边保持时仍可横向移动。若镜头位置不同，可复制推荐配置，在副本中加入 `"desktop_pointer": {"area": [0.20, 0.23, 0.80, 0.64]}`，按左、上、右、下填写画面比例，并在启动时加 `--config <配置副本>`。状态行会区分识别类别与指针暂停原因。启动时可加 `--pointer-trace`，将每个分析帧的坐标与输出原因写入本地会话日志。

可用下方独立环境的 `& $py scripts/live_gesture.py --desktop` 启动同一模式。去掉 `--desktop` 可进入原有只读预览。离线检查在原工作区可通过 `& $py scripts/check_desktop_mode.py` 复跑，历史实拍用于识别输出回放，系统鼠标输入由模拟端接收。

## 推荐配置

使用 [`recommended_config.json`](artifacts/model_final/recommended_config.json)。MediaPipe Hand Landmarker 定位掌和指关节，项目的几何规则判定手势。`camera_mask.pt` 在 128×128 手部区域预测逐像素分数，经恢复到原图、0.50 二值化及组件一致性检查后输出轮廓。`hand_pose.pt` 提供规则类别的辅助 softmax 分数，该分数未校准。配置保留第 4 阶段锁定权重和阈值供运行时启动校验，摄像头域分支使用自己的 128×128 网络推理。

## 环境和单图推理

实测环境为 Windows、Python 3.9.25、NVIDIA RTX 4050 Laptop、CUDA 12.4、PyTorch 2.6.0+cu124、MediaPipe 0.10.21、OpenCV 4.11.0.86、Pillow 11.3.0 和 NumPy 1.24.0。原工作区使用 Anaconda `nlp` 解释器和 `data/.deps` 下的 MediaPipe 与 `opencv-python`。该目录是本机安装文件。`requirements.txt` 使用 MediaPipe 声明的 `opencv-contrib-python` 同版本发行包提供 `cv2`，环境复测使用原本机依赖。

新环境使用 Windows x64 Python 3.9 至 3.11 和支持 CUDA 12.4 的驱动。现有代码将训练和推理张量放在 CUDA 上。命令从仓库根目录运行。通过 `venv` 创建环境时，PowerShell 可直接调用解释器。

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -c "import torch,cv2,mediapipe; print(torch.__version__, torch.cuda.is_available(), cv2.__version__, mediapipe.__version__)"
```

按[复现说明](REPRODUCIBILITY.md)准备 `data/stage05_models/hand_landmarker.task` 和三个本地权重，以及任意合法获得的输入图像。推理只依赖模型资产和输入图像，历史会话、训练数据及 COCO 真值用于复训或评估。

```powershell
& $py scripts/model_final.py predict .\data\public\hgr\hgr2b\rgb\1_A_hgr2B_id16_1.jpg .\output\one --config .\artifacts\model_final\recommended_config.json
```

输出包括 `prediction.json`、`overlay.png` 和识别通过时的 `mask_0.png`。本机复跑结果为 `one` 0.9856、`peace` 0.4053，两个掩码均为 400×604。执行同一入口时，空办公室图走 `guard_no_hand`，保持零实例。`peace` 示例的分数低于候选实验中的 0.55，推荐配置仍由几何规则判定。

已有 Windows 界面入口如下，进入后由使用者手动启动摄像头。

```powershell
& $py scripts/live_gesture.py --mode debug --config .\artifacts\model_final\recommended_config.json
```

## 训练、评估和证据

完整前置文件、下载地址、实际训练参数、哈希及运行顺序见[复现说明](REPRODUCIBILITY.md)。`scripts/model_final.ps1`、`scripts/start_stage05.ps1`、`scripts/stage05_tools.ps1` 和部分 `artifacts` 历史命令脚本采用本机 `nlp` 与 `data/.deps` 路径。独立环境使用对应的 Python 入口。

| 证据 | 文件 |
|---|---|
| 第 4 阶段原始锁定对比 | [说明](artifacts/stage04/README.md)、[数据清单](artifacts/stage04/data_manifest.json)、[锁定文件](artifacts/stage04/evaluation_lock.json)、[指标](artifacts/stage04/comparison.csv) |
| 最终配置复评 | [说明](artifacts/model_final/README.md)、[汇总指标](artifacts/delivery/model_metrics_summary.json)、[训练记录](artifacts/model_final/training.json) |
| Git 提交范围 | [提交清单](SUBMISSION.md) |

同源复评使用已报告过的 HGR2B 未见参与者测试集。摄像头历史帧用作回归，四张像素描边参考参与过分割适配。此前未用的两张独立静态公开照片均被拒识。普通室内场景仍缺覆盖四类和难负例的独立验证。代码仓库链接待填写。
