# 复现与资产来源

从仓库根目录运行。`$py` 代表安装好根目录 `requirements.txt` 的 CUDA Python。训练输出会写入本地产物目录。重建实验使用独立工作副本，以便保留原实验及哈希。

## 模型文件

单图与预览入口启动时会校验这四个资产。三份项目 checkpoint 来自本项目历次实训。对同一权重做精确重放时，使用原工作区的本地文件。重新训练的检查点应由该次实验重新锁定哈希。

| 路径 | 来源、获取或重建 | SHA-256 |
|---|---|---|
| `data/stage05_models/hand_landmarker.task` | Google AI Edge Hand Landmarker FP16 官方模型，版本 1 | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |
| `artifacts/stage04/private/reject/epoch_024.pt` | 第 4 阶段训练的有手拒识组，锁定第 24 轮。可按下方脚本重建同一实验。运行时同时读取仓库内的 `final_candidate.json` | `0591457078ef01ae10748558e50a334b631f0fa781056e04426a8c26ae2f3263` |
| `artifacts/model_final/private/weights/camera_mask.pt` | 第 5 阶段在 49 张公开图和 4 张本地实拍描边参考上训练 36 轮。原件在 `artifacts/stage05/private/adaptation/camera_mask.pt` | `6e0db59f035046feb092f5ccab1dade079dcc780956a87bd7e527d3a56c6b847` |
| `artifacts/model_final/private/weights/hand_pose.pt` | 本轮 80 轮训练，冻结公开验证集选取第 10 轮。`model_final.py train` 写出 | `361ab5cf3330135b1ed8b42eac73bf2fedc86aaec132e32b1ca89c912619af1f` |

```powershell
New-Item -ItemType Directory -Force data/stage05_models | Out-Null
Invoke-WebRequest 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile data/stage05_models/hand_landmarker.task
Get-FileHash data/stage05_models/hand_landmarker.task -Algorithm SHA256
```

如何安装和调用见 [Google AI Edge Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) 与 [PyTorch CUDA 安装说明](https://pytorch.org/get-started/previous-versions/)。仓库使用库 API、官方定位权重和第三方数据。双槽位网络、ROI 像素分割网络、姿势分类器、标注导出、评估与动作逻辑由本项目实现。

## 公开实验数据

1. HGR2B 使用官方数据页的 **400×604** 三个 ZIP，分别为图像、皮肤掩码和特征点。保存到 `data/public/hgr/`，文件名为 `hgr2b_images.zip`、`hgr2b_skin.zip`、`hgr2b_feature_pts.zip`。归档哈希见 [`public_import.json`](artifacts/stage02/public_import.json)。用于非商业科研并引用官方列出的三篇论文。归档、派生像素标注和原图按作者条件本地使用。 [HGR 官方下载与条款](https://sun.aei.polsl.pl/~mkawulok/gestures/)
2. HaGRID 的 384p 预览使用 `default/train` 零基行号 3548、3549、12381、12382、14159、15927。用数据集查看器或以下 API 取每行 `row.image.src` 并下载 JPEG 原始字节。
   `https://datasets-server.huggingface.co/rows?dataset=cj-mills%2Fhagrid-sample-30k-384p&config=default&split=train&offset=12381&length=1`。依次命名为 `hagrid_2_3548.jpg`、`hagrid_2_3549.jpg`、`hagrid_7_12381.jpg`、`hagrid_7_12382.jpg`、`hagrid_8_14159.jpg`、`hagrid_9_15927.jpg`，放在 `artifacts/stage01/source_evidence/`。其中 4 张实际进入 train，编号 3549、12381、14159、15927。原样本身份及哈希见 [冻结清单](artifacts/stage04/data_manifest.json)。预览卡标记 CC BY-SA 4.0，使用时同时查阅上游的署名与衍生条款。 [384p 数据卡](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) · [HaGRID 上游与许可](https://github.com/hukenovs/hagrid#license)
3. 空景的下载 URL、署名和许可逐图列于 [`room_sources.json`](artifacts/stage02/room_sources.json)。按 `key` 保存为 `data/public/rooms/lecture.jpg`、`modular.jpg` 和 `office.jpg`。不重新编码原图，原图哈希见冻结清单。
4. 新来源抽查图的原文件为 Ralpharama 的 [握拳，CC BY-SA 3.0](https://commons.wikimedia.org/wiki/File:Clenched_human_fist.png) 与 Moyashi-otaku 的 [V 字，CC BY 4.0](https://commons.wikimedia.org/wiki/File:A_Peace_sign_photo.jpg)。从页面的 Original file 下载，按 [`independent_fallback_extra.json`](artifacts/model_final/independent_fallback_extra.json) 保存和校验。两张图无像素标注。

数据导出用 Python 3.13 环境。曾使用 Anaconda Python 3.13.9、NumPy 2.3.5、SciPy 1.16.3、Pillow 12.0.0。原数据脚本中的 `int.bit_count()` 需 Python 3.10 及以上。

```powershell
py -3.13 -m venv .venv-data
$dataPy = '.\.venv-data\Scripts\python.exe'
& $dataPy -m pip install Pillow==12.0.0 numpy==2.3.5 scipy==1.16.3
& $dataPy artifacts/stage01/annotate_hagrid.py
& $dataPy scripts/import_hgr_stage02.py
& $dataPy scripts/stage02_visual_review.py
& $dataPy scripts/export_stage03.py
```

导出后检查 `data/coco/status.json` 与三集合 49/13/11 正实例、各 1 空景及 24/5/6 难负例。交付时用本地原始公开归档在空白副本按上述版本重建，111 张图、73 个掩码、5 份冻结文件和数据清单的 SHA-256 均与原实验逐一匹配。同像素的 PNG 在不同版本的图像库中可能拥有不同文件字节。

原样复评时，可以从原工作区复制 `artifacts/stage04/private/frozen/` 与经哈希校验的图像及掩码，也可将重建的 `data/coco/` 中三个集合 JSON 和 `rejection.json`，连同 `artifacts/stage02/splits.json` 放入冻结目录，再运行 `freeze_stage04.py` 验证，并使用原权重与锁定文件执行 `eval_stage04.py val`、`eval_stage04.py test`。要复训时，在工作副本将活动的 `data_manifest.json`、`evaluation_lock.json` 与 `final_candidate.json` 移至备份路径，再运行以下命令生成本次冻结记录。

```powershell
& $dataPy scripts/freeze_stage04.py
& $py scripts/train_stage04.py baseline
& $py scripts/train_stage04.py reject
& $py scripts/eval_stage04.py lock
& $py scripts/eval_stage04.py val
& $py scripts/eval_stage04.py test
& $py scripts/report_stage04.py
```

评估基线还需要训练产生的 `artifacts/stage04/private/baseline/epoch_033.pt`，原 SHA-256 为 `51a78afa2b1f7d839c60aad40ca6343968ce01c6fecd1decd356810030490e98`。在工作副本复评可避免覆盖旧证据。

## 实拍素材、最终训练与评估

精确复训 `camera_mask.pt` 所需的四张私有 RGB 帧及校验信息见原工作区 `artifacts/stage05/camera_reference_manifest.json`。`adapt_camera_masks.py` 从 `artifacts/stage05/private/sessions/<会话>/<file>.png` 读取原图，复用源代码中的描边坐标生成四份参考。同一批 RGB 与掩码适配图只应作训练参考或回归。

```powershell
& $py scripts/adapt_camera_masks.py --epochs 36 --seed 27
New-Item -ItemType Directory -Force artifacts/model_final/private/weights | Out-Null
Copy-Item artifacts/stage05/private/adaptation/camera_mask.pt artifacts/model_final/private/weights/camera_mask.pt
Get-FileHash artifacts/model_final/private/weights/camera_mask.pt -Algorithm SHA256
# 先将本次适配权重哈希写入工作副本的 artifacts/stage05/config.json。
& $py scripts/model_final.py freeze
& $py scripts/model_final.py train
# 将本次生成的分割与分类权重路径和哈希写入工作副本的 recommended_config.json。
& $py scripts/model_final.py evaluate
```

`freeze` 还需要原工作区的 `artifacts/stage05/private/sessions/`、已复核像素参考目录 `artifacts/stage05/private/adaptation/references/`、`artifacts/model_final/local_extra.json` 及相应本地图像，才能重建含历史摄像头回归的完整 `artifacts/model_final/data_manifest.json`。独立新来源原图按上一节取得。原样评估可直接复用原工作区的完整清单、对应素材及 `candidate_config.json`、`baseline_config.json` 引用的原权重。更换检查点后须更新副本中的 `artifacts/stage05/config.json` 与三个最终配置，使路径、SHA-256 及第 4 阶段锁定阈值与新实验一致。

本人原图、会话日志、像素参考、权重及受限数据均保存在本地忽略目录。只有代码的副本可以安装依赖和获取公开输入。完整实拍回归和原样域适配依赖本地原始素材。仅需运行单图时，准备上表四个模型文件和一张输入图即可。
