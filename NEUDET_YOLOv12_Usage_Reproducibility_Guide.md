![1777447360227](image/NEUDET_YOLOv12_Usage_Reproducibility_Guide/1777447360227.png)![1777447758240](image/NEUDET_YOLOv12_Usage_Reproducibility_Guide/1777447758240.png)## FTDCA-Net (YOLOv12-NEUDET) 使用指南与复现说明

本文件面向需要复现你在“视觉计算机领域手稿”中报告的 `YOLOv12-NEUDET` 结果的读者。它基于你当前仓库中的配置文件 `new_moudule.yml`、训练入口 `train.py` 以及自定义实现 `ultralytics/nn/modules/custom.py`。

> 重要：请在提交/发布前将文中“永久链接与 DOI”占位符替换为真实值。该部分是提高透明度和可重复性的关键要求。

---

### 1. 永久链接与 DOI（必须在论文摘要/补充材料中给出）

请将下面字段替换为你最终发布版本的永久链接（建议使用 GitHub commit/tag 的永久页面，或 Zenodo 的记录页/DOI）。

**代码（Code DOI，可选但强烈建议）**
- GitHub 永久链接（建议指向 commit 或 tag）：
  - `D:\55555555555555555555555555555555\5555555555555555555555555555555\555555555-77\yolov12-main - 2\NEUDET_YOLOv12_Usage_Reproducibility_Guide.md`（例如：`https://github.com/<org>/<repo>/tree/<COMMIT_SHA>`）
- Zenodo 代码记录（Record URL 或 DOI）：
  - `REPLACE_WITH_ZENODO_CODE_RECORD_OR_DOI`（例如：`https://doi.org/<DOI_CODE>`）

**数据（Dataset DOI，建议）**
- Zenodo 数据集记录（Record URL 或 DOI）：
  - `REPLACE_WITH_ZENODO_DATA_RECORD_OR_DOI`（例如：`https://doi.org/<DOI_DATA>`）

**相关手稿（Manuscript）**
- 手稿永久链接（arXiv/期刊 DOI 等）：
  - `REPLACE_WITH_MANUSCRIPT_LINK`

**引用建议（请确保读者能直接引用）**
- 建议在 `README/补充材料/摘要` 里明确说明：
  - “这些代码与本手稿（上述链接）直接相关，已用于论文中的方法与实验。”
  - 并鼓励读者引用该手稿。

---

### 2. 一句话概述（这套配置做了什么）

该配置在 Ultralytics 的 YOLOv12 单阶段检测框架上，引入两个面向 NEU-DET 缺陷纹理特征的自定义模块：

1. **`FFTF_Block`**（Frequency-Texture Fusion Block）：在 Backbone 中融合高频纹理细节、低频语义信息与多方向边缘先验，并通过 Area-Aware Channel Mixer（区域通道混合）提升对 `crazing` 等细裂纹纹理的表达。
2. **`DCA_Module`**（Defect-Context Aggregation Module）：在 Head 中聚合局部边界上下文、全局语义上下文与跨尺度上下文，并使用 **Class-Aware Context Gating**（类别感知门控）缓解类别混淆。

同时，训练使用自定义损失 **`TDC_Loss`**（Texture-Driven Contrastive Loss），在标准 YOLOv12 检测损失基础上叠加：

- 基于方向边缘描述符的 **对比学习（InfoNCE 风格）纹理项**；
- 缺陷尺寸自适应加权（提升小缺陷/细裂纹的梯度贡献）；
- `crazing` 类别定向增强与额外惩罚项。

---

### 3. 工程关键文件与它们的角色

| 文件 | 作用 |
|---|---|
| `new_moudule.yml` | 定义模型结构（Backbone/Head）、类别数 `nc=6`、并指定 `criterion: TDC_Loss`，以及 `TDC_Loss` 的超参数。 |
| `train.py` | 训练入口：加载 `new_moudule.yml`，动态生成“绝对路径版”的 data.yaml 指向 `NEU-DET`，执行训练、验证与结果导出。 |
| `ultralytics/nn/modules/custom.py` | `FFTF_Block`、`DCA_Module`、`TDC_Loss` 的实现代码。 |
| `ultralytics/nn/tasks.py` | 决定如何从 YAML 选择自定义 `criterion`：当 `criterion_name == "TDC_Loss"` 时构建 `TDC_Loss`。 |

---

### 4. 复现所需环境与依赖（Dependencies）

#### 4.1 Python/深度学习栈
- Python：建议 >= 3.9（与你的 Ultralytics 版本匹配即可）
- PyTorch：GPU 或 CPU 都可；GPU 复现实验建议使用 CUDA 对应版本

#### 4.2 训练/验证所需 Python 包（从代码导入推断）
你的代码显式使用了以下包：
- `torch`（必需）
- `ultralytics`（此工程内含本地 `ultralytics/`，但依赖项仍需安装）
- `pandas`（`train.py` 中用于导出指标 CSV）
- `tabulate`（`train.py` 中用于打印表格）
- `opencv-python`、`numpy`、`PIL`（Ultralytics 内部常用；在 `ultralytics/utils/checks.py`、`ultralytics/utils/plotting.py` 等处会触发）
- `thop`（用于模型 GFLOPs 估计；在 `ultralytics/nn/tasks.py` 中导入）

> 建议：如果你使用的是该仓库自带的 `ultralytics/` 代码，仍建议通过 pip 安装其依赖项（否则运行过程中可能触发 `check_requirements()` 自动安装或报错）。

---

### 5. 数据集 NEU-DET 准备（Dataset Format）

你的 `train.py` 会把 data.yaml 动态写成：

- `path: <repo根目录>/NEU-DET`
- `train: images/train`
- `val: images/val`
- `nc: 6`
- `names: ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']`

因此，你需要保证 `NEU-DET` 目录结构满足 Ultralytics YOLO detection 数据格式（相对于 `path`）：

```
NEU-DET/
  images/
    train/
      xxx.jpg (或 png 等图片格式)
    val/
      yyy.jpg
  labels/
    train/
      xxx.txt
    val/
      yyy.txt
```

#### 5.1 `labels/*.txt` 格式（YOLO 标注格式）
每个标签文件的每一行对应一个框，格式一般为：
`class_id x_center y_center width height`

其中坐标为**归一化到 [0,1]**（相对于图片宽高），`class_id` 为 0~5 对应上面的 6 个类别名。

---

### 6. 模型配置详解（来自 `new_moudule.yml`）

#### 6.1 类别与缩放（scales）
- `nc: 6`
- `names: [...]`（6 类）
- `scale: n`
- `scales: n: [0.50, 0.25, 1024]`

在 Ultralytics 的 `parse_model()` 中，`scale` 用于控制 depth/width 的缩放倍数，从而影响 Backbone/Head 中各层的通道与重复次数。

#### 6.2 Backbone 结构与 `FFTF_Block` 注入位置

Backbone（抽象表示）包含：
- 若干 `Conv` 与 `C3k2` 层；
- 在某个中间 stage 后插入 `FFTF_Block`：
  - YAML：`- [-1, 1, FFTF_Block, [3, 1, 3, 64, 4, 2]]`
  - 参数含义（按自定义模块构造函数）：
    - `hp_k=3`：高频分支卷积核大小（深度可分离卷积）
    - `lp_k=1`：低频/语义分支卷积核大小
    - `edge_k=3`：多方向边缘先验的核大小（内部会推导 dilation）
    - `mix_hidden=64`：区域通道混合隐层维度
    - `mix_heads=4`：当前 `FFTF_Block` 实现中未显式使用（仅作为接口参数保留）
    - `area_split=2`：区域划分尺度（区域注意力的池化尺度）

`FFTF_Block` 在第一次 `forward()` 时采用 **lazy init**，根据输入特征的通道数自动构建内部卷积层。

#### 6.3 Head 结构与 `DCA_Module` 注入位置

Head 使用多尺度特征融合（Upsample + Concat + 若干 A2C2f/C3k2），并在 Detect 前插入：
- YAML：`- [-1, 1, DCA_Module, [3, 2, 32]]`

对应自定义模块参数：
- `local_kernel=3`：局部深度可分离卷积分支核大小
- `global_heads=2`：当前实现中未显式使用（仅作为接口参数保留）
- `gate_hidden=32`：类别感知门控中间维度

同样，`DCA_Module` 也采用 lazy init，根据输入通道数动态构建内部层。

#### 6.4 损失函数选择与 `TDC_Loss` 超参

- YAML：`criterion: TDC_Loss`
- 并在 YAML 下存在：
  - `TDC_Loss.weights`：`reg/cls/obj/tex/size` 等权重
  - `TDC_Loss.texture`：`temp`（对比学习温度）
  - `TDC_Loss.size`：`small_thr/boost_small/crazing_boost/...`

在 `ultralytics/nn/tasks.py` 的 `init_criterion()` 中，当读取到 `criterion_name == "TDC_Loss"` 时，会从 YAML 中解析 `TDC_Loss` 配置并构建自定义损失对象。

**TDC_Loss 当前 YAML 超参（建议用于复现对齐）**
- `weights.reg=1.0`、`weights.cls=1.0`、`weights.obj=1.0`：当前代码中这些权重参数在 `forward()` 里未单独乘到 box/cls/dfl 子项上（见文中注意事项）。
- `weights.tex=1.8`：纹理对比项权重（主要生效项之一）
- `weights.size=1.0`：尺寸自适应缩放强度（主要生效项之一）
- `texture.temp=0.07`：InfoNCE 温度
- `size.small_thr=0.01`：小缺陷判定阈值（归一化面积）
- `size.boost_small=3.5`：小缺陷增强倍数
- `size.crazing_class=0`：`crazing` 类别索引
- `size.crazing_boost=3.5`：`crazing` 定向增强倍数

#### 6.5 预期性能与资源增量（来自 YAML）
- `expect.mAP50`：`>=95%`
- `expect.mAP50_crazing`：`>=92%`
- `expect.param_delta`：`<=+7%`（FFTF_Block `<=+4%` + DCA_Module `<=+3%`）
- `expect.flops_delta`：`<=+12%`（FFTF_Block `<=+7%` + DCA_Module `<=+5%`）

此外，YAML 中还对两个创新模块的开销做了约束（param_guard）：
- `FFTF_Block.param_guard`：`params_ratio<=0.04`、`flops_ratio<=0.07`
- `DCA_Module.param_guard`：`params_ratio<=0.03`、`flops_ratio<=0.05`

---

### 7. 自定义模块算法细节（实现层面）

下面描述与 `ultralytics/nn/modules/custom.py` 代码一致的关键计算路径。

#### 7.1 `TDC_Loss`：整体结构

`TDC_Loss` 的实现是“**基础检测损失 + 纹理对比项 + 尺寸自适应缩放 + crazing 定向增强**”。

1. **基础损失**：调用 Ultralytics 的 `v8DetectionLoss(model, tal_topk)`。
2. **纹理对比项**：从预测特征（取前两个特征层 `feats[:2]`）与原图（插值到特征尺寸）构造方向边缘描述符，并进行 InfoNCE 风格对比。
3. **尺寸自适应缩放**：用目标框面积生成 `size_weight`，并动态缩放 `base_loss_sum`；同时根据 `size_weight` 调整纹理对比项的权重。
4. **crazing 增强与惩罚**：统计 batch 内 `crazing_count`，对基础损失与总损失施加额外 boost 与 `crazing_penalty`。

最终返回：
- `total_loss`（参与反传）
- `loss_items`（用于日志：沿用基础损失的 detach 版本）

> 注意：`TDC_Loss` 在代码中接收了 `reg/cls/obj` 等权重参数，但在当前 `forward()` 里并未把它们单独乘到 box/cls/dfl 子项上；实际主要生效的权重包括：`tex(weight_tex)`、`size(weight_size)`、`texture_temp`、`small_thr/boost_small`、`crazing_class/crazing_boost` 等。

#### 7.2 方向边缘描述符（Texture Descriptor）

`TDC_Loss._edge_descriptor(x)`：
- 将输入张量 `x` 转为灰度：`x_gray = x.mean(dim=1, keepdim=True)`
- 用固定 4 个方向的 edge_kernels 做 `conv2d` 得到方向边缘响应（水平/垂直/对角/反对角）
- 对边缘响应进行多尺度增强（avg_pool + max_pool + 非线性增强），得到增强边缘图
- 生成多尺度全局描述符：
  - `AdaptiveAvgPool2d` 到 `(1,1)`、`(2,2)`、`(4,4)`，并 flatten 后拼接
- 返回最终拼接向量作为纹理描述符

#### 7.3 InfoNCE 风格纹理对比损失

`texture_contrastive_loss(feat_desc, img_desc, temperature)`：
- 对描述符做 `L2 normalize`
- 当 batch 内样本数 `bs>1`：
  - `logits = feat_desc @ img_desc.T / temperature`
  - `labels = [0,1,2,...,bs-1]`
  - 计算 `cross_entropy(logits, labels)`（正样本是同 index 的配对）

当 `bs<=1`：
- 退化为余弦相似度的拉近项：`1 - dot(feat_desc, img_desc)`

#### 7.4 缺陷尺寸自适应加权（Adaptive Size Weight）

`adaptive_size_weight(bboxes, classes)`：
- 计算目标框面积：`areas = bboxes[:,2]*bboxes[:,3]`
- 若 `areas < small_thr`：设更大权重（由 `boost_small` 控制）
- 若属于 `crazing_class`：进一步根据面积落在不同区间做倍率提升（`crazing_boost` 等）
- 返回 `weights.mean()` 作为标量缩放因子 `size_weight`

#### 7.5 `FFTF_Block`：频域/纹理融合与区域通道混合

`FFTF_Block` forward：
1. **高频分支**：`high_freq_branch(x)` + `high_freq_residual(x)` 残差增强
2. **低频/语义分支**：`low_freq_branch(x)` 输出全局门控，再扩展到空间尺寸
3. **多方向边缘分支**：对灰度输入进行多方向边缘卷积并增强，接入 `edge_branch`
4. **三分支门控**：`branch_gate(x)` 输出三路权重，对高频/低频/边缘分支分别缩放（边缘分支带额外 boost）
5. **融合与边缘注意力放大**：concat + `fuse_conv`，并使用边缘图派生注意力进一步放大细裂纹区域
6. **Area-Aware Channel Mixer**：两尺度区域池化（`area_split`）生成 `area_attn`，对 fused 做逐元素缩放
7. **输出残差**：`return x + output_conv(fused)`

#### 7.6 `DCA_Module`：局部/全局/跨尺度上下文 + 类别感知门控

`DCA_Module` forward：
1. 局部分支：`local_path(x)` + 多尺度空间注意力融合（对细裂纹局部边界增强）
2. 全部分支：`global_path(x)` 得到全局语义门控并扩展到空间尺寸
3. 跨尺度分支：`cross_scale_path(x)`（2x2 池化后上采样回特征分辨率）
4. 类别感知门控：
   - 将局部/全局/跨尺度特征各自 `AdaptiveAvgPool2d(1)` 拼接成上下文向量
   - 通过 `class_aware_gate` 生成 3 路权重（Softmax）
   - 对三路上下文进行加权融合
5. 融合卷积与残差输出：`return x + fusion_conv(concat(...))`

---

### 8. 训练运行步骤（Training / Validation）

#### 8.1 只需要执行一条命令（推荐）
在工程根目录执行：

```bash
python train.py
```

你的 `train.py` 将：
- 创建 `runs/train/exp_<timestamp>` 保存目录；
- 加载 `new_moudule.yml`；
- 写入 `data_resolved.yaml`（绝对路径指向 `NEU-DET`）；
- 调用 `YOLO(config_file).train(...)` 进行训练；
- 训练结束复制：
  - `best.pt` -> `runs/train/exp_*/exported_models/best_model.pt`
  - `last.pt` -> `runs/train/exp_*/exported_models/last_model.pt`
- 运行最终验证，并导出：
  - `training_metrics_summary.txt`
  - `metrics_summary.csv`
  - `class_metrics.csv`

#### 8.2 训练超参数（来自 `train.py`）
关键参数如下（用于复现时保持一致）：
- `imgsz=640`
- `epochs=500`
- `batch=32`
- `close_mosaic=10`
- `workers=0`
- `device='0'`（没有 CUDA 时建议改成 `'cpu'` 或按你机器可用设置）
- `optimizer='AdamW'`
- `amp=False`
- `patience=500`

> 若你希望“完全可重复”（包括 batch 级采样、增强随机性等），建议在脚本中加入固定随机种子（当前 `train.py` 没显式设置 seed）。

---

### 9. 推理与可视化（Inference）

`train.py` 训练后会自动做一个“代表性图片检测流程”：
- 从工程根目录的 `representative_defect_images/` 读取多种图片格式（jpg/jpeg/png/bmp/tiff）
- 用训练出的 `best.pt` 做推理（`conf=0.25`）
- 将结果保存到：
  - `runs/train/exp_*/representative_detection_results/`
  - `runs/train/exp_*/improved_detection_results/`

如果你希望手动推理，可以复用同一逻辑：
```python
from ultralytics import YOLO
model = YOLO("runs/train/exp_*/train/weights/best.pt")
results = model("path/to/image.jpg", conf=0.25)
results[0].save("output.jpg")
```

---

### 10. 复现实验的“记录清单”（建议写进论文补充材料）

为满足透明度与可重复性，建议你在最终发布时至少提供：
- `new_moudule.yml` 的完整版本（或 GitHub commit 哈希）
- 训练脚本 `train.py` 的完整版本（或 commit 哈希）
- 训练硬件信息（GPU 型号/显存、CPU、内存）
- 软件版本（Python、PyTorch、CUDA、Ultralytics 版本或仓库 commit）
- 完整的训练超参（见第 8 节）
- 数据集划分策略（NEU-DET 的 train/val 文件是否完全一致）
- 评估配置（默认 Ultralytics val 设置与 imgsz 一致性）

---

## 附：你需要我进一步补全的内容（你给链接即可）

如果你希望我把这份说明文件“完全满足投稿要求（不用再手动改占位符）”，你只需要提供：
1. 代码仓库 GitHub 永久链接（commit/tag）或 Zenodo 代码 DOI
2. 数据集 Zenodo DOI（或说明数据是否公开、以及如何获取）
3. 你的手稿永久链接（arXiv/期刊 DOI）

我就可以把本文档中的 `REPLACE_WITH_*` 字段替换为真实值，并额外给出“论文摘要可直接粘贴”的资源链接段落版本。

