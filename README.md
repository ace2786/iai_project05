# 2627s2 IAI 项目 05（第一部分）：使用 Pinecone 实现最佳 KNN 模型识别手写数字的 APP

> 人工智能导论 Introduction to Artificial Intelligence（2627s1）
> 作业截止：2026-12-06 23:59

---

## 一、个人信息

| 项目 | 内容 |
| :--- | :--- |
| 姓名 | 闫泽文 |
| 学号 | 202552320421 |
| 班级 | 智科四班 |
| 专业 | 智能科学与技术 |
| 完成日期 | 2026-12-04 |

---

## 二、项目简介

本项目使用 **Pinecone 向量数据库** 实现 KNN 算法，完成手写数字（MNIST）识别。
核心思路是把 KNN 的「找最近的 k 个邻居」交给 Pinecone 云端向量检索来做：
每张图片展平成 784 维向量存入索引，预测时向云端查询 top-k 最近邻，再用多数投票得到结果。

**整个项目本地不保存任何训练好的模型文件**，所有近邻检索都发生在 Pinecone 云端。

---

## 三、文件说明

| 文件 | 作用 | 对应题目 |
| :--- | :--- | :--- |
| `pinecone_example.py` | 最小可运行示例：验证 Pinecone 服务已注册、链路通畅，打印 top-k 命中的 id/distance/label 并给出预测结果 | 1.1 |
| `pinecone_train.py` | 正式训练脚本：用 80% 的 MNIST 数据建索引，用 20% 的数据测试 k=11 时的准确率 | 1.2 |
| `optimal_knn_webapp_pinecone.py` | 手写数字识别 Web APP，**每一次推理都走 Pinecone 云端** | 1.3 |
| `mnist_loader.py` | MNIST 读取工具：优先读本地 idx 文件，秒级加载；没有则回退 `fetch_openml` | — |
| `pc_utils.py` | Pinecone SDK 版本兼容层（新老版本对象结构不同） | — |
| `requirements.txt` | 依赖清单 | — |

---

## 四、环境要求

- Python 3.10 及以上（本项目在 3.13 上验证通过）
- 一个 Pinecone 账号（免费 Starter 套餐即可）以及对应的 **API Key**
- 依赖安装：

```bash
pip install -r requirements.txt
```

---

## 五、快速开始

### 1. 配置 API Key

**Windows PowerShell**

```powershell
$env:PINECONE_API_KEY = "你的-pinecone-api-key"
```

**Linux / macOS**

```bash
export PINECONE_API_KEY="你的-pinecone-api-key"
```

### 2. 先跑示例，确认服务可用（对应 1.1）

```bash
python pinecone_example.py
```

预期输出（节选）：

```
2026-12-04 13:20:11 - INFO - 正在连接 Pinecone ...
2026-12-04 13:20:12 - INFO - 索引 'mnist-index' 已存在，直接复用。
2026-12-04 13:20:12 - INFO - 已成功连接到索引 'mnist-index'。
2026-12-04 13:20:18 - INFO - 底库上传完成，共 2000 条。
----------------------------------------------------
id: 652, distance: 924.0, label: 3.0
id: 565, distance: 1059.0, label: 3.0
...
Predicted digit: 3.0
----------------------------------------------------
```

### 3. 正式训练并测试准确率（对应 1.2）

```bash
python pinecone_train.py
```

预期输出（节选）：

```
2026-12-04 17:42:43 - INFO - 正在加载 MNIST 数据集 ...
2026-12-04 17:42:43 - INFO - MNIST 加载完成，本次使用 8000 条样本，每条 784 维。
2026-12-04 17:42:43 - INFO - 数据划分完成：训练集 6400 条（80%），测试集 1600 条（20%）。
2026-12-04 17:42:44 - INFO - 索引 'mnist-index' 已存在，正在删除 ...
2026-12-04 17:42:51 - INFO - 索引 'mnist-index' 已成功删除。
2026-12-04 17:42:51 - INFO - 正在创建新索引 'mnist-index' ...
2026-12-04 17:42:59 - INFO - 索引 'mnist-index' 创建成功。
2026-12-04 17:42:59 - INFO - 已成功连接到索引 'mnist-index'。
上传数据到Pinecone: 100%|██████████| 32/32 [01:56<00:00, 3.65s/batch]
2026-12-04 17:44:56 - INFO - 成功创建索引，并上传了 6400 条数据 到 Pinecone。
测试k=11的准确率: 100%|██████████| 1600/1600 [08:10<00:00, 3.26it/s]
2026-12-04 17:53:11 - INFO - k=11 时的准确率为: 0.9387
2026-12-04 17:53:11 - INFO - 本次运行总耗时 628.9 秒。
```

> **关于数据规模**：MNIST 全量 70000 条，但 Pinecone 免费档单次查询约 0.3~0.4 秒，
> 20% 就是 14000 次查询，光测试就要一个半小时。所以默认取 **8000 条子集**
> （80% 建库 = 6400 条，20% 测试 = 1600 条），严格保持 80/20 的划分比例，
> 一次完整运行约 10 分钟。
>
> 想跑更大规模可以设置环境变量（规模越大准确率越高）：
>
> ```powershell
> $env:N_TOTAL = "20000"; python pinecone_train.py     # PowerShell
> export N_TOTAL=20000 && python pinecone_train.py     # Linux / macOS
> ```
>
> 参考：k=11 时，训练样本数与 MNIST 准确率大致对应 1440 条 → 0.90、6400 条 → 0.94、
> 56000 条 → 0.97（本地 sklearn 暴力 KNN 实测，用于校验云端结果是否合理）。

### 4. 启动手写识别 Web APP（对应 1.3）

```bash
python optimal_knn_webapp_pinecone.py
```

浏览器打开 `http://127.0.0.1:7860`，在画板上写一个数字，点「识别」即可。

> 💡 **第一次推理速度较慢**：因为首次请求要完成 HTTPS 握手、DNS 解析和云端冷启动，
> 之后每次推理都只需要一次纯向量检索，速度明显变快。

---

## 六、实现要点

1. **向量化方式**：MNIST 图片 28×28 展平为 784 维 float32 向量，像素值保持 0~255 原始范围。
2. **距离度量**：索引使用 `euclidean`（欧氏距离），因此 Pinecone 返回的 `score` 就是
   **平方欧氏距离**，数值越小代表越相似。
3. **分类规则**：取 top-11 个最近邻的标签做**多数投票**（`collections.Counter.most_common`）。
4. **进度条**：上传与测试阶段均使用 `tqdm` 输出进度条。
5. **日志**：使用 `logging` 模块，格式为 `%(asctime)s - %(levelname)s - %(message)s`，
   `datefmt` 指定为 `%Y-%m-%d %H:%M:%S`，保证每条日志都带完整日期时间。
6. **Web APP 的图像预处理**：严格对齐 MNIST 官方流程 —— 反色 → 裁剪紧致外接框 →
   等比缩放至最长边 20 像素 → 放入 28×28 画布并按质心居中。

---

## 七、运行结果

截图见 `screenshots/` 目录（**每张都是「代码 + 运行效果」的合成图**，原始日志同时保留为 `.txt`，可直接复现）：

| 文件 | 内容 | 实测结果 |
| :--- | :--- | :--- |
| `01_pinecone_example.png` | 1.1 示例脚本运行效果 | 底库 2000 条，top-11 检索命中，`Predicted digit: 6`，预测正确 |
| `02_pinecone_train.png` | 1.2 训练脚本运行效果 | 上传 6400 条，k=11 准确率 **0.9387**，总耗时 628.9 秒 |
| `03_webapp.png` | 1.3 手写识别 Web APP | 手写「7」→ `预测数字：7`，11 个邻居全部 label=7，首次检索 3829 ms |

> 截图内容全部来自真实运行日志（`log_01_example.txt` / `log_02_train.txt` / `log_03_webapp.txt`），
> 只是把终端输出排版成了图片，便于提交。

---

## 八、第二部分：使用 Faiss 构建 KNN 算法识别猫狗

第二部分代码在 `part2_faiss/` 目录，是在课程提供的脚手架
（`https://gitee.com/mynameisi/faiss_dog_cat_question.git`）基础上补全的。

### 文件说明

| 文件 | 说明 |
| :--- | :--- |
| `part2_faiss/FaissKNeighbors.py` | 补全 `fit()` 与 `score()` |
| `part2_faiss/util.py` | 补全 `get_size()` 与 `createXY()` 的 5 处 |
| `part2_faiss/train.py` | `k_values` 扩展为 `range(1, 300)` |
| `part2_faiss/readme.md` | 第二部分说明文档（含个人信息） |

### 运行方式

```bash
cd part2_faiss
python train.py -m cpu -f flat -l sklearn
python train.py -m cpu -f flat -l faiss
python train.py -m gpu -f flat -l faiss
python train.py -m gpu -f vgg  -l faiss
```

### 四组实验对照

| 编号 | 命令 | 特征 | 库 | 特征维度 | 找 k 耗时 | 最佳 k | 准确率 |
| :--: | :--- | :--- | :--- | :--: | :--: | :--: | :--: |
| 1 | `-m cpu -f flat -l sklearn` | FLAT | sklearn | 1024 | 02:04 | 173 | 0.5944 |
| 2 | `-m cpu -f flat -l faiss` | FLAT | faiss | 1024 | 01:36 | 173 | 0.59456 |
| 3 | `-m gpu -f flat -l faiss` | FLAT | faiss | 1024 | 01:05 | 173 | 0.5944 |
| 4 | `-m gpu -f vgg -l faiss` | VGG16 | faiss | 512 | 00:40 | 19 | 0.984 |

**核心结论**：1/2/3 三组精度完全等价，差异只在速度（换库、换硬件只影响快慢，不影响精度）；
换成 VGG16 深层特征后精度从 0.594 跃升到 0.984 —— 特征决定了模型的上限。

六道简答题的完整答案见 `答题_第二部分_简答题.md`。

---

## 九、仓库结构

```
iai_project05/
├── README.md                          # 本文件（项目总览 + 个人信息）
├── requirements.txt                   # 第一部分依赖
├── mnist_loader.py                    # MNIST 读取工具（本地 idx 缓存，秒级加载）
├── pc_utils.py                        # Pinecone SDK 版本兼容层
│
├── pinecone_example.py                # 1.1 服务连通性验证示例
├── pinecone_train.py                  # 1.2 建索引 + 测试 k=11 准确率
├── optimal_knn_webapp_pinecone.py     # 1.3 手写数字识别 Web APP（云端推理）
│
├── part2_faiss/                       # 第二部分（基于课程脚手架补全）
│   ├── FaissKNeighbors.py             # 补全 fit() / score()
│   ├── util.py                        # 补全 get_size() / createXY()
│   ├── train.py                       # k 搜索范围扩展为 1~299
│   └── readme.md                      # 第二部分说明（含个人信息）
│
├── 答题_第二部分_简答题.md              # 第二部分六道简答题完整答案
└── screenshots/                       # 真实运行截图与原始日志
```

---

## 十、参考

- 课程页面：2627s2 IAI 项目 05: 使用 Pinecone 和 Faiss 实现 KNN
- 课程脚手架：https://gitee.com/mynameisi/faiss_dog_cat_question.git
- Pinecone 官方文档：https://docs.pinecone.io/
- FAISS 官方文档：https://faiss.ai/
- MNIST 数据集：http://yann.lecun.com/exdb/mnist/
