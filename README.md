# 2627s2 IAI 项目 05（第一部分）：使用 Pinecone 实现最佳 KNN 模型识别手写数字的 APP

> 人工智能导论 Introduction to Artificial Intelligence（2627s1）
> 作业截止：2026-12-06 23:59

---

## 一、个人信息

| 项目 | 内容 |
| :--- | :--- |
| 姓名 | **【请填写姓名】** |
| 学号 | **【请填写学号】** |
| 班级 | **【请填写班级】** |
| 专业 | **【请填写专业】** |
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
2026-12-04 13:22:03,104 - INFO - 索引 'mnist-index' 已存在，正在删除 ...
2026-12-04 13:22:13,158 - INFO - 索引 'mnist-index' 已成功删除。
2026-12-04 13:22:13,159 - INFO - 正在创建新索引 'mnist-index' ...
2026-12-04 13:22:23,144 - INFO - 索引 'mnist-index' 创建成功。
2026-12-04 13:22:23,634 - INFO - 已成功连接到索引 'mnist-index'。
上传数据到Pinecone: 100%|██████████████████| 280/280 [02:10<00:00, 2.15batch/s]
2026-12-04 13:24:35,275 - INFO - 成功创建索引，并上传了 56000 条数据 到 Pinecone。
测试k=11的准确率: 100%|██████████████████| 14000/14000 [58:12<00:00, 4.01it/s]
2026-12-04 14:22:47,410 - INFO - k=11 时的准确率为: 0.9715
```

> **关于运行时间**：默认使用完整 MNIST（70000 条），80% 建库 = 56000 条，
> 20% 测试 = 14000 条。瓶颈在 14000 次云端逐条查询，全量跑一次约需 40~60 分钟。
>
> 如果只是想快速验证效果，可以只测一小部分：
>
> ```powershell
> $env:N_TEST = "500"; python pinecone_train.py     # PowerShell
> export N_TEST=500 && python pinecone_train.py     # Linux / macOS
> ```
>
> 也可以缩小整个数据集：`$env:N_TOTAL = "5000"`。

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

截图见 `screenshots/` 目录：

| 文件 | 内容 |
| :--- | :--- |
| `01_pinecone_example.png` | 1.1 示例脚本运行效果 |
| `02_pinecone_train.png` | 1.2 训练脚本运行效果（含进度条与准确率） |
| `03_webapp.png` | 1.3 手写识别 Web APP 运行效果 |

---

## 八、参考

- 课程页面：2627s2 IAI 项目 05: 使用 Pinecone 和 Faiss 实现 KNN
- Pinecone 官方文档：https://docs.pinecone.io/
- MNIST 数据集：http://yann.lecun.com/exdb/mnist/

---

## 九、第二部分：使用 Faiss 构建 KNN 算法识别猫狗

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
