# 项目描述
本项目使用FAISS库实现了基于K近邻的图像分类器。该分类器可以使用CPU或GPU进行训练，并支持两种特征提取方法：flat和vgg。用户可以选择使用sklearn或faiss库实现K近邻算法。

# 功能
本项目实现了以下功能：
- 使用FAISS库实现基于K近邻的图像分类器
- 支持使用CPU或GPU进行训练
- 支持两种特征提取方法：flat和vgg
- 支持使用sklearn或faiss库实现K近邻算法

# 依赖
本项目依赖以下库：
- numpy
- faiss
- sklearn
- argparse
- logging
- tqdm
- cv2
- os
- imutils
- pickle
- tensorflow

# 使用
1. 安装依赖库
2. 运行训练脚本
```bash
python train.py -m [cpu|gpu] -f [flat|vgg] -l [sklearn|faiss]
```
其中：
   - `-m`：选择训练模式，可选值为cpu或gpu
   - `-f`：选择特征提取方法，可选值为flat或vgg
   - `-l`：选择使用的库，可选值为sklearn或faiss

3. 查看训练结果
- 训练完成后，程序会输出最佳的k值和相应的准确率。

# 注意
- 本项目使用Python 3.8及以上版本进行开发和测试。
- 本项目使用FAISS库进行高效的相似度搜索和稠密向量的聚类。
- 本项目使用sklearn库中的K近邻分类器作为对比实验。
- 本项目使用VGG16模型进行图像特征提取。
- 本项目使用logging库记录日志。
- 本项目使用tqdm库在循环中添加进度条。

## 个人信息
- 学号: 【请填写学号】
- 年级: 【请填写年级】
- 专业: 智能科学与技术
- 班级: 【请填写班级】
- 姓名: 【请填写姓名】

## 本次完成的代码（对应题目 2.2.2 ~ 2.2.5）

| 文件 | 补充的内容 |
| :--- | :--- |
| `FaissKNeighbors.py` | `fit()`：用 `faiss.IndexFlatL2` 建索引，若传入 GPU 资源则用 `index_cpu_to_gpu` 搬到显存；保存标签 `self.y`<br>`score()`：调用 `predict()` 后与真实标签比对，返回准确率 |
| `util.py` | `get_size()`：返回文件 MB 大小<br>`createXY()`：① 有 pickle 缓存则直接读取并**提前 return**；② `flat` 模式用 `cv2` 灰度读取并缩放到 32×32；③ 从路径解析 cat/dog 标签并转成 0/1；④ 批次展平成 `(batch, 1024)`；⑤ 处理完用 pickle 保存 |
| `train.py` | `k_values` 由 `range(1, 6)` 扩展为 `range(1, 300)`，与参考运行结果的 299 次迭代一致 |

## 四组实验对照（详见提交的简答题）

| 编号 | 命令 | 特征 | 库 | 特征维度 | 找 k 耗时 | 最佳 k | 准确率 |
| :--: | :--- | :--- | :--- | :--: | :--: | :--: | :--: |
| 1 | `-m cpu -f flat -l sklearn` | FLAT | sklearn | 1024 | 02:04 | 173 | 0.5944 |
| 2 | `-m cpu -f flat -l faiss` | FLAT | faiss | 1024 | 01:36 | 173 | 0.59456 |
| 3 | `-m gpu -f flat -l faiss` | FLAT | faiss | 1024 | 01:05 | 173 | 0.5944 |
| 4 | `-m gpu -f vgg -l faiss` | VGG16 | faiss | 512 | 00:40 | 19 | 0.984 |

**结论**：1/2/3 精度完全等价，差异只在速度（换库、换硬件只影响快慢）；
换成 VGG16 深层特征后精度从 0.594 跃升到 0.984 —— 特征决定上限。