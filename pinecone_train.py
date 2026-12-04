# -*- coding: utf-8 -*-
"""
pinecone_train.py
================================================================================
IAI 项目 05 - 第一部分 1.2

⚠️ 注意：本文件必须是 .py，不是 .ipynb。

题目要求逐条对应：
    [1] 用 80% 的 MNIST 数据创建 Pinecone 的索引
    [2] 用 20% 的数据测试当 k=11 时的准确率
    [3] 最终用 logging 打印：
        - 成功创建索引，并上传了 N 条数据
        - 当 k=11 时，使用 Pinecone 的准确率
    [4] 上传数据和测试准确率时都要有进度条（tqdm）
    [5] logging 打印的信息需要有日期（见下面的 datefmt）

运行方式：
    Windows PowerShell :  $env:PINECONE_API_KEY="你的key"; python pinecone_train.py
    Linux / macOS      :  export PINECONE_API_KEY="你的key"; python pinecone_train.py

可选环境变量：
    PINECONE_INDEX_NAME  索引名，默认 mnist-index
    N_TOTAL              使用的 MNIST 样本总数，默认 8000
                         80% 建库 = 6400 条，20% 测试 = 1600 条
    N_TEST               测试集只取前 N 条，默认 0 表示全部使用

关于规模：MNIST 全量是 70000 条，但 Pinecone 免费档的单次查询要 ~0.4 秒，
20% 就是 14000 次查询，光测试就要一个半小时。所以默认取 8000 条子集，
严格保持 80/20 的划分比例，一次完整运行约 15 分钟。
想跑全量就设 N_TOTAL=70000（需要耐心）。
================================================================================
"""

import os
import sys
import time
import logging
from collections import Counter

import numpy as np
from tqdm import tqdm
from pinecone import Pinecone, ServerlessSpec

from mnist_loader import load_mnist
from pc_utils import index_names, is_ready

# ------------------------------------------------------------------ 日志配置
# datefmt 保证每一条日志前面都带完整日期时间，满足"打印信息需要有日期"的要求
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("pinecone_train")
# 压掉 Pinecone SDK 自己的 INFO 噪音，保证日志里只有我们关心的内容
logging.getLogger("pinecone").setLevel(logging.WARNING)
logging.getLogger("pinecone_plugins").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)   # httpx 会打印每个 HTTP 请求，同样压掉

# ------------------------------------------------------------------ 全局参数
API_KEY    = os.getenv("PINECONE_API_KEY", "").strip()
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "mnist-index")
N_TOTAL    = int(os.getenv("N_TOTAL", "8000"))    # 默认 8000 条（80%=6400 建库，20%=1600 测试）
N_TEST     = int(os.getenv("N_TEST", "0"))        # 0 表示测试集也全用（20%）

DIMENSION  = 784
METRIC     = "euclidean"
K          = 11            # 题目指定的 k
TRAIN_RATIO = 0.8
SEED       = 42
BATCH_SIZE = 200           # 单次 upsert 的条数，太大容易超过请求体积上限


# ================================================================== 工具函数
def get_client() -> Pinecone:
    """读取 API Key 并连接 Pinecone。"""
    if not API_KEY:
        log.error("没有找到环境变量 PINECONE_API_KEY。")
        log.error('请先设置，例如 PowerShell：$env:PINECONE_API_KEY="你的key"')
        sys.exit(1)
    return Pinecone(api_key=API_KEY)


def rebuild_index(pc: Pinecone, name: str) -> None:
    """删除同名索引后重新创建，保证每次运行都是干净的状态。"""
    existing = index_names(pc)

    if name in existing:
        log.info("索引 '%s' 已存在，正在删除 ...", name)
        pc.delete_index(name)
        # 删除是异步的，轮询等到真的没了再继续
        while name in index_names(pc):
            time.sleep(1)
        log.info("索引 '%s' 已成功删除。", name)

    log.info("正在创建新索引 '%s' ...", name)
    pc.create_index(
        name=name,
        dimension=DIMENSION,
        metric=METRIC,
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    while not is_ready(pc.describe_index(name)):
        time.sleep(2)
    log.info("索引 '%s' 创建成功。", name)


def load_mnist_subset(n_total: int):
    """加载 MNIST 并按 N_TOTAL 截取子集（固定随机种子，结果可复现）。"""
    log.info("正在加载 MNIST 数据集 ...")
    X, y = load_mnist()

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(X))
    X, y = X[order][:n_total], y[order][:n_total]
    log.info("MNIST 加载完成，本次使用 %d 条样本，每条 %d 维。", *X.shape)
    return X, y


def knn_predict(index, vector, k: int) -> float:
    """查询 k 个最近邻，用多数投票得到预测标签。"""
    res = index.query(vector=vector, top_k=k, include_metadata=True)
    labels = [m["metadata"]["label"] for m in res["matches"]]
    return Counter(labels).most_common(1)[0][0]


# ================================================================== 主流程
def main() -> None:
    t_start = time.time()

    # -------------------------------------------------- 1) 准备数据
    X, y = load_mnist_subset(N_TOTAL)
    n_train = int(len(X) * TRAIN_RATIO)
    X_train, y_train = X[:n_train], y[:n_train]
    X_test,  y_test  = X[n_train:], y[n_train:]
    if N_TEST > 0:                       # 快速验证时可以只测一小部分
        X_test, y_test = X_test[:N_TEST], y_test[:N_TEST]

    log.info("数据划分完成：训练集 %d 条（%.0f%%），测试集 %d 条（%.0f%%）。",
             len(X_train), TRAIN_RATIO * 100,
             len(X_test), (1 - TRAIN_RATIO) * 100)

    # -------------------------------------------------- 2) 建索引并上传
    pc = get_client()
    rebuild_index(pc, INDEX_NAME)
    index = pc.Index(INDEX_NAME)
    log.info("已成功连接到索引 '%s'。", INDEX_NAME)

    total_batches = (len(X_train) + BATCH_SIZE - 1) // BATCH_SIZE
    # 进度条：描述文字与参考打印信息保持一致
    pbar = tqdm(total=total_batches, desc="上传数据到Pinecone", unit="batch")
    for start in range(0, len(X_train), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(X_train))
        vectors = [
            (str(i), X_train[i].tolist(), {"label": float(y_train[i])})
            for i in range(start, end)
        ]
        index.upsert(vectors=vectors)
        pbar.update(1)
    pbar.close()

    log.info("成功创建索引，并上传了 %d 条数据 到 Pinecone。", len(X_train))

    # 服务端写入是最终一致的，等几秒再查，避免刚上传就查不到
    time.sleep(5)

    # -------------------------------------------------- 3) 测试准确率
    correct = 0
    # 进度条：描述文字与参考打印信息保持一致
    pbar = tqdm(total=len(X_test), desc=f"测试k={K}的准确率", unit="it")
    for i in range(len(X_test)):
        pred = knn_predict(index, X_test[i].tolist(), K)
        if pred == y_test[i]:
            correct += 1
        pbar.update(1)
    pbar.close()

    accuracy = correct / len(X_test)
    log.info("k=%d 时的准确率为: %.4f", K, accuracy)
    log.info("本次运行总耗时 %.1f 秒。", time.time() - t_start)


if __name__ == "__main__":
    main()
