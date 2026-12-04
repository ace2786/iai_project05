# -*- coding: utf-8 -*-
"""
pinecone_example.py
================================================================================
IAI 项目 05 - 第一部分 1.1

本文件的作用：督促大家把 Pinecone 服务注册好，并验证"整条链路"是通的。
它不做任何训练，只做四件事：

    1. 用 API Key 连接 Pinecone，创建（或复用）一个 784 维的索引
    2. 从 MNIST 里取一批带标签的样本，作为"底库"上传到云端
    3. 再取一条**没上传过**的样本当作查询向量，做一次 top-k 向量检索
    4. 打印每条命中的 id / distance / label，并用"多数投票"给出预测数字

运行方式：
    Windows PowerShell :  $env:PINECONE_API_KEY="你的key"; python pinecone_example.py
    Linux / macOS      :  export PINECONE_API_KEY="你的key"; python pinecone_example.py
================================================================================
"""

import os
import sys
import time
import logging
from collections import Counter

import numpy as np
from pinecone import Pinecone, ServerlessSpec

from mnist_loader import load_mnist
from pc_utils import field, index_names, is_ready

# ------------------------------------------------------------------ 日志配置
# 格式与项目要求的参考打印信息保持一致：日期时间 - 级别 - 内容
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("pinecone_example")
# Pinecone SDK 自己也会刷 INFO 日志（Upserting / Querying ...），会淹没我们自己的输出，
# 这里把它的级别压到 WARNING，只保留真正需要注意的信息
logging.getLogger("pinecone").setLevel(logging.WARNING)
logging.getLogger("pinecone_plugins").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)   # httpx 会打印每个 HTTP 请求，同样压掉

# ------------------------------------------------------------------ 全局参数
API_KEY    = os.getenv("PINECONE_API_KEY", "").strip()
# 与 pinecone_train.py 共用同一个索引名，避免免费套餐下占用多个索引配额
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "mnist-index")
DIMENSION  = 784          # MNIST 图片 28x28 展平后的维度
METRIC     = "euclidean"  # 欧氏距离，与 KNN 的"最近邻"语义一致
TOP_K      = 11           # 与正式训练脚本的 k 保持一致
N_BASE     = 2000         # 底库样本数（示例程序只验证链路，不需要全量）
SEED       = 42           # 固定随机种子，保证每次跑出来的结果可复现


# ================================================================== 工具函数
def get_client() -> Pinecone:
    """读取 API Key 并建立与 Pinecone 的连接。"""
    if not API_KEY:
        log.error("没有找到环境变量 PINECONE_API_KEY。")
        log.error('请先设置，例如 PowerShell：$env:PINECONE_API_KEY="你的key"')
        sys.exit(1)

    log.info("正在连接 Pinecone ...")
    pc = Pinecone(api_key=API_KEY)
    log.info("Pinecone 连接成功。")
    return pc


def ensure_index(pc: Pinecone, name: str) -> None:
    """确保索引存在；不存在就创建，维度或度量方式不对就重建。"""
    existing = index_names(pc)

    if name in existing:
        desc = pc.describe_index(name)
        same_dim = int(field(desc, "dimension", 0)) == DIMENSION
        same_metric = str(field(desc, "metric", "")).lower() == METRIC
        if same_dim and same_metric:
            log.info("索引 '%s' 已存在，直接复用。", name)
            return
        log.info("索引 '%s' 维度或度量方式不匹配，正在删除 ...", name)
        pc.delete_index(name)
        time.sleep(5)  # 等待云端释放资源

    log.info("正在创建新索引 '%s' ...", name)
    pc.create_index(
        name=name,
        dimension=DIMENSION,
        metric=METRIC,
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    # 轮询等待索引就绪
    while not is_ready(pc.describe_index(name)):
        log.info("等待索引 '%s' 就绪 ...", name)
        time.sleep(2)
    log.info("索引 '%s' 创建成功。", name)


def load_mnist_dataset():
    """加载 MNIST（优先读本地 idx 文件，见 mnist_loader.py）。"""
    log.info("正在加载 MNIST 数据集 ...")
    X, y = load_mnist()
    log.info("MNIST 加载完成，共 %d 条样本，每条 %d 维。", *X.shape)
    return X, y


# ================================================================== 主流程
def main() -> None:
    rng = np.random.default_rng(SEED)

    pc = get_client()
    ensure_index(pc, INDEX_NAME)
    index = pc.Index(INDEX_NAME)
    log.info("已成功连接到索引 '%s'。", INDEX_NAME)

    X, y = load_mnist_dataset()

    # 打乱后切一刀：前 N_BASE 条当底库，后面留一条当查询
    order = rng.permutation(len(X))
    X, y = X[order], y[order]

    base_X, base_y = X[:N_BASE], y[:N_BASE]
    query_X, query_y = X[N_BASE], y[N_BASE]  # 这条**没有**上传过

    # ------------------------------------------------ 1) 上传底库
    log.info("正在上传 %d 条样本到底库 ...", N_BASE)
    vectors = [
        (str(i), base_X[i].tolist(), {"label": float(base_y[i])})
        for i in range(N_BASE)
    ]
    # Pinecone 单次 upsert 建议不超过 100 条，这里分批写入
    batch = 100
    for start in range(0, len(vectors), batch):
        index.upsert(vectors=vectors[start:start + batch])
    log.info("底库上传完成，共 %d 条。", N_BASE)

    time.sleep(3)  # 服务端写入是最终一致的，稍等一下再查，避免查不到

    # ------------------------------------------------ 2) 检索
    log.info("正在检索最相似的 %d 个邻居 ...", TOP_K)
    res = index.query(
        vector=query_X.tolist(),
        top_k=TOP_K,
        include_metadata=True,
    )

    print("-" * 52, flush=True)
    labels = []
    for m in res["matches"]:
        label = m["metadata"]["label"]
        labels.append(label)
        # metric=euclidean 时，score 就是"平方欧氏距离"，越小越相似
        print(f"id: {m['id']}, distance: {m['score']:.1f}, label: {label}", flush=True)

    # ------------------------------------------------ 3) 多数投票
    predicted = Counter(labels).most_common(1)[0][0]
    print(f"Predicted digit: {predicted}", flush=True)
    print("-" * 52, flush=True)

    log.info("查询样本的真实标签为 %s，预测结果为 %s。", float(query_y), predicted)
    if predicted == float(query_y):
        log.info("预测正确。Pinecone 链路已完全打通，可以进入 1.2 的正式训练。")
    else:
        log.warning("预测错误。链路是通的，只是单条样本偶发错判，属正常现象。")


if __name__ == "__main__":
    main()
