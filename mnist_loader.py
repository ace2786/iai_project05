# -*- coding: utf-8 -*-
"""
mnist_loader.py
================================================================================
MNIST 读取工具（两个脚本共用）。

为什么不用 sklearn 的 fetch_openml？
    fetch_openml 要从 openml.org 下载一个 16MB 的 arff 包，国内网络经常只有
    几十 KB/s，一跑就是半小时。所以这里优先读取**官方 idx 格式的原始文件**，
    秒级加载，还能离线使用。

    如果本地没有 data/mnist 目录下的文件，会自动回退到 fetch_openml，
    保证在任何环境下都能跑起来。

数据来源：https://storage.googleapis.com/cvdf-datasets/mnist/
================================================================================
"""

import os
import gzip

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "mnist")

_FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x":  "t10k-images-idx3-ubyte.gz",
    "test_y":  "t10k-labels-idx1-ubyte.gz",
}


def _read_images(path: str) -> np.ndarray:
    """读取 idx3 格式的图片文件，返回 (N, 784) 的 uint8 数组。"""
    with gzip.open(path, "rb") as f:
        buf = f.read()
    n = int.from_bytes(buf[4:8], "big")
    rows = int.from_bytes(buf[8:12], "big")
    cols = int.from_bytes(buf[12:16], "big")
    data = np.frombuffer(buf, dtype=np.uint8, offset=16)
    return data.reshape(n, rows * cols)


def _read_labels(path: str) -> np.ndarray:
    """读取 idx1 格式的标签文件，返回 (N,) 的 uint8 数组。"""
    with gzip.open(path, "rb") as f:
        buf = f.read()
    n = int.from_bytes(buf[4:8], "big")
    return np.frombuffer(buf, dtype=np.uint8, offset=8)[:n]


def _local_ready() -> bool:
    return all(os.path.exists(os.path.join(DATA_DIR, name)) for name in _FILES.values())


def load_mnist():
    """
    返回 (X, y)：
        X : float32, 形状 (70000, 784)，像素值范围 0~255（未归一化，与题目示例一致）
        y : float32, 形状 (70000,)，取值 0.0~9.0
    """
    if _local_ready():
        X_train = _read_images(os.path.join(DATA_DIR, _FILES["train_x"]))
        y_train = _read_labels(os.path.join(DATA_DIR, _FILES["train_y"]))
        X_test  = _read_images(os.path.join(DATA_DIR, _FILES["test_x"]))
        y_test  = _read_labels(os.path.join(DATA_DIR, _FILES["test_y"]))

        X = np.vstack([X_train, X_test]).astype(np.float32)
        y = np.concatenate([y_train, y_test]).astype(np.float32)
        return X, y

    # ---- 本地没有文件时的回退方案 ----
    from sklearn.datasets import fetch_openml
    X, y = fetch_openml(
        "mnist_784", version=1, return_X_y=True, as_frame=False, parser="auto"
    )
    return X.astype(np.float32), y.astype(np.float32)
