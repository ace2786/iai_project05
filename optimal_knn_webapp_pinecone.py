# -*- coding: utf-8 -*-
"""
optimal_knn_webapp_pinecone.py
================================================================================
IAI 项目 05 - 第一部分 1.3

题目要求：
    修改 IPR 项目 2「使用最佳 KNN 模型识别手写数字的 APP」里的
    optimal_knn_webapp.py，使其能够实现**每一次推理都是用 Pinecone 云进行**。

    💡 从视频可以看出，第一次推理速度较慢。
       —— 因为第一次要建立 HTTPS 连接 + 云端冷启动，后面就快了。

本文件的做法：
    把原本"本地加载 .pkl 模型在内存里算"的推理，改成"每次点击识别都把
    图片编码成 784 维向量、调用 Pinecone 的 query 接口做 k 近邻检索"。
    本地不保存任何训练好的模型，全部依赖云端索引。

运行方式：
    Windows PowerShell :  $env:PINECONE_API_KEY="你的key"; python optimal_knn_webapp_pinecone.py
    Linux / macOS      :  export PINECONE_API_KEY="你的key"; python optimal_knn_webapp_pinecone.py

    浏览器打开终端里打印的地址（默认 http://127.0.0.1:7860）即可手写作答。
================================================================================
"""

import os
import sys
import time
import logging
from collections import Counter

import numpy as np
import gradio as gr
from PIL import Image
from pinecone import Pinecone

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("webapp")

# ------------------------------------------------------------------ 配置
API_KEY    = os.getenv("PINECONE_API_KEY", "").strip()
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "mnist-index")
K          = 11

if not API_KEY:
    log.error("没有找到环境变量 PINECONE_API_KEY。")
    log.error('请先设置，例如 PowerShell：$env:PINECONE_API_KEY="你的key"')
    sys.exit(1)

# 延迟连接：第一次推理时才真正建立连接，这样启动界面不用等网络
_client = None


def get_index():
    """懒加载 Pinecone 索引句柄。"""
    global _client
    if _client is None:
        log.info("正在连接 Pinecone ...")
        _client = Pinecone(api_key=API_KEY)
        log.info("已连接到索引 '%s'，模型已就绪。", INDEX_NAME)
    return _client.Index(INDEX_NAME)


# ================================================================== 图像预处理
def to_gray_array(sketch, _depth=0):
    """
    把 Gradio 画板返回的对象统一转成 uint8 灰度数组。

    gradio 不同版本的 Sketchpad 返回值差别很大：
        旧版：直接返回 numpy 数组
        新版：返回 {"background":..., "layers":[...], "composite":{...}} 这样的嵌套字典，
              composite 里面还可能是另一层字典。
    所以这里做**递归解包**，一层层往下找真正的像素数组。
    """
    if sketch is None or _depth > 6:
        return None

    if isinstance(sketch, dict):
        # 优先取 composite（含所有图层叠加后的结果），其次是 image / background
        for key in ("composite", "image", "background"):
            if sketch.get(key) is not None:
                got = to_gray_array(sketch[key], _depth + 1)
                if got is not None:
                    return got
        # 兜底：按顺序试其它字段（例如 layers 列表）
        for v in sketch.values():
            got = to_gray_array(v, _depth + 1)
            if got is not None:
                return got
        return None

    if isinstance(sketch, (list, tuple)):
        for v in sketch:
            got = to_gray_array(v, _depth + 1)
            if got is not None:
                return got
        return None

    if isinstance(sketch, Image.Image):
        sketch = np.array(sketch.convert("L"))

    try:
        arr = np.asarray(sketch)
    except Exception:
        return None
    if arr.dtype == object or arr.ndim == 0 or arr.size == 0:
        return None
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=2)
    return arr.astype(np.uint8)


def preprocess(sketch) -> np.ndarray:
    """
    把画板上的涂鸦处理成 MNIST 风格的 784 维向量。

    与 MNIST 官方预处理保持一致的四步：
        1. 画板是"白底黑笔"，MNIST 是"黑底白字"，所以要反色
        2. 裁剪到笔画的紧致外接框
        3. 等比缩放，让最长边为 20 像素（保持长宽比）
        4. 放进 28x28 画布中央，再按"像素质心"对齐
    """
    arr = to_gray_array(sketch)
    if arr is None or arr.size == 0:
        raise gr.Error("画板是空的，请先写一个数字。")

    # 1) 反色：让笔画变成高亮（数值大）
    digit = 255 - arr

    # 2) 找到笔画的外接框（阈值取 30，滤掉画板边缘的杂点）
    ys, xs = np.where(digit > 30)
    if len(xs) == 0:
        raise gr.Error("没有检测到笔画，请写得大一点。")
    digit = digit[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # 3) 等比缩放到最长边 20 像素
    h, w = digit.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    digit = np.array(Image.fromarray(digit).resize((new_w, new_h), Image.LANCZOS))

    # 4) 居中放进 28x28 画布
    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = digit

    # 按质心做一次微调，让笔画重心落在画面中心（MNIST 的标准做法）
    total = canvas.sum()
    if total > 0:
        cy = (canvas.sum(axis=1) * np.arange(28)).sum() / total
        cx = (canvas.sum(axis=0) * np.arange(28)).sum() / total
        shift_y, shift_x = int(round(14 - cy)), int(round(14 - cx))
        canvas = np.roll(canvas, (shift_y, shift_x), axis=(0, 1))

    return canvas.reshape(-1)


# ================================================================== 推理
_first_call = True


def predict(sketch):
    """
    每次点击「识别」都会走这里 —— 也就是说每一次推理都是一次真实的云端请求。
    """
    global _first_call

    vec = preprocess(sketch)

    t0 = time.time()
    index = get_index()                       # 首次调用会建立连接（所以第一次慢）
    res = index.query(vector=vec.tolist(), top_k=K, include_metadata=True)
    cost = (time.time() - t0) * 1000  # 毫秒

    labels = [m["metadata"]["label"] for m in res["matches"]]
    if not labels:
        raise gr.Error("索引里没有数据，请先运行 pinecone_train.py 建库。")

    predicted = Counter(labels).most_common(1)[0][0]

    # 命中明细，方便对照调试
    lines = [
        f"{i + 1:>2}. id={m['id']:<6} distance={m['score']:>8.1f}  label={m['metadata']['label']}"
        for i, m in enumerate(res["matches"])
    ]

    note = ""
    if _first_call:
        note = "（首次推理要建立云端连接，所以偏慢，属正常现象）"
        _first_call = False
        log.info("首次推理耗时 %.0f ms%s", cost, note)

    detail = "\n".join(lines) + f"\n\n本次云端检索耗时：{cost:.0f} ms {note}"
    return f"预测数字：{int(predicted)}", detail


# ================================================================== 界面
with gr.Blocks(title="KNN 手写数字识别 · Pinecone 云端推理") as demo:
    gr.Markdown(
        "## ✍️ KNN 手写数字识别（Pinecone 云端）\n"
        "在左侧画板写一个 0~9 的数字，点「识别」。\n\n"
        f"每次识别都会把图片编码成 784 维向量，向 Pinecone 云端索引发起一次 "
        f"top-{K} 的 k 近邻检索，再用多数投票得出结果。**本地不保存任何模型**。"
    )
    with gr.Row():
        with gr.Column(scale=1):
            canvas = gr.Sketchpad(
                label="在这里写数字",
                type="numpy",
                image_mode="L",
                height=320,
            )
            with gr.Row():
                btn = gr.Button("识别", variant="primary")
                clr = gr.Button("清空")
        with gr.Column(scale=1):
            out_pred = gr.Textbox(label="预测结果", lines=1, interactive=False)
            out_detail = gr.Textbox(label="检索明细", lines=16, interactive=False)

    btn.click(predict, inputs=canvas, outputs=[out_pred, out_detail])
    clr.click(lambda: (None, "", ""), outputs=[canvas, out_pred, out_detail])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
