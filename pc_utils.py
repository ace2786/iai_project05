# -*- coding: utf-8 -*-
"""
pc_utils.py
================================================================================
Pinecone SDK 兼容层。

不同版本的 pinecone SDK 返回的对象结构不一样：
    - 老版本（v2/v3）：list_indexes() 返回 list[dict]，用 idx["name"] 取值
    - 新版本（v5+ / v10）：返回 pydantic 对象，用 idx.name 取值

这里统一成一个 field() 函数，两种写法都能兼容，避免因为 SDK 版本不同直接崩掉。
================================================================================
"""


def field(obj, name, default=None):
    """从对象里取字段：优先按属性取，取不到再按字典取。"""
    if obj is None:
        return default
    if hasattr(obj, name):
        return getattr(obj, name)
    try:
        return obj[name]
    except Exception:
        return default


def index_names(pc):
    """返回当前项目下所有索引的名称列表。"""
    return [field(idx, "name") for idx in pc.list_indexes()]


def is_ready(desc):
    """判断索引是否已经就绪。"""
    status = field(desc, "status")
    return bool(field(status, "ready", False))
