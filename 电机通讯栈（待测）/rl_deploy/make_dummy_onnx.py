"""生成一个"假策略" ONNX：输入 [1,346] float32，输出 [1,16] float32。

用途：在真模型到位之前，把「onnx 加载 → 维度校验 → 推理 → 下发」这条链跑通。
它把输入压成一个标量再线性映射到 16 维，所以输出随观测变化（不是常数），
既能验证链路，又能看出动作是否真的进了电机。

    python make_dummy_onnx.py                       # 生成 dummy_346.onnx
    python make_dummy_onnx.py --obs-dim 53 --out dummy_53.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

try:  # Windows 控制台统一 UTF-8
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build(obs_dim: int, action_dim: int = 16, seed: int = 0) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((1, action_dim)) * 0.05).astype(np.float32)
    b = np.zeros((action_dim,), dtype=np.float32)

    nodes = [
        helper.make_node("ReduceMean", ["obs"], ["mean"], axes=[1], keepdims=1),
        helper.make_node("MatMul", ["mean", "W"], ["mm"]),
        helper.make_node("Add", ["mm", "B"], ["action"]),
    ]
    graph = helper.make_graph(
        nodes,
        "dummy_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_dim])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, action_dim])],
        [
            numpy_helper.from_array(w, "W"),
            numpy_helper.from_array(b, "B"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-dim", type=int, default=346)
    ap.add_argument("--action-dim", type=int, default=16)
    ap.add_argument("--out", default="dummy_346.onnx")
    args = ap.parse_args()

    model = build(args.obs_dim, args.action_dim)
    onnx.save(model, args.out)
    raw = open(args.out, "rb").read()
    print(
        "已生成 %s  obs=[1,%d] -> action=[1,%d]  %d 字节  sha256=%s"
        % (
            os.path.abspath(args.out),
            args.obs_dim,
            args.action_dim,
            len(raw),
            hashlib.sha256(raw).hexdigest()[:16],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
