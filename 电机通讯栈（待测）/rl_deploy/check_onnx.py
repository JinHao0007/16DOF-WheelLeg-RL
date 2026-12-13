"""体检一个 ONNX：它到底吃什么、吐什么、里面有没有藏归一化和缩放。

拿到队友给的 .onnx 时，第一件事不是跑它，而是看这四件事：
  1. 输入维度 N 是否等于契约 obs_dim（不等就是 53/346 之争，先对齐再谈）
  2. 输出维度是否 16
  3. 图里有没有 Sub+Div（归一化固化）或 Mul（动作缩放固化）
  4. 用随机输入跑一次，看输出量级与是否 NaN

用法：
    python check_onnx.py model.onnx
    python check_onnx.py model.onnx --contract policy_contract.json
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:  # Windows 控制台统一 UTF-8
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

import numpy as np
import onnx
import onnxruntime as ort

from contract import Contract, default_contract_path


def dtype_name(elem: int) -> str:
    return {1: "float32", 2: "uint8", 3: "int8", 6: "int32", 7: "int64", 10: "float16"}.get(
        elem, "type%d" % elem
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--contract", default=default_contract_path())
    ap.add_argument("--runs", type=int, default=1)
    args = ap.parse_args(argv)

    path = args.model
    if not os.path.isfile(path):
        print("[错误] 文件不存在: %s" % path)
        return 2

    raw = open(path, "rb").read()
    print("[文件] %s (%d 字节) sha256=%s" % (os.path.abspath(path), len(raw), hashlib.sha256(raw).hexdigest()))

    model = onnx.load(path)
    opsets = {o.domain or "ai.onnx": o.version for o in model.opset_import}
    print("[模型] ir_version=%d opset=%s producer=%s" % (model.ir_version, opsets, model.producer_name or "-"))

    g = model.graph
    print("[输入]")
    for vi in g.input:
        dims = [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?") for d in vi.type.tensor_type.shape.dim]
        print("   %-12s %-8s %s" % (vi.name, dtype_name(vi.type.tensor_type.elem_type), dims))
    print("[输出]")
    for vi in g.output:
        dims = [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?") for d in vi.type.tensor_type.shape.dim]
        print("   %-12s %-8s %s" % (vi.name, dtype_name(vi.type.tensor_type.elem_type), dims))

    ops = [n.op_type for n in g.node]
    uniq = sorted(set(ops))
    print("[算子] %d 个节点，%d 种：%s" % (len(ops), len(uniq), ", ".join(uniq)))
    print("[常量] 权重张量 %d 个，合计 %d 参数" % (len(g.initializer), sum(int(np.prod(t.dims)) for t in g.initializer)))

    has_norm = ("Sub" in uniq) and ("Div" in uniq)
    has_mul = "Mul" in uniq
    print("[归一化固化] %s（Sub+Div %s）" % ("是" if has_norm else "否", "齐全" if has_norm else "不全"))
    print("[缩放乘法]   %s（含 Mul：可能是 action_scale，也可能是网络内部）" % ("有" if has_mul else "无"))

    # ---- 与契约对照
    try:
        contract = Contract.load(args.contract)
        dims = g.input[0].type.tensor_type.shape.dim
        in_dim = dims[-1].dim_value if dims and dims[-1].HasField("dim_value") else None
        out_dims = g.output[0].type.tensor_type.shape.dim
        out_dim = out_dims[-1].dim_value if out_dims and out_dims[-1].HasField("dim_value") else None
        ok_in = in_dim == contract.obs_dim
        ok_out = out_dim == contract.action_dim
        print("[契约] %s | 期望输入 %d 实际 %s -> %s | 期望输出 %d 实际 %s -> %s"
              % (contract.version, contract.obs_dim, in_dim, "OK" if ok_in else "不符",
                 contract.action_dim, out_dim, "OK" if ok_out else "不符"))
    except Exception as exc:  # noqa: BLE001
        print("[契约] 跳过对照：%s" % exc)
        in_dim = None

    # ---- 实跑
    if in_dim:
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        rng = np.random.default_rng(0)
        obs = (rng.standard_normal((1, in_dim)).astype(np.float32) * 0.3)
        for k in range(args.runs):
            out = sess.run(None, {name: obs})[0].reshape(-1)
            n = out.shape[0]
            nan = bool(np.isnan(out).any())
            print("[试跑] 第 %d 次 输出 %d 维 max|a|=%.3f 均值=%+.3f NaN=%s"
                  % (k + 1, n, float(np.abs(out).max()), float(out.mean()), nan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
