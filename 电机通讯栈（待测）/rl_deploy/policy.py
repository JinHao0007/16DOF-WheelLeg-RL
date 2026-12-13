"""策略：把观测变成 16 维动作。可插拔。

三种实现：
  ZeroPolicy    全零动作（相当于"站在默认姿态"），用来验证链路
  RandomPolicy  小幅随机动作，用来验证动作→电机的方向和限幅
  OnnxPolicy    真策略，输入输出形状从契约校验，不符直接拒绝加载

设计要点：
  * 加载时就把输入名/形状记下来，运行期不再查询（省 50 Hz 里的时间）；
  * onnx 只负责 53/346 → 16 的纯函数，缩放与默认姿态由 control_loop 做
    （除非契约声明 action_scale_inside_graph=true）；
  * 推理异常/NaN 一律抛给调用方，由安全层决定降级，不在这里静默补零。
"""

from __future__ import annotations

import math
import random
from typing import List, Optional

from contract import Contract


class PolicyError(RuntimeError):
    pass


class Policy:
    name = "base"

    def act(self, obs: List[float]) -> List[float]:
        raise NotImplementedError

    def describe(self) -> str:
        return self.name


class ZeroPolicy(Policy):
    name = "zero"

    def act(self, obs: List[float]) -> List[float]:
        return [0.0] * 16


class RandomPolicy(Policy):
    """小幅随机：腿 ±0.1、轮 ±0.2 rad/s，用于验证方向与限幅。"""

    name = "random"

    def __init__(self, seed: int = 0, amplitude: float = 0.1) -> None:
        self._rng = random.Random(seed)
        self._amp = amplitude

    def act(self, obs: List[float]) -> List[float]:
        return [
            self._rng.uniform(-self._amp, self._amp) * (1.0 if i < 12 else 2.0)
            for i in range(16)
        ]


class OnnxPolicy(Policy):
    """ONNX 策略。需要 onnxruntime；没有就抛错（不静默降级）。"""

    name = "onnx"

    def __init__(self, path: str, contract: Contract, providers: Optional[List[str]] = None) -> None:
        try:
            import onnxruntime as ort  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise PolicyError("需要 onnxruntime：pip install onnxruntime") from exc

        import onnxruntime as ort

        self.path = path
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            self._session = ort.InferenceSession(path, sess_options=opts, providers=providers)
        except Exception as exc:  # noqa: BLE001
            raise PolicyError("加载 ONNX 失败（%s）：%s" % (path, exc)) from exc
        self._input_name, self._input_shape = self._inspect(ort, contract)
        self._output_names = [o.name for o in self._session.get_outputs()]

    def _inspect(self, ort, contract: Contract):
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise PolicyError(
                "模型必须恰好 1 输入 1 输出，实际 %d/%d" % (len(inputs), len(outputs))
            )
        shape = list(inputs[0].shape)
        # 动态 batch 可以接受 [None, N] 或 ["batch", N]
        dim = shape[-1]
        if not isinstance(dim, int):
            raise PolicyError("输入最后一维必须是常数，实际 %r（请固定 obs 维度）" % (dim,))
        if dim != contract.obs_dim:
            raise PolicyError(
                "输入维度 %d != 契约 obs_dim %d（契约 %s）—— 先对齐契约再改这里"
                % (dim, contract.obs_dim, contract.version)
            )
        out_shape = list(outputs[0].shape)
        if isinstance(out_shape[-1], int) and out_shape[-1] != contract.action_dim:
            raise PolicyError(
                "输出维度 %r != 动作维度 %d" % (out_shape[-1], contract.action_dim)
            )
        return inputs[0].name, shape

    def act(self, obs: List[float]) -> List[float]:
        import numpy as np

        data = np.asarray([obs], dtype=np.float32)
        out = self._session.run(self._output_names, {self._input_name: data})[0]
        action = [float(x) for x in out.reshape(-1)]
        if len(action) != 16:
            raise PolicyError("模型输出 %d 维，期望 16" % len(action))
        if any(math.isnan(x) or math.isinf(x) for x in action):
            raise PolicyError("模型输出含 NaN/Inf")
        return action

    def describe(self) -> str:
        return "onnx:%s input=%s%s" % (self.path, self._input_name, tuple(self._input_shape))


def load_policy(spec: str, contract: Contract) -> Policy:
    """spec: "zero" | "random" | "onnx:<path>" """
    spec = (spec or "zero").strip()
    if spec == "zero":
        return ZeroPolicy()
    if spec == "random":
        return RandomPolicy()
    if spec.startswith("onnx:"):
        return OnnxPolicy(spec[len("onnx:") :], contract)
    raise PolicyError("未知策略 %r（可选 zero / random / onnx:path）" % spec)
