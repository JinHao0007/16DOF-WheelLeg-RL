# 比赛部署策略（U-346-Load-v3 / 346 维）

> **重要**：本工作区已升级为 **`U-346-Load-v3`（346 维输入 / 16 维输出）**。
> 请将新训练并导出的 346 维策略放到本目录，并在 `src/sim2real_bringup/config/runtime.yaml` 中配置：
> - `policies/model_u346_rough.onnx`（以及 Jetson Nano 上生成的 `model_u346_rough_fp16.engine`）
> - `policies/model_u346_wall.onnx`（以及 `model_u346_wall_fp16.engine`）

下方保留的两个旧模型为学长原版 **53 维** 历史存档（仅作参考；346 维节点启动时会做严格形状校验，加载 53 维模型会主动报错拦截）：

| 用途 | 文件 | SHA-256 |
| --- | --- | --- |
| 旧版 53 维 Rough ONNX（存档） | `model_6800.onnx` | `3C994BDD3434AD15770A52AC0E8D229F502F00D6511CDD42C2E2C742301AEF13` |
| 旧版 53 维 Wall ONNX（存档） | `model_84.onnx` | `E3A447782DF6C6E11E66C3ACBE41697FF88EBF5E75DCAB65EFCF9A2EB1CA639F` |

TensorRT `.engine` 文件与 JetPack / TensorRT / GPU 版本强绑定，更换设备或更新 ONNX 后请重新生成并核对数值误差。
