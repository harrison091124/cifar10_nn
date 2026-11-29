"""从 cifar10_nn.Net 和训练权重直接导出 Core ML ML Program。

安装依赖：
    python -m pip install torch coremltools numpy
运行（先在 Notebook 中保存 net.state_dict()）：
    python onnx2mlpackage.py --weights ./cifar_net.pth

输入为已按训练方式归一化的 NCHW float32 张量，形状为 (batch, 3, 32, 32)。
默认输出：cifar_onnx/cifar_net.mlpackage（要求 iOS 15 / macOS 12 或更新）。
"""

import argparse
from pathlib import Path


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", "--input", dest="weights", type=Path,
                        default=base / "cifar_net.pth",
                        help="Net 的 state_dict 权重文件（--input 为兼容别名）")
    parser.add_argument("--output", type=Path,
                        default=base / "cifar_onnx/cifar_net.mlpackage",
                        help="输出 .mlpackage 路径")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="固定 batch 大小，默认 1")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size 必须为正整数")
    source = args.weights.resolve()
    output = args.output.resolve()
    if not source.is_file():
        parser.error(f"找不到权重文件：{source}；请先保存 net.state_dict()，"
                     "或通过 --weights 指定路径")
    if output.suffix != ".mlpackage":
        parser.error("输出路径必须以 .mlpackage 结尾")
    if output.exists():
        parser.error(f"输出已存在，请指定其他 --output：{output}")

    try:
        import coremltools as ct
        import numpy as np
        import torch
        from cifar10_nn import Net
    except ImportError as exc:
        parser.exit(1, f"缺少依赖：{exc}\n请运行：python -m pip install "
                    "torch coremltools numpy\n")

    model = Net().cpu()
    state_dict = torch.load(source, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    shape = (args.batch_size, 3, 32, 32)
    torch.manual_seed(0)
    example = torch.randn(*shape, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
        torch.testing.assert_close(traced(example), model(example))

    coreml_model = ct.convert(
        traced,
        source="pytorch",
        inputs=[ct.TensorType(name="input", shape=shape, dtype=np.float32)],
        outputs=[ct.TensorType(name="output")],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS15,
        compute_precision=ct.precision.FLOAT32,
        skip_model_load=True,
    )
    coreml_model.short_description = "CIFAR-10 model converted from PyTorch Net"
    output.parent.mkdir(parents=True, exist_ok=True)
    coreml_model.save(str(output))
    print(f"转换完成：{output}")
    print(f"权重：{source}")
    print(f"输入：input，形状：{shape}，类型：float32")
    print("请使用与训练时一致的图像归一化；output 为 10 类原始 logits。")


if __name__ == "__main__":
    main()
