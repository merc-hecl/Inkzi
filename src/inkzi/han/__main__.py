import argparse
from pathlib import Path


def positive(raw):
    n = int(raw)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description="中文单字图像轨迹恢复")
    commands = parser.add_subparsers(dest="command", required=True)
    cache = commands.add_parser(
        "cache", help="从按作者划分的 CASIA POT Parquet 缓存图像和轨迹"
    )
    cache.add_argument(
        "--source", type=Path, required=True, help="Pot1.xTrain 和 Pot1.xTest 所在目录"
    )
    train = commands.add_parser("train", help="从头训练或从按需保存的快照继续训练")
    train.add_argument(
        "--resume",
        action="store_true",
        help="从输出目录 weights/resume.pt 继续，训练期间创建 save.request 可保存快照",
    )
    train.add_argument("--epochs", type=positive, default=3)
    train.add_argument("--batch-size", type=positive, default=128)
    train.add_argument("--micro-batch", type=positive, default=64)
    train.add_argument("--lr", type=float, default=0.0006)
    train.add_argument("--warmup", type=positive, default=600)
    evaluate = commands.add_parser(
        "evaluate", help="在留出作者上解码、评估并生成回放页面"
    )
    evaluate.add_argument("--split", choices=("val", "test"), required=True)
    evaluate.add_argument(
        "--per-writer", type=positive, help="每位作者随机抽样数，省略时使用全部样本"
    )
    evaluate.add_argument("--batch-size", type=positive, default=320)
    evaluate.add_argument(
        "--width",
        type=positive,
        choices=(1, 3, 5),
        default=3,
        help="输入图像最大池化核大小",
    )
    evaluate.add_argument(
        "--ocr-per-writer", type=positive, help="每位作者抽取的 Windows 手写识别样本数"
    )
    evaluate.add_argument("--no-viewer", action="store_true")
    recover = commands.add_parser(
        "recover", help="从一张单字图像恢复原图坐标系下的笔迹"
    )
    recover.add_argument("image", type=Path)
    recover.add_argument("--invert", action="store_true", help="深色背景、浅色笔迹")
    for cmd in (train, evaluate):
        cmd.add_argument("--cache", type=Path, required=True)
        cmd.add_argument("--seed", type=int, default=20261228)
    for cmd in (evaluate, recover):
        cmd.add_argument("--weights", type=Path, required=True)
        cmd.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    for cmd in (cache, train, evaluate, recover):
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "cache":
        from .cache import prepare

        prepare(args.source, args.out)
    elif args.command == "train":
        from .train import train_model

        train_model(args)
    elif args.command == "evaluate":
        from .evaluate import evaluate_model

        evaluate_model(args)
    else:
        from .inference import recover_image

        recover_image(args)


if __name__ == "__main__":
    main()
