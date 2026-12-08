import argparse
import torch
from torch.utils.data import DataLoader

from dataset import TrafficDataset, collate_traffic_batch
from main import build_scrfd_traffic_model
from chara.trainrotation import evaluate_detector


def main(args):
    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    print("Device:", device)

    dataset = TrafficDataset(
        annotation_file=args.annotations,
        image_root=args.image_root,
        image_size=args.size,
        augment=False,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_traffic_batch,
        num_workers=args.workers,
    )

    model = build_scrfd_traffic_model().to(device)

    checkpoint = torch.load(
        args.weights,
        map_location=device,
    )

    model.load_state_dict(checkpoint)

    metrics = evaluate_detector(
        model=model,
        loader=loader,
        device=device,
        num_classes=model.head.num_classes,
        score_threshold=args.score_threshold,
        nms_threshold=args.nms_threshold,
        max_detections=args.max_detections,
        max_images=args.max_images,
    )

    print("\n========================")
    print(f"mAP      : {metrics['map']:.4f}")
    print(f"mAP@0.50 : {metrics['map50']:.4f}")
    print("========================")

    for cls_id, cls_info in metrics["per_class_ap"].items():
        ap = cls_info["ap"]
        ap50 = cls_info["ap50"]

        print(
            f"Class {cls_id}: "
            f"AP={ap:.4f} "
            f"AP50={ap50:.4f} "
            f"GT={cls_info['num_gt']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--weights", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--image-root", required=True)

    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)

    parser.add_argument("--score-threshold", type=float, default=0.05)
    parser.add_argument("--nms-threshold", type=float, default=0.45)
    parser.add_argument("--max-detections", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=0)

    parser.add_argument("--device", default="")

    main(parser.parse_args())