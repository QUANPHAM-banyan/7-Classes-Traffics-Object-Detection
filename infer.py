import argparse
import os
import time
from typing import List, Sequence, Tuple

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

# Đảm bảo import hàm nms của torchvision cho quá trình hậu xử lý
try:
    from torchvision.ops import nms
except ImportError:
    raise ImportError("Vui lòng cài đặt torchvision để sử dụng toán tử nms (pip install torchvision).")

# ==============================================================================
# 1. ĐỊNH NGHĨA TOÀN BỘ CẤU TRÚC MÔ HÌNH (ĐỒNG NHẤT VỚI HUẤN LUYỆN)
# ==============================================================================

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, groups: int = 1):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.pool(x)
        scale = self.act(self.fc1(scale))
        scale = self.gate(self.fc2(scale))
        return x * scale


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, use_se: bool = True):
        super().__init__()
        self.use_residual = (stride == 1 and in_channels == out_channels)

        self.depthwise = ConvBNReLU(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
        )
        self.se = SqueezeExcite(in_channels) if use_se else nn.Identity()
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.depthwise(x)
        out = self.se(out)
        out = self.pointwise(out)
        if self.use_residual:
            out = out + x
        return out


class MobileNetV1(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU(3, 16, kernel_size=3, stride=2, padding=1),
            DepthwiseSeparableConv(16, 32, stride=1, use_se=False),
        )
        self.stage1 = nn.Sequential(
            DepthwiseSeparableConv(32, 64, stride=2),
            DepthwiseSeparableConv(64, 64, stride=1),
        )
        self.stage2 = nn.Sequential(
            DepthwiseSeparableConv(64, 128, stride=2),
            DepthwiseSeparableConv(128, 128, stride=1),
            DepthwiseSeparableConv(128, 128, stride=1),
        )
        self.stage3 = nn.Sequential(
            DepthwiseSeparableConv(128, 256, stride=2),
            DepthwiseSeparableConv(256, 256, stride=1),
            DepthwiseSeparableConv(256, 256, stride=1),
        )
        self.stage4 = nn.Sequential(
            DepthwiseSeparableConv(256, 384, stride=2),
            DepthwiseSeparableConv(384, 384, stride=1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        c0 = self.stage1(x)    # stride 4,  64 ch
        c1 = self.stage2(c0)   # stride 8,  128 ch
        c2 = self.stage3(c1)   # stride 16, 256 ch
        c3 = self.stage4(c2)   # stride 32, 384 ch
        return c0, c1, c2, c3


class LFPN(nn.Module):
    def __init__(self, in_channels_list: Sequence[int], out_channels: int) -> None:
        super().__init__()
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            for in_channels in in_channels_list
        ])
        self.fpn_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            for _ in in_channels_list
        ])

    def forward(self, inputs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        laterals = [conv(x) for conv, x in zip(self.lateral_convs, inputs)]
        for i in range(len(laterals) - 1, 0, -1):
            size = laterals[i - 1].shape[2:]
            laterals[i - 1] = laterals[i - 1] + F.interpolate(laterals[i], size=size, mode="nearest")
        outputs = [conv(x) for conv, x in zip(self.fpn_convs, laterals)]
        return outputs


class DetectionHead(nn.Module):
    def __init__(self, num_classes: int = 7, in_channels: int = 32, anchors_per_level: int = 1) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.anchors_per_level = anchors_per_level
        self.strides = [4, 8, 16, 32]

        self.cls_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, num_classes * anchors_per_level, kernel_size=1)
            )
            for _ in self.strides
        ])

        self.box_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, 4 * anchors_per_level, kernel_size=1)
            )
            for _ in self.strides
        ])

    def forward(self, features):
        cls_scores = [head(x) for head, x in zip(self.cls_convs, features)]
        box_preds = [head(x) for head, x in zip(self.box_convs, features)]
        return cls_scores, box_preds


class SCRFDTrafficDetector(nn.Module):
    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()
        self.backbone = MobileNetV1()
        self.neck = LFPN(in_channels_list=[64, 128, 256, 384], out_channels=32)
        self.head = DetectionHead(num_classes=num_classes, in_channels=32, anchors_per_level=1)

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        features = self.backbone(x)
        features = self.neck(features)
        cls_scores, box_preds = self.head(features)
        return cls_scores, box_preds

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        score_threshold: float = 0.35,
        nms_threshold: float = 0.45,
        max_detections: int = 100,
    ) -> List[torch.Tensor]:
        self.eval()
        cls_scores, box_preds = self(images)
        batch_size = images.shape[0]
        results = []

        for batch_idx in range(batch_size):
            image_boxes = []
            image_scores = []
            image_labels = []

            for cls_score, box_pred, stride in zip(cls_scores, box_preds, self.head.strides):
                _, _, height, width = cls_score.shape
                points = make_grid_points(height, width, stride, images.device)

                # Chuyển đổi score về: [H * W, num_classes]
                scores = cls_score[batch_idx].sigmoid().permute(1, 2, 0).reshape(-1, self.head.num_classes)
                
                # ==================================================================
                # GIẢI PHÁP A: CHỈNH SỬA - KẸP GIỚI HẠN HỒI QUY TỐI ĐA (CLAMPING)
                # ==================================================================
                raw_distances = F.softplus(box_pred[batch_idx].permute(1, 2, 0).reshape(-1, 4))
                clamped_distances = torch.clamp(raw_distances, max=12.0) * stride

                # Duyệt từng class để lọc ngưỡng tự tin
                for class_idx in range(self.head.num_classes):
                    cls_scores_per_class = scores[:, class_idx]
                    keep = cls_scores_per_class >= score_threshold
                    if keep.any():
                        image_scores.append(cls_scores_per_class[keep])
                        image_boxes.append(distance_to_bbox(points[keep], clamped_distances[keep]))
                        image_labels.append(torch.full_like(cls_scores_per_class[keep], class_idx, dtype=torch.long))

            if not image_boxes:
                results.append(images.new_zeros((0, 6)))
                continue

            boxes = torch.cat(image_boxes, dim=0)
            scores = torch.cat(image_scores, dim=0)
            labels = torch.cat(image_labels, dim=0)

            # Thực hiện Multi-class NMS bằng kỹ thuật dịch tọa độ (offset) theo class_id
            max_coordinate = boxes.max()
            offsets = labels * (max_coordinate + 1)
            boxes_for_nms = boxes + offsets[:, None]

            keep = nms(boxes_for_nms, scores, nms_threshold)[:max_detections]
            results.append(torch.cat((boxes[keep], scores[keep, None], labels[keep, None].float()), dim=1))

        return results


def make_grid_points(height: int, width: int, stride: int, device: torch.device) -> torch.Tensor:
    shift_x = torch.arange(0, width, device=device) * stride + stride // 2
    shift_y = torch.arange(0, height, device=device) * stride + stride // 2
    y, x = torch.meshgrid(shift_y, shift_x, indexing="ij")
    return torch.stack((x.reshape(-1), y.reshape(-1)), dim=1).float()


def distance_to_bbox(points: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return torch.stack((x1, y1, x2, y2), dim=1)


# ==============================================================================
# 2. HỆ THỐNG TIỀN XỬ LÝ & THÔNG TIN VIỆT NAM (7 LỚP)
# ==============================================================================

CLASS_NAMES = [
    "Xe hoi",
    "Xe may",
    "Xe bus",
    "Xe tai",
    "Bien so",
    "Mu bao hiem",
    "Khong doi mu"
]

CLASS_COLORS = [
    (0, 165, 255),    # Cam nhạt - Xe hơi
    (0, 255, 0),      # Xanh lá - Xe máy
    (0, 0, 255),      # Đỏ - Xe bus
    (255, 255, 0),    # Vàng chanh - Xe tải
    (255, 0, 255),    # Hồng tím - Biển số xe
    (0, 255, 255),    # Vàng neon - Có đội mũ bảo hiểm
    (0, 0, 150)       # Đỏ sẫm - Không đội mũ bảo hiểm (Cảnh báo phạt nguội)
]


def preprocess_frame(frame, input_size: int = 640) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int]]:
    """Xử lý trực tiếp trên khung hình (numpy array) từ OpenCV video stream."""
    h_orig, w_orig = frame.shape[:2]

    # Tính toán kích thước Letterbox giữ nguyên tỉ lệ
    ratio = min(input_size / h_orig, input_size / w_orig)
    new_h, new_w = int(h_orig * ratio), int(w_orig * ratio)

    resized_img = cv2.resize(frame, (new_w, new_h))
    canvas = torch.zeros((3, input_size, input_size), dtype=torch.float32) + 114.0 / 255.0

    img_rgb = cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0

    pad_y = (input_size - new_h) // 2
    pad_x = (input_size - new_w) // 2
    canvas[:, pad_y:pad_y + new_h, pad_x:pad_x + new_w] = img_tensor

    return canvas.unsqueeze(0), (h_orig, w_orig), (pad_x, pad_y)


def restore_coords(boxes: torch.Tensor, orig_size: Tuple[int, int], pad_info: Tuple[int, int], input_size: int = 640) -> torch.Tensor:
    h_orig, w_orig = orig_size
    pad_x, pad_y = pad_info

    boxes[:, [0, 2]] -= pad_x
    boxes[:, [1, 3]] -= pad_y

    ratio = min(input_size / h_orig, input_size / w_orig)
    boxes[:, :4] /= ratio

    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w_orig)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h_orig)

    return boxes


# ==============================================================================
# 3. LUỒNG XOAY HƯỚNG FRAME AN TOÀN (MANUAL ROTATION UTILITIES)
# ==============================================================================

def rotate_frame_manually(frame, angle: int):
    """Xoay khung hình thủ công bằng OpenCV để chống lỗi tự xoay đứng."""
    if angle == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame

# ==============================================================================
# 4. LUỒNG XỬ LÝ VIDEO CHÍNH
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="SCRFD Traffic Video Detector Fixed Orientation")
    parser.add_argument("--weights", type=str, default="best.pt", help="Đường dẫn tới file checkpoint")
    parser.add_argument("--input", type=str, required=True, help="Video nguồn hoặc số thứ tự Webcam")
    parser.add_argument("--output", type=str, default="output.mp4", help="Video kết quả đầu ra")
    parser.add_argument("--conf", type=float, default=0.35, help="Ngưỡng tự tin (Confidence Score)")
    parser.add_argument("--nms", type=float, default=0.45, help="Ngưỡng NMS")
    parser.add_argument("--size", type=int, default=640, help="Kích thước mạng đầu vào (640)")
    parser.add_argument("--noshow", action="store_true", help="Không hiển thị màn hình preview")
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0, 
                        help="Góc xoay thủ công nếu OpenCV tự động xoay sai video (Chọn 270 để đưa đứng về ngang)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Khởi động Clamped Video Inference Engine trên: {device.type.upper()}")

    # 1. Khởi tạo và nạp model
    model = SCRFDTrafficDetector(num_classes=7)
    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Không thể tìm thấy file checkpoint: {args.weights}")

    checkpoint = torch.load(args.weights, map_location=device)
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        elif "model" in checkpoint:
            model.load_state_dict(checkpoint["model"])
        else:
            model.load_state_dict(checkpoint)
    else:
        model = checkpoint

    model = model.to(device)
    model.eval()
    print("✅ Đã áp dụng cơ chế Regression Clamping thành công!")

    # 2. Xử lý input nguồn
    source = args.input
    if source.isdigit():
        source = int(source)
        print(f"📹 Kết nối tới Webcam: #{source}")
    else:
        print(f"📹 Nạp tệp video nguồn: '{source}'")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Không thể mở nguồn video: {source}")

    # Đọc thử 1 frame đầu tiên và áp dụng phép xoay (nếu có) để lấy kích thước thực tế chính xác
    ret, temp_frame = cap.read()
    if not ret:
        raise IOError("Không thể đọc khung hình từ video!")
    
    # Xoay thử để xác định kích thước đầu ra thật sự sẽ lưu vào VideoWriter
    temp_frame_rotated = rotate_frame_manually(temp_frame, args.rotate)
    orig_h, orig_w = temp_frame_rotated.shape[:2]
    print(f"📐 Kích thước khung hình thực tế sau xoay bổ trợ: {orig_w}x{orig_h}")
    
    # Khởi tạo VideoWriter sử dụng đúng kích thước thực tế sau xoay
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 120:
        fps = 30.0  # Mặc định an toàn

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output, fourcc, fps, (orig_w, orig_h))
    print(f"💾 Khởi tạo bộ lưu Video tại: '{args.output}' | Kích thước: {orig_w}x{orig_h} | FPS: {fps}")

    # Reset lại luồng video về đầu
    cap.release()
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Không thể mở lại nguồn video: {source}")

    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        start_time = time.time()

        # Áp dụng phép xoay thủ công để đưa video từ đứng (888x1728) về ngang (1728x888) chuẩn chỉnh
        frame = rotate_frame_manually(frame, args.rotate)

        # Tiền xử lý khung hình (Sử dụng đúng kích thước frame hiện tại đã được đưa về ngang)
        input_tensor, orig_size, pad_info = preprocess_frame(frame, input_size=args.size)
        input_tensor = input_tensor.to(device)

        with torch.no_grad():
            detections = model.predict(
                input_tensor,
                score_threshold=args.conf,
                nms_threshold=args.nms
            )[0]

        # Phục hồi tọa độ thật và vẽ nhãn cảnh báo lên ảnh gốc
        if detections.shape[0] > 0:
            detections = detections.cpu()
            detections = restore_coords(detections, orig_size, pad_info, input_size=args.size)

            for det in detections:
                x1, y1, x2, y2, score, class_id = det.tolist()
                x1, y1, x2, y2, class_id = int(x1), int(y1), int(x2), int(y2), int(class_id)

                label = f"{CLASS_NAMES[class_id]}: {score:.2f}"
                color = CLASS_COLORS[class_id]

                # Vẽ bounding box lên frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Vẽ nền chữ tối
                (w_txt, h_txt), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.rectangle(frame, (x1, y1 - 15), (x1 + w_txt, y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

        # Ghi frame kết quả ra file video output (đảm bảo trùng khớp kích cỡ ngang chuẩn)
        out.write(frame)

        if not args.noshow:
            cv2.imshow("SCRFD Fixed Detector", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"🎉 Đã xử lý xong video! Kết quả lưu hoàn chỉnh tại: '{args.output}'")


if __name__ == "__main__":
    main()