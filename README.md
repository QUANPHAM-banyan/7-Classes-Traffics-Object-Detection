# 7Class Traffic Object Detection

Đây là một thành phần mô hình phát hiện đối tượng giao thông 7 lớp, được phát triển trong khuôn khổ dự án camera giao thông của Bộ Công an. Repository này được tuyển chọn và trình bày riêng như một dự án portfolio để nhà tuyển dụng tham khảo; đây không phải toàn bộ hệ thống camera giao thông hay bản phát hành triển khai chính thức.

Phiên bản portfolio tập trung vào phần mô hình huấn luyện và suy luận bằng PyTorch: backbone MobileNetV1, feature pyramid kiểu LFPN và detection head anchor-free với các stride `[4, 8, 16, 32]`. Dữ liệu nội bộ, thông tin vận hành và các thành phần không thuộc phạm vi giới thiệu không nằm trong repository này.

## Các lớp

| ID | Nhãn |
|---:|---|
| 0 | car |
| 1 | bike |
| 2 | bus |
| 3 | truck |
| 4 | plate |
| 5 | helmet |
| 6 | nohelmet |

## Cấu trúc mã nguồn

- `main.py`: định nghĩa mô hình và hàm tạo model.
- `dataset.py`: đọc dữ liệu JSON, letterbox và augment ảnh.
- `assigner.py`, `losses.py`: gán ground truth và tính loss.
- `train.py`: huấn luyện, chia tập validation và lưu checkpoint.
- `fttrain.py`: script fine-tuning.
- `evaluate.py`: đánh giá mAP trên tập dữ liệu.
- `process.py`: inference trên một ảnh và lưu ảnh kết quả.
- `infer.py`: inference video hoặc webcam.
- `export_onnx.py`: xuất checkpoint sang ONNX.
- `mAP.py`, `evalold.py`: các script đánh giá/phiên bản cũ.

## Yêu cầu

Python 3.9+ và các thư viện: PyTorch, torchvision (cùng phiên bản tương thích), Pillow, NumPy, OpenCV, matplotlib. Cài PyTorch theo cấu hình CPU/CUDA trên máy của bạn tại [pytorch.org](https://pytorch.org/get-started/locally/), sau đó cài các gói còn lại:

```bash
python -m pip install pillow numpy opencv-python matplotlib
```

## Chuẩn bị dữ liệu

Annotation là một JSON array. Mỗi phần tử có đường dẫn ảnh, bounding box theo thứ tự `[x1, y1, x2, y2]` tính bằng pixel trên ảnh gốc và danh sách class ID tương ứng. Đường dẫn tương đối được tính từ `--image-root`.

```json
[
  {
    "image": "images/frame_001.jpg",
    "boxes": [[35, 48, 210, 190], [80, 120, 115, 150]],
    "labels": [0, 5]
  }
]
```

`boxes` và `labels` phải có cùng số phần tử. Có thể dùng danh sách rỗng cho ảnh không có đối tượng. Dataset, checkpoint và kết quả huấn luyện nên lưu ngoài Git (xem `.gitignore`).

## Huấn luyện

```bash
python train.py \
  --annotations /path/to/train.json \
  --image-root /path/to/dataset \
  --output-dir traffic_runs \
  --epochs 300 \
  --batch-size 16
```

Nếu có annotation validation riêng, truyền thêm `--val-annotations` và tùy chọn `--val-image-root`. Nếu không, script tự chia validation theo `--val-split` (mặc định 0.2) và `--split-seed`.

Fine-tuning có thể chạy bằng `fttrain.py` với các tham số tương tự. Chạy `python train.py --help` hoặc `python fttrain.py --help` để xem đầy đủ tùy chọn.

## Inference

Chạy trên một ảnh:

```bash
python process.py /path/to/image.jpg \
  --checkpoint /path/to/best.pt \
  --output traffic_result.jpg
```

Chạy trên video:

```bash
python infer.py \
  --input /path/to/video.mp4 \
  --weights /path/to/best.pt \
  --output output.mp4
```

`infer.py --input 0` có thể dùng webcam mặc định. Tùy chọn `--noshow` tắt cửa sổ preview; `--conf` chỉnh ngưỡng confidence. Có thể xem các tham số khác bằng `python process.py --help` và `python infer.py --help`.

## Đánh giá và xuất ONNX

```bash
python evaluate.py \
  --weight /path/to/best.pt \
  --annotations /path/to/val.json \
  --image-root /path/to/dataset

python export_onnx.py \
  --weights /path/to/best.pt \
  --output best.onnx
```

## Git và nhánh làm việc

Quy trình nhánh đơn giản, dễ review:

- `main`: phiên bản ổn định, có thể gắn tag release.
- `feature/<ten-ngan>`: tính năng mới.
- `fix/<ten-ngan>`: sửa lỗi.
- `docs/<ten-ngan>`: thay đổi tài liệu.

Khởi tạo repo lần đầu và đẩy lên GitHub (thay URL bằng địa chỉ repo của bạn):

```bash
git init
git branch -M main
git add README.md .gitignore *.py
git commit -m "chore: add traffic detection project"
git remote add origin https://github.com/<username>/<repository>.git
git push -u origin main
```

Phát triển một thay đổi mới:

```bash
git switch -c feature/<ten-ngan>
# chỉnh sửa code
git add <cac-file-can-commit>
git commit -m "feat: <mo-ta-ngan>"
git push -u origin feature/<ten-ngan>
```

Sau đó mở Pull Request từ nhánh feature vào `main`, xem lại thay đổi rồi merge. Với các sửa lỗi dùng tiền tố `fix:`, tài liệu dùng `docs:`, bảo trì dùng `chore:`. Trước khi commit, kiểm tra `git status` và `git diff --staged`; không commit dữ liệu riêng tư, ảnh dataset, checkpoint, file video hoặc file ONNX lớn.

## Ghi chú

- Tên lớp và thứ tự ID phải đồng nhất giữa annotation và mã nguồn.
- `torch` và `torchvision` cần tương thích để dùng phép toán NMS.
- Repo hiện chưa khai báo dependency có phiên bản cố định; nên ghi lại môi trường và phiên bản PyTorch khi chia sẻ checkpoint.
