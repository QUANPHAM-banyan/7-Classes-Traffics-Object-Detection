import torch
import os
import argparse

# Import trực tiếp class model từ file main.py của bạn
from main import SCRFDTrafficDetector 


def export_to_onnx():
    parser = argparse.ArgumentParser(description="Export SCRFD PyTorch model to ONNX format")
    parser.add_argument("--weights", type=str, default="best.pt", help="Path to PyTorch weights file")
    parser.add_argument("--output", type=str, default="best.onnx", help="Path to save ONNX model")
    parser.add_argument("--height", type=int, default=640, help="Input image height")
    parser.add_argument("--width", type=int, default=640, help="Input image width")
    args = parser.parse_args()

    print("--- 1. KHỞI TẠO CẤU TRÚC MODEL ---")
    # Model của bạn mặc định nhận num_classes=7 theo đặc tả bài toán traffic objects
    model = SCRFDTrafficDetector(num_classes=7)

    print(f"--- 2. LOAD TRỌNG SỐ TỪ {args.weights} ---")
    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Không tìm thấy file '{args.weights}' ở thư mục hiện tại. Hãy kiểm tra lại!")

    checkpoint = torch.load(args.weights, map_location='cpu')

    # Cơ chế linh hoạt tự bóc tách weights nếu bạn lưu dưới dạng state_dict hoặc dict checkpoint
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    elif isinstance(checkpoint, dict) and 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    elif isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)
    else:
        model = checkpoint

    # BẮT BUỘC: Chuyển sang chế độ evaluation để khóa các layer BatchNorm/Dropout
    model.eval()

    print(f"--- 3. TẠO DỮ LIỆU MẪU (DUMMY INPUT) KÍCH THƯỚC {args.height}x{args.width} ---")
    # Tạo tensor mẫu mô phỏng 1 bức ảnh RGB (3 kênh) 
    batch_size = 1
    dummy_input = torch.randn(batch_size, 3, args.height, args.width)

    print(f"--- 4. TIẾN HÀNH EXPORT SANG ONNX (OPSET 12) ---")
    
    # Model của bạn trả về 2 List chứa 4 Tensor ở hàm forward (tương ứng 4 strides [4, 8, 16, 32])
    # Do đó chúng ta đặt tên cho các node đầu ra mang tính bao quát.
    input_names = ['images']
    output_names = [
        'cls_score_stride4', 'cls_score_stride8', 'cls_score_stride16', 'cls_score_stride32',
        'box_pred_stride4', 'box_pred_stride8', 'box_pred_stride16', 'box_pred_stride32'
    ]

    try:
        torch.onnx.export(
            model,
            dummy_input,
            args.output,
            export_params=True,
            opset_version=12,         # Sử dụng phiên bản Opset 12 theo yêu cầu
            do_constant_folding=True, # Tối ưu hóa gom cụm các hằng số mạng
            input_names=input_names,
            output_names=output_names,
            
            # Cấu hình dynamic_axes giúp linh hoạt kích thước ảnh và batch_size khi đem đi deploy
            dynamic_axes={
                'images': {0: 'batch_size', 2: 'height', 3: 'width'},
                'cls_score_stride4': {0: 'batch_size'},
                'cls_score_stride8': {0: 'batch_size'},
                'cls_score_stride16': {0: 'batch_size'},
                'cls_score_stride32': {0: 'batch_size'},
                'box_pred_stride4': {0: 'batch_size'},
                'box_pred_stride8': {0: 'batch_size'},
                'box_pred_stride16': {0: 'batch_size'},
                'box_pred_stride32': {0: 'batch_size'}
            }
        )
        print(f"🎉 XUẤT FILE ONNX THÀNH CÔNG tại: {os.path.abspath(args.output)}")
        print("💡 Gợi ý: Hãy dùng trang web 'netron.app' để kiểm tra trực quan các đầu ra của mô hình.")
        
    except Exception as e:
        print(f"❌ Quá trình export thất bại. Lỗi chi tiết:\n{e}")

if __name__ == "__main__":
    export_to_onnx()