# Kiểm chứng bản Streamlit

- Streamlit 1.52.1, Python 3.12, CPU float32; thử local, chưa deploy Cloud.
- Không có API server riêng: thao tác canvas truyền qua Streamlit component và xử lý bằng backend Python.
- Forward mới từ UI: `Marie Curie married Pierre Curie.`, labels `spouse; parent; employer`; trạng thái Live CPU, decoder upstream Δ=0.
- Ba kịch bản qua `verify.py`: dot-product max error 1.61e-6, FFN max error 7.16e-7; sigmoid và public decoder PASS.
- Model dựng trên meta rồi strict-load: không thiếu/thừa checkpoint keys; tái tạo đúng positional buffers không persistent. Không đổi inference math.
- Xem FFN neuron d7 qua component PASS; tải trace qua native Streamlit download PASS.
- 8 cảnh × 2 viewport: không có chữ SVG vượt canvas; canvas =66% chiều cao; trang chính khóa cuộn ngoài canvas.
- Bộ package không chứa `.venv`, trọng số 1.87 GB, token đăng nhập hay input người dùng. Chỉ kèm ba trace mẫu công khai.
