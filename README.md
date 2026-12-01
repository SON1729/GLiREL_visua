# GLiREL — Streamlit

## Đưa lên mạng

1. Upload **nội dung thư mục này** lên một GitHub repository.
2. Vào https://share.streamlit.io → **Create app**, chọn repository và branch. Main file: **streamlit_app.py**.
3. Trong **Advanced settings**, chọn **Python 3.12**, rồi bấm **Deploy**. Sau khi app chạy, gửi link `*.streamlit.app` cho người khác.

Không upload file ZIP nguyên khối vào repo: giải nén rồi upload các file/thư mục bên trong. Các thư mục `streamlit_component`, `vendor`, `models`, `checkpoints` và `.streamlit` cần nằm cạnh `streamlit_app.py`.

## Model và dữ liệu

Checkpoint GLiREL-large-v0 khoảng 1.87 GB được tự tải từ Hugging Face theo revision cố định khi cần forward câu mới. File trọng số không nằm trong repository. Ba kịch bản mẫu chứa **trace inference thật đã tính trước**, gồm đầy đủ tensor để phát lại, đổi cặp/nhãn, xem neuron và tải trace ngay. Nút **Chạy inference** ép forward mới; sửa câu/nhãn cũng chạy model thật. UI phân biệt **Replay tensor thật** và **Live CPU**.

Trên bản local đã kiểm tra: chạy câu mới, đổi kịch bản, đọc FFN, tải `.npz` bằng nút native Streamlit, đủ 8 cảnh ở 1280×720 và 1920×1080. Loader dùng meta initialization + strict-load, tránh tạo thêm một bản model random trong RAM. Không quantize hay đổi trọng số; điểm khớp decoder upstream.

Streamlit Community Cloud miễn phí có giới hạn RAM thay đổi theo tài khoản/tài nguyên. Bản local đo đỉnh khoảng 2.1 GB khi live inference; **chưa kiểm chứng trên tài khoản Cloud của bạn**. Nếu Cloud báo vượt tài nguyên, các trace mẫu vẫn là dữ liệu thật nhưng không được xem là chứng minh live inference đã chạy trên Cloud. Không có fallback điểm giả. Lần tải model đầu có thể mất vài phút.

Tài liệu chính thức: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app và https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app .

## Chạy local (tùy chọn)

```text
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Nguồn

Paper: https://arxiv.org/abs/2501.03172 . Code: https://github.com/jackboyla/GLiREL . Checkpoint: https://huggingface.co/jackboyla/glirel-large-v0 . Giữ các thông báo attribution trong `THIRD_PARTY_NOTICES.md` và `vendor/`. Phụ lục công thức và chi tiết kỹ thuật nằm trong app.
