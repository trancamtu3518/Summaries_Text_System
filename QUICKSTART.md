# 🚀 Quick Start Guide - T5 Summarization

## 📥 Các bước cài đặt nhanh

### 1️⃣ Cài đặt dependencies (chỉ cần 1 lần)

```bash
pip install -r requirements.txt
```

### 2️⃣ Chạy demo

**Option A: Demo tự động** (có sẵn ví dụ)
```bash
python demo.py
```

**Option B: Demo tương tác** (nhập văn bản của bạn)
```bash
python interactive_demo.py
```

---

## 📝 Ví dụ sử dụng

### Tóm tắt nhanh
```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Tải mô hình (lần đầu mất vài phút)
tokenizer = AutoTokenizer.from_pretrained("minhtoan/t5-finetune-cnndaily-news")
model = AutoModelForSeq2SeqLM.from_pretrained("minhtoan/t5-finetune-cnndaily-news")

# Văn bản cần tóm tắt
text = "Your long text here..."

# Tóm tắt
inputs = tokenizer.encode(text, return_tensors="pt", max_length=1024, truncation=True)
summary_ids = model.generate(inputs, max_length=150, min_length=30, num_beams=4)
summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

print(summary)
```

---

## ⚙️ Tùy chọn command line

```bash
# Tải xuống mô hình riêng
python utils.py download

# Xem thông tin mô hình
python utils.py info

# Tải xuống vào thư mục cụ thể
python utils.py download ./my_models
```

---

## 📊 Performance

- **Tốc độ:** ~5-10 giây/văn bản (CPU), ~1-2 giây (GPU)
- **Độ chính xác:** Được fine-tune trên 280K bài báo CNN/Daily Mail
- **Kích thước mô hình:** 60.5M parameters

---

## ❓ Troubleshooting

**Vấn đề:** Lỗi CUDA out of memory
```bash
# Sử dụng CPU thay vì GPU
pip install torch --force-reinstall --no-deps
```

**Vấn đề:** Tải xuống quá chậm
```bash
# Đặt HF token để tăng tốc độ
set HF_TOKEN=your_token_here  # Windows
export HF_TOKEN=your_token_here  # Linux/Mac
```

**Vấn đề:** Lỗi symlink
```bash
# Bỏ qua cảnh báo
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
```

---

## 📚 Tài liệu

- 📖 [README.md](./README.md) - Hướng dẫn chi tiết
- 🔗 [Model Hub](https://huggingface.co/minhtoan/t5-finetune-cnndaily-news)
- 📕 [Transformers Docs](https://huggingface.co/docs/transformers/)

---

**Chúc bạn sử dụng thành công! 🎉**
