# T5 Text Summarization Model Demo

Đây là một demo cho mô hình T5 được fine-tune trên tập dữ liệu CNN/Daily News để tóm tắt văn bản tiếng Anh.

## 📋 Tính năng

- Tải xuống mô hình T5 từ Hugging Face Hub
- Tóm tắt văn bản tiếng Anh
- Demo tự động và chế độ tương tác

## 🛠️ Cài đặt

### Yêu cầu
- Python 3.8+
- pip (package manager)

### Hướng dẫn cài đặt

1. **Cài đặt các thư viện cần thiết:**

```bash
pip install -r requirements.txt
```

Hoặc cài đặt thủ công:
```bash
pip install transformers torch huggingface-hub numpy pandas scikit-learn
```

2. **Tải xuống mô hình:**

Mô hình sẽ được tải xuống tự động khi bạn chạy script lần đầu tiên. Nó sẽ được lưu trong thư mục cache:
```
~/.cache/huggingface/hub/models--minhtoan--t5-finetune-cnndaily-news/
```

## 🚀 Sử dụng

### 1. Demo tự động (với các ví dụ có sẵn)

Chạy script `demo.py` để xem demo với các ví dụ văn bản:

```bash
python demo.py
```

**Đầu ra mong đợi:**
```
📥 Downloading model: minhtoan/t5-finetune-cnndaily-news
------------------------------------------------------------
✅ Model loaded successfully!
Model size: 60,506,624 parameters

📝 Summarization Demo
============================================================
```

### 2. Chế độ tương tác (nhập văn bản riêng)

Chạy script `interactive_demo.py` để tóm tắt văn bản của bạn:

```bash
python interactive_demo.py
```

**Hướng dẫn sử dụng:**
- Nhập văn bản cần tóm tắt (có thể nhập nhiều dòng)
- Gõ `done` khi hoàn thành nhập liệu
- Gõ `quit` để thoát chương trình

### 3. Sử dụng trong code của bạn

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Tải mô hình
model_name = "minhtoan/t5-finetune-cnndaily-news"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Văn bản cần tóm tắt
text = "Your text here..."

# Xử lý input
inputs = tokenizer.encode(text, return_tensors="pt", max_length=1024, truncation=True)

# Tạo tóm tắt
with torch.no_grad():
    summary_ids = model.generate(
        inputs,
        num_beams=4,
        max_length=150,
        min_length=30,
        early_stopping=True
    )

# Giải mã output
summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
print(summary)
```

## 📦 Mô hình

**Model Hub:** https://huggingface.co/minhtoan/t5-finetune-cnndaily-news

**Thông tin mô hình:**
- **Architecture:** T5 (Text-To-Text Transfer Transformer)
- **Task:** Text Summarization
- **Training Data:** CNN/Daily Mail Dataset
- **Parameters:** ~60.5M
- **File Size:** ~242 MB (pytorch_model.bin)

## ⚙️ Tham số Summarization

Bạn có thể điều chỉnh các tham số sau để thay đổi chất lượng tóm tắt:

```python
summary_ids = model.generate(
    inputs,
    num_beams=4,          # Số beam trong beam search (cao hơn = chất lượng tốt hơn nhưng chậm hơn)
    max_length=150,       # Độ dài tối đa của tóm tắt
    min_length=30,        # Độ dài tối thiểu của tóm tắt
    early_stopping=True   # Dừng sớm khi tìm thấy giải pháp
)
```

## 🖥️ Yêu cầu hệ thống

- **RAM:** Ít nhất 4GB (khuyến nghị 8GB+)
- **Lưu trữ:** Ít nhất 1GB cho mô hình
- **GPU (tùy chọn):** CUDA-compatible GPU sẽ tăng tốc độ xử lý

## ⚠️ Lưu ý

1. **Lần chạy đầu tiên:** Mô hình sẽ mất vài phút để tải xuống (~242 MB)
2. **Kết nối Internet:** Cần có kết nối để tải mô hình từ Hugging Face Hub
3. **Đặt HF Token (tùy chọn):** Để tăng tốc độ tải xuống, đặt biến môi trường:
   ```bash
   set HF_TOKEN=your_token_here  # Windows
   export HF_TOKEN=your_token_here  # Linux/Mac
   ```

## 📚 Tài liệu tham khảo

- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [T5 Model](https://huggingface.co/docs/transformers/model_doc/t5)
- [CNN/DailyMail Dataset](https://github.com/abisee/cnn-dailymail)

## 📝 Ví dụ đầu ra

**Input:**
```
The United States has announced a new environmental initiative to combat climate change. 
The program includes a $100 billion investment in renewable energy infrastructure and aims to reduce 
carbon emissions by 50% over the next decade.
```

**Output:**
```
The U.S. has announced a new environmental initiative to combat climate change . 
The program includes a $100 billion investment in renewable energy infrastructure . 
It aims to reduce carbon emissions by 50% over the next decade .
```

## 🤝 Đóng góp

Các vấn đề hoặc đề xuất có thể được gửi trên [Hugging Face Model Card](https://huggingface.co/minhtoan/t5-finetune-cnndaily-news).

## 📄 Giấy phép

MIT License

---

**Tác giả mô hình:** minhtoan

**Tạo tại:** 2026
