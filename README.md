# 🎙️ STT — Trích xuất, phân biệt người nói & tóm tắt ghi âm

Web app (Gradio) chạy **offline, miễn phí** để:

- **Speech-to-Text** đa ngôn ngữ (ưu tiên **tiếng Việt**, hỗ trợ Hàn / Anh / Trung) bằng `whisperx` + `faster-whisper` (model `large-v3`).
- **Phân biệt người nói** (Speaker Diarization) bằng `pyannote.audio`.
- **Timestamp từng câu** `[HH:MM:SS]` — có công tắc bật/tắt, **mặc định ẩn**.
- **Tóm tắt** nội dung bằng đúng ngôn ngữ gốc, dùng LLM local qua **Ollama** (mặc định `qwen2.5`), tự động fallback tóm tắt extractive nếu không có Ollama.
- **Xuất file `.txt`** gồm 2 phần `[TRANSCRIPT]` + `[TÓM TẮT]`.

---

## ⚡ Tốc độ & GPU (đọc trước nếu xử lý file dài)

App **tự dùng GPU NVIDIA (CUDA)** nếu có — nhanh hơn CPU **20–50×**. Trên **CPU không có GPU**, file dài rất chậm (đo trên Ryzen 5 3450U, 4 nhân):

| Chế độ STT                          | Hệ số thời gian | File 60 phút | File 90 phút |
| ----------------------------------- | --------------- | ------------ | ------------ |
| `large-v3` (chính xác nhất)         | ~3.3×           | ~3.3 giờ     | ~5 giờ       |
| `large-v3-turbo` (**mặc định**)     | ~2.6×           | ~2.6 giờ     | ~3.9 giờ     |
| `small` (nhanh nhất, kém chính xác) | ~1.5–2×         | ~1.5–2 giờ   | ~2–3 giờ     |

**Chọn chế độ ngay trên giao diện** qua ô _🎚️ Chế độ (tốc độ ↔ độ chính xác)_.

### 👉 File 15–90 phút mà cần NHANH + CHÍNH XÁC: dùng GPU

Máy không có GPU NVIDIA thì cách tốt nhất là chạy trên **Google Colab (GPU T4 miễn phí)**:
mở file **[`Voctiv_STT_Colab.ipynb`](Voctiv_STT_Colab.ipynb)** tại <https://colab.research.google.com> (_File ▸ Upload notebook_),
chọn `Runtime ▸ T4 GPU`, rồi chạy lần lượt các ô. File 90 phút thường xong trong **~10–20 phút** với độ chính xác `large-v3`.
_(Lưu ý: audio được tải lên Google; cân nhắc nếu dữ liệu nhạy cảm.)_

---

## 1. Yêu cầu hệ thống

| Thành phần        | Khuyến nghị                                                           |
| ----------------- | --------------------------------------------------------------------- |
| Python            | **3.10 hoặc 3.11** (whisperx/torch chưa hỗ trợ tốt 3.13/3.14)         |
| ffmpeg            | Bắt buộc (đọc/giải mã audio)                                          |
| GPU               | Tùy chọn — có CUDA sẽ nhanh hơn nhiều; không có vẫn chạy CPU (`int8`) |
| RAM/VRAM          | large-v3 cần ~3 GB+; PhoWhisper-large thêm ~3 GB                      |
| Ollama            | Tùy chọn — để tóm tắt chất lượng cao                                  |
| HuggingFace token | Tùy chọn — **bắt buộc nếu muốn phân biệt người nói**                  |

> 💡 Lần chạy đầu sẽ **tải model** (large-v3, model alignment, pyannote, PhoWhisper…) nên cần mạng và dung lượng đĩa (vài GB).

---

## 2. Cài đặt từng bước

### Bước 1 — Cài Python 3.10/3.11

Tải tại <https://www.python.org/downloads/>. Kiểm tra:

```powershell
python --version
```

### Bước 2 — Cài ffmpeg

**Windows** (chọn 1 cách):

```powershell
winget install Gyan.FFmpeg
# hoặc:  choco install ffmpeg
# hoặc:  scoop install ffmpeg
```

**macOS:** `brew install ffmpeg` &nbsp;•&nbsp; **Ubuntu/Debian:** `sudo apt install ffmpeg`

Kiểm tra: `ffmpeg -version`

### Bước 3 — Tạo môi trường ảo

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Windows PowerShell
# source .venv/bin/activate       # macOS/Linux
```

### Bước 4 — Cài PyTorch (cài TRƯỚC, đúng nền tảng)

**CPU (mọi máy):**

```powershell
pip install torch torchaudio
```

**GPU NVIDIA (ví dụ CUDA 12.1):**

```powershell
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

> Xem lệnh đúng với GPU của bạn tại <https://pytorch.org/get-started/locally/>.

### Bước 5 — Cài các thư viện còn lại

```powershell
pip install -r requirements.txt
```

### Bước 6 — Cài Ollama (để tóm tắt — tùy chọn nhưng khuyến nghị)

1. Tải & cài Ollama: <https://ollama.com/download>
2. Tải model tóm tắt (mặc định dùng bản 3B cho nhẹ RAM):
   ```powershell
   ollama pull qwen2.5:3b
   ```
3. Đảm bảo Ollama đang chạy (ứng dụng nền hoặc `ollama serve`).
4. (Tùy chọn) muốn tóm tắt chất lượng cao hơn **và còn nhiều RAM trống** thì dùng bản 7B:
   ```powershell
   ollama pull qwen2.5
   $env:OLLAMA_MODEL = "qwen2.5"
   ```
   > ⚠️ Bản 7B cần thêm ~5–6 GB RAM; chạy cùng whisperx `large-v3` trên CPU có thể thiếu RAM. Nếu gặp lỗi, quay lại bản `qwen2.5:3b`.

> Không có Ollama? App vẫn chạy và **tự fallback sang tóm tắt extractive** (không gọi API trả phí).

### Bước 7 — HuggingFace token (để phân biệt người nói)

Diarization (`pyannote.audio`) cần token HuggingFace và **đồng ý điều khoản** các model:

1. Tạo token (quyền _read_): <https://huggingface.co/settings/tokens>
2. Truy cập từng trang model dưới đây và bấm **Agree / Accept** để chấp nhận điều khoản (dùng cho VAD + segmentation + diarization):
   - <https://huggingface.co/pyannote/speaker-diarization-3.1>
   - <https://huggingface.co/pyannote/segmentation-3.0>
   - _(Tùy phiên bản whisperx có thể cần thêm:)_ <https://huggingface.co/pyannote/speaker-diarization> và <https://huggingface.co/pyannote/segmentation>
3. Đặt biến môi trường `HF_TOKEN`:

   **Windows PowerShell (phiên hiện tại):**

   ```powershell
   $env:HF_TOKEN = "hf_xxxxxxxxxxxxxxxxx"
   ```

   **Windows (lưu vĩnh viễn — mở terminal MỚI sau khi chạy):**

   ```powershell
   setx HF_TOKEN "hf_xxxxxxxxxxxxxxxxx"
   ```

   **macOS/Linux:**

   ```bash
   export HF_TOKEN="hf_xxxxxxxxxxxxxxxxx"
   ```

> Không đặt token? App **vẫn chạy** phần phiên âm + timestamp, chỉ **tắt phân biệt người nói** và hiện cảnh báo hướng dẫn.

---

## 3. Chạy ứng dụng

**Cách dễ nhất (Windows):** bấm đúp file **`Khoi_dong_app.bat`** — file này tự kích hoạt môi trường ảo, bật Ollama và mở app.

Hoặc chạy thủ công:

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

App in ra địa chỉ (mặc định <http://127.0.0.1:7860>) và tự mở trình duyệt.

> 🔑 Muốn bật **phân biệt người nói**: mở `Khoi_dong_app.bat` bằng Notepad, bỏ `REM` ở dòng `set "HF_TOKEN=..."` và dán token của bạn vào (xem Bước 7).

---

## 4. Hướng dẫn sử dụng

1. **Kéo-thả / chọn** file audio (`.mp3 .wav .m4a .flac .ogg`).
2. Chọn **Ngôn ngữ** (mặc định _Tự động_) — hoặc cố định Việt/Hàn/Anh/Trung để chính xác hơn.
3. Tùy chọn:
   - **🎚️ Chế độ (tốc độ ↔ độ chính xác)** — _turbo_ (cân bằng, mặc định) / _large-v3_ (chính xác nhất, chậm) / _medium_ / _small_ (nhanh hơn, kém chính xác hơn).
   - **👥 Phân biệt người nói** — gán Speaker 1, Speaker 2, …
   - **🇻🇳 Tối ưu tiếng Việt (PhoWhisper)** — nếu bản ghi là tiếng Việt sẽ chuyển sang model `vinai/PhoWhisper-large`.
   - **⏱️ Hiện timestamp** — _mặc định ẩn_; bật để hiện `[HH:MM:SS]` trước mỗi câu (đổi tức thì, không xử lý lại).
   - **⚙️ Số người nói tối thiểu/tối đa** — đặt `0` để tự động; đặt khoảng đúng giúp diarization chính xác hơn.
4. Bấm **🚀 Bắt đầu xử lý** và theo dõi thanh tiến trình.
5. Xem kết quả ở tab **Transcript** và **Tóm tắt**.
6. Bấm **⬇️ Tải file .txt kết quả** để lưu về máy.

### Định dạng transcript

- Ẩn timestamp: `Speaker 1: Xin chào mọi người.`
- Hiện timestamp: `[00:00:03] Speaker 1: Xin chào mọi người.`

### File .txt xuất ra

- Tên: `<tên-audio-gốc>_<YYYYMMDD_HHMMSS>.txt`
- Nội dung:

  ```
  [TRANSCRIPT]
  ... (kèm/không kèm timestamp theo công tắc tại thời điểm xuất) ...

  [TÓM TẮT]
  ... (bằng đúng ngôn ngữ gốc) ...
  ```

---

## 5. Log console

Khi xử lý, console in: **thiết bị (GPU/CPU)**, **thời lượng audio**, **ngôn ngữ phát hiện**, **engine STT**, **số người nói**, **thời gian xử lý**.

---

## 6. Xử lý sự cố

| Triệu chứng                     | Cách khắc phục                                                                           |
| ------------------------------- | ---------------------------------------------------------------------------------------- |
| `Không đọc được file audio`     | Cài **ffmpeg** và đảm bảo có trong PATH (`ffmpeg -version`).                             |
| Phân biệt người nói không chạy  | Thiếu `HF_TOKEN` hoặc **chưa Agree** điều khoản model pyannote (Bước 7).                 |
| `401/403` khi tải pyannote      | Token sai/hết hạn hoặc chưa chấp nhận điều khoản model.                                  |
| Cài đặt lỗi, xung đột phiên bản | Dùng Python **3.10/3.11**, cài **PyTorch trước**, rồi `pip install -r requirements.txt`. |
| Tóm tắt sơ sài                  | Cài & chạy **Ollama**, `ollama pull qwen2.5` (nếu không sẽ dùng extractive).             |
| CPU chạy chậm                   | Bình thường với `large-v3` trên CPU — nên dùng GPU CUDA hoặc file ngắn hơn để thử.       |
| Hết VRAM (CUDA OOM)             | Đóng app khác, hoặc chạy CPU, hoặc tắt PhoWhisper để giảm tải.                           |

---

## 7. Công nghệ sử dụng

`gradio` • `whisperx` (`faster-whisper`, `large-v3`) • `pyannote.audio` • `transformers` (`vinai/PhoWhisper-large`) • `ollama` (`qwen2.5`).
