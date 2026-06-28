# -*- coding: utf-8 -*-
"""
app.py — WEB APP trích xuất, phân biệt người nói và tóm tắt nội dung từ file ghi âm.

Pipeline xử lý:
    1) Speech-to-Text đa ngôn ngữ (whisperx + faster-whisper, model large-v3)
    2) Căn chỉnh timestamp cấp độ từ/câu (whisperx.align)
    3) Phân biệt người nói / diarization (whisperx.DiarizationPipeline = pyannote.audio)
    4) Tóm tắt nội dung bằng LLM local (Ollama, mặc định qwen2.5) — fallback extractive
    5) Giao diện web bằng Gradio + xuất file .txt

Chạy:  python app.py   →  mở trình duyệt tại địa chỉ in ra console.
"""

import os
import sys
import gc
import time
import logging
import datetime
import tempfile
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Cấu hình môi trường nhẹ (giảm cảnh báo, ổn định trên Windows)
# ---------------------------------------------------------------------------
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# Số luồng cho thư viện tính toán (~ số nhân vật lý = logical/2) để tăng tốc trên CPU
os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 4) // 2)))

# Bảo đảm stdout/stderr dùng UTF-8 để log tiếng Việt không lỗi trên console
# Windows (mặc định cp1252 sẽ gây UnicodeEncodeError với ký tự có dấu).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Cấu hình logging: in ra console (stdout)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("voctiv-stt")

# ---------------------------------------------------------------------------
# Import các thư viện cốt lõi (báo lỗi rõ ràng nếu chưa cài)
# ---------------------------------------------------------------------------
try:
    import gradio as gr
    import torch

    # --- Tương thích huggingface_hub >= 1.0 với pyannote.audio 3.x ---
    # huggingface_hub 1.0 đã bỏ tham số cũ 'use_auth_token' của hf_hub_download/
    # snapshot_download, nhưng pyannote vẫn gọi theo tên cũ -> lỗi khi nạp model
    # diarization. Ta vá để tự chuyển 'use_auth_token' -> 'token'. BẮT BUỘC vá
    # TRƯỚC khi import whisperx (kéo theo pyannote) để pyannote dùng hàm đã vá.
    import huggingface_hub as _hf_hub

    def _hf_compat(_orig):
        def _wrapped(*a, **k):
            if "use_auth_token" in k:
                k.setdefault("token", k.pop("use_auth_token"))
            return _orig(*a, **k)
        return _wrapped

    if not getattr(_hf_hub, "_voctiv_patched", False):
        _hf_hub.hf_hub_download = _hf_compat(_hf_hub.hf_hub_download)
        if hasattr(_hf_hub, "snapshot_download"):
            _hf_hub.snapshot_download = _hf_compat(_hf_hub.snapshot_download)
        _hf_hub._voctiv_patched = True

    import whisperx
except Exception as exc:  # pragma: no cover - chỉ chạy khi thiếu dependency
    print(
        "\n[LỖI] Thiếu thư viện cốt lõi (gradio / torch / whisperx).\n"
        "Hãy cài đặt bằng:  pip install -r requirements.txt\n"
        f"Chi tiết: {exc}\n"
    )
    raise

# ---------------------------------------------------------------------------
# Tương thích PyTorch >= 2.6: mặc định torch.load(weights_only=True) làm hỏng
# việc nạp checkpoint VAD/diarization của pyannote (chứa object omegaconf...).
# Các model này tải từ nguồn tin cậy (HuggingFace chính thức) nên ta buộc
# weights_only=False để nạp được.
# ---------------------------------------------------------------------------
_orig_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    # Buộc weights_only=False (ghi đè cả khi caller như lightning truyền sẵn True)
    kwargs["weights_only"] = False
    return _orig_torch_load(*args, **kwargs)


torch.load = _torch_load_compat

# Diarization: vị trí import thay đổi theo phiên bản whisperx → import phòng thủ.
# - whisperx mới  : whisperx.diarize.DiarizationPipeline / assign_word_speakers
# - whisperx cũ   : whisperx.DiarizationPipeline / whisperx.assign_word_speakers
try:
    from whisperx.diarize import DiarizationPipeline, assign_word_speakers
except Exception:
    try:
        from whisperx import DiarizationPipeline, assign_word_speakers  # type: ignore
    except Exception:
        DiarizationPipeline = None  # type: ignore

        def assign_word_speakers(*_args, **_kwargs):  # type: ignore
            raise RuntimeError("assign_word_speakers không khả dụng trong phiên bản whisperx này")


# ===========================================================================
# HẰNG SỐ CẤU HÌNH
# ===========================================================================
# Số nhân CPU dùng cho CTranslate2/faster-whisper (xấp xỉ số nhân vật lý)
CPU_THREADS = max(1, (os.cpu_count() or 4) // 2)

# Các CHẾ ĐỘ xử lý — đánh đổi tốc độ ↔ độ chính xác: nhãn UI -> (model, beam_size, batch_size)
#   large-v3-turbo: đa ngôn ngữ, nhanh hơn large-v3, độ chính xác gần tương đương → MẶC ĐỊNH.
#   large-v3      : chính xác nhất nhưng chậm nhất trên CPU.
#   medium / small: nhẹ & nhanh hơn nhiều nhưng kém chính xác hơn (nhất là tiếng Việt).
PROCESSING_MODES = {
    "⚖️ Cân bằng — turbo (khuyến nghị)": ("large-v3-turbo", 5, 16),
    "🎯 Chính xác tối đa — large-v3": ("large-v3", 5, 8),
    "⚡ Nhanh — medium": ("medium", 5, 16),
    "🚀 Nhanh nhất — small": ("small", 1, 16),
}
DEFAULT_MODE = "⚖️ Cân bằng — turbo (khuyến nghị)"
PHOWHISPER_MODEL = "vinai/PhoWhisper-large"     # model tối ưu tiếng Việt (tùy chọn)
# Model tóm tắt local. Mặc định qwen2.5:3b (nhẹ ~3GB RAM) để chạy ổn định cùng
# lúc với whisperx large-v3 trên CPU. Muốn chất lượng cao hơn và đủ RAM trống,
# đặt biến môi trường OLLAMA_MODEL=qwen2.5 (bản 7B) trước khi chạy.
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
SAMPLE_RATE = 16000                             # whisperx luôn dùng 16kHz mono

# HuggingFace token cho diarization (đọc từ biến môi trường)
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")

# Định dạng audio hỗ trợ
SUPPORTED_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}

# Map nhãn ngôn ngữ trên UI → mã ngôn ngữ whisper (None = auto-detect)
UI_LANG_TO_CODE = {
    "Tự động (auto-detect)": None,
    "Tiếng Việt": "vi",
    "Tiếng Hàn": "ko",
    "Tiếng Anh": "en",
    "Tiếng Trung": "zh",
}

# Tên ngôn ngữ dùng để yêu cầu LLM tóm tắt ĐÚNG ngôn ngữ gốc
SUMMARY_LANG_NAME = {
    "vi": "tiếng Việt",
    "ko": "tiếng Hàn (한국어)",
    "en": "tiếng Anh (English)",
    "zh": "tiếng Trung (中文)",
}

# Bộ nhớ đệm model (tránh nạp lại mỗi lần xử lý → tiết kiệm thời gian)
_whisper_cache: dict = {}
_align_cache: dict = {}
_diarize_cache: dict = {}
_phowhisper_cache: dict = {}
_ollama_ok: "bool | None" = None


# ===========================================================================
# TIỆN ÍCH CHUNG
# ===========================================================================
def get_device_and_compute_type():
    """Tự động chọn GPU (CUDA) nếu có, ngược lại chạy CPU với int8."""
    if torch.cuda.is_available():
        return "cuda", "float16"
    return "cpu", "int8"


def seconds_to_hms(seconds) -> str:
    """Đổi số giây → chuỗi HH:MM:SS."""
    total = int(round(float(seconds or 0)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _coerce_speaker_count(value):
    """Ép giá trị số người nói: 0/None/ rỗng → None (tự động)."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


# ===========================================================================
# 1) NẠP MODEL  (load_models)
# ===========================================================================
def load_whisper_model(model_name, beam_size=5):
    """
    Nạp (và cache) model whisperx theo tên + beam_size.
    Ngôn ngữ được truyền lúc transcribe (không gắn vào model) để tránh nạp lại.
    Đặt threads = số nhân CPU để tăng tốc.
    """
    device, compute_type = get_device_and_compute_type()
    key = (model_name, device, compute_type, beam_size)
    if key not in _whisper_cache:
        # Giải phóng các model STT khác để tiết kiệm RAM (mỗi model ~1.5–3GB)
        for k in list(_whisper_cache):
            if k != key:
                del _whisper_cache[k]
        gc.collect()
        logger.info("Đang nạp model STT %s (device=%s, compute_type=%s, threads=%d, beam=%d)...",
                    model_name, device, compute_type, CPU_THREADS, beam_size)
        _whisper_cache[key] = whisperx.load_model(
            model_name, device, compute_type=compute_type, language=None,
            threads=CPU_THREADS, asr_options={"beam_size": beam_size},
        )
    return _whisper_cache[key]


def load_align_model(language_code):
    """Nạp (và cache) model căn chỉnh timestamp theo ngôn ngữ."""
    device, _ = get_device_and_compute_type()
    if language_code not in _align_cache:
        logger.info("Đang nạp model alignment cho ngôn ngữ '%s'...", language_code)
        model_a, metadata = whisperx.load_align_model(language_code=language_code, device=device)
        _align_cache[language_code] = (model_a, metadata)
    return _align_cache[language_code]


def load_diarize_model():
    """Nạp (và cache) pipeline diarization của pyannote (cần HF_TOKEN)."""
    device, _ = get_device_and_compute_type()
    if "model" not in _diarize_cache:
        logger.info("Đang nạp DiarizationPipeline (pyannote.audio)...")
        _diarize_cache["model"] = DiarizationPipeline(use_auth_token=HF_TOKEN, device=device)
    return _diarize_cache["model"]


# ===========================================================================
# 2) PHIÊN ÂM + CĂN CHỈNH TIMESTAMP  (transcribe_and_align)
# ===========================================================================
def detect_language(audio, model_name, beam_size=5):
    """Phát hiện nhanh ngôn ngữ trên ~30s đầu (phục vụ routing PhoWhisper khi auto)."""
    model = load_whisper_model(model_name, beam_size=beam_size)
    clip = audio[: SAMPLE_RATE * 30] if len(audio) > SAMPLE_RATE * 30 else audio
    result = model.transcribe(clip, batch_size=8)
    return result.get("language")


def transcribe_with_whisperx(audio, language_code, model_name, beam_size, batch_size):
    """Phiên âm bằng whisperx (faster-whisper). language_code=None → tự nhận diện."""
    model = load_whisper_model(model_name, beam_size=beam_size)
    # whisperx tự chia đoạn audio dài bằng VAD rồi xử lý theo batch.
    # print_progress=True in tiến trình ra console (chỉ có ở bản whisperx mới).
    try:
        result = model.transcribe(audio, batch_size=batch_size,
                                  language=language_code, print_progress=True)
    except TypeError:
        result = model.transcribe(audio, batch_size=batch_size, language=language_code)
    return result


def transcribe_with_phowhisper(audio, duration):
    """
    Phiên âm tiếng Việt bằng vinai/PhoWhisper-large.

    Lưu ý kỹ thuật: PhoWhisper-large chỉ có ở định dạng transformers (không phải
    CTranslate2), nên không nạp trực tiếp qua faster-whisper được. Ta dùng pipeline
    ASR của transformers để lấy các đoạn (segments) + timestamp thô, sau đó vẫn đưa
    qua whisperx.align để có timestamp chính xác cấp từ/câu.
    """
    from transformers import pipeline as hf_pipeline

    device, _ = get_device_and_compute_type()
    if "asr" not in _phowhisper_cache:
        logger.info("Đang nạp PhoWhisper-large (transformers)... (lần đầu sẽ tải model)")
        _phowhisper_cache["asr"] = hf_pipeline(
            "automatic-speech-recognition",
            model=PHOWHISPER_MODEL,
            device=0 if device == "cuda" else -1,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            chunk_length_s=30,    # tự chia đoạn 30s cho audio dài
            stride_length_s=5,    # gối đầu 5s giữa các đoạn để tránh mất từ ở ranh giới
        )
    asr = _phowhisper_cache["asr"]

    audio_input = {"raw": audio, "sampling_rate": SAMPLE_RATE}
    try:
        out = asr(audio_input, return_timestamps=True,
                  generate_kwargs={"task": "transcribe", "language": "vietnamese"})
    except Exception:
        # Một số phiên bản model không nhận generate_kwargs → thử lại đơn giản hơn
        out = asr(audio_input, return_timestamps=True)

    # Chuyển kết quả transformers → định dạng segments của whisperx
    segments = []
    for chunk in out.get("chunks", []):
        ts = chunk.get("timestamp") or (None, None)
        start = float(ts[0]) if ts[0] is not None else 0.0
        end = float(ts[1]) if ts[1] is not None else duration
        text = (chunk.get("text") or "").strip()
        if text:
            segments.append({"start": start, "end": end, "text": text})
    if not segments and out.get("text"):
        segments = [{"start": 0.0, "end": duration, "text": out["text"].strip()}]

    return {"segments": segments, "language": "vi"}


def run_transcription(audio, language_code, use_phowhisper, duration,
                      model_name, beam_size, batch_size):
    """
    Điều phối phiên âm + chọn engine.

    Trả về: (result, detected_lang, engine_name)
      - result: dict {"segments": [...], "language": "xx"}
    """
    if use_phowhisper:
        # Xác định ngôn ngữ để quyết định có dùng PhoWhisper không
        target_lang = (language_code if language_code is not None
                       else detect_language(audio, model_name, beam_size))
        logger.info("Ngôn ngữ dùng cho quyết định PhoWhisper: %s", target_lang)
        if target_lang == "vi":
            result = transcribe_with_phowhisper(audio, duration)
            return result, "vi", "PhoWhisper-large (transformers)"
        # Không phải tiếng Việt → quay về whisperx như bình thường

    result = transcribe_with_whisperx(audio, language_code, model_name, beam_size, batch_size)
    detected = result.get("language") or language_code or "en"
    return result, detected, f"whisperx/{model_name}"


def align_result(result, language_code, audio):
    """Căn chỉnh timestamp cấp từ/câu. Trả về (result, aligned: bool)."""
    device, _ = get_device_and_compute_type()
    try:
        model_a, metadata = load_align_model(language_code)
        aligned_result = whisperx.align(
            result["segments"], model_a, metadata, audio, device, return_char_alignments=False
        )
        return aligned_result, True
    except Exception as exc:
        # Một số ngôn ngữ có thể không có model alignment → dùng timestamp cấp đoạn
        logger.warning("Không căn chỉnh được timestamp cấp từ (%s). Dùng timestamp theo đoạn.", exc)
        return result, False


# ===========================================================================
# 3) PHÂN BIỆT NGƯỜI NÓI  (diarize)
# ===========================================================================
def _assign_speakers_segment_level(diarize_df, result):
    """
    Gán người nói theo độ chồng lấn thời gian ở cấp ĐOẠN.
    Dùng khi không có timestamp cấp từ (alignment thất bại) nên không gọi
    assign_word_speakers được.
    """
    for seg in result.get("segments", []):
        s, e = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
        best_speaker, best_overlap = None, 0.0
        for _, row in diarize_df.iterrows():
            overlap = max(0.0, min(e, float(row["end"])) - max(s, float(row["start"])))
            if overlap > best_overlap:
                best_overlap, best_speaker = overlap, row["speaker"]
        if best_speaker is not None:
            seg["speaker"] = best_speaker
    return result


def diarize(audio, result, min_speakers, max_speakers, aligned):
    """
    Phân biệt người nói bằng pyannote và gán nhãn vào từng câu.

    Trả về: (diarized: bool, result)
    """
    # Kiểm tra điều kiện tiên quyết — báo rõ ràng nếu không chạy được
    if DiarizationPipeline is None:
        gr.Warning("Phiên bản whisperx hiện tại không có DiarizationPipeline ⇒ bỏ qua phân biệt người nói.")
        return False, result
    if not HF_TOKEN:
        gr.Warning(
            "Chưa thiết lập HF_TOKEN ⇒ TẮT phân biệt người nói. "
            "Vẫn xuất transcript + timestamp bình thường. "
            "Cách bật: tạo token tại huggingface.co/settings/tokens, đồng ý điều khoản "
            "model pyannote/speaker-diarization-3.1 và pyannote/segmentation-3.0, "
            "rồi đặt biến môi trường HF_TOKEN (xem README)."
        )
        return False, result

    try:
        diarize_model = load_diarize_model()
        kwargs = {}
        if min_speakers:
            kwargs["min_speakers"] = min_speakers
        if max_speakers:
            kwargs["max_speakers"] = max_speakers

        diarize_segments = diarize_model(audio, **kwargs)

        if aligned:
            # Cách chuẩn: gán người nói cho từng TỪ rồi suy ra cho câu
            result = assign_word_speakers(diarize_segments, result)
        else:
            # Fallback: gán theo độ chồng lấn ở cấp đoạn
            result = _assign_speakers_segment_level(diarize_segments, result)
        return True, result
    except Exception as exc:
        logger.exception("Diarization gặp lỗi")
        gr.Warning(f"Phân biệt người nói thất bại: {exc}. Vẫn xuất transcript bình thường.")
        return False, result


# ===========================================================================
# 4) CHUẨN HÓA & ĐỊNH DẠNG TRANSCRIPT  (format_transcript)
# ===========================================================================
def build_segments(raw_segments, diarized):
    """
    Chuẩn hóa segments thô → list dict {start, speaker, text} và đặt nhãn
    Speaker 1, Speaker 2,... theo thứ tự xuất hiện.

    Trả về: (segments, số_người_nói)
    """
    speaker_map = {}
    segments = []
    for seg in raw_segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        start = float(seg.get("start", 0.0) or 0.0)
        speaker_label = None
        if diarized:
            spk = seg.get("speaker")
            if spk is not None:
                if spk not in speaker_map:
                    speaker_map[spk] = f"Speaker {len(speaker_map) + 1}"
                speaker_label = speaker_map[spk]
        segments.append({"start": start, "speaker": speaker_label, "text": text})

    # Một số câu có thể không được gán người nói → kế thừa người nói liền trước
    if diarized:
        last = None
        for s in segments:
            if s["speaker"] is None:
                s["speaker"] = last or "Speaker 1"
            else:
                last = s["speaker"]

    return segments, len(speaker_map)


def format_transcript(segments, show_timestamp, diarized):
    """
    Dựng transcript dạng text theo công tắc timestamp.
      - Ẩn timestamp  : "Speaker X: nội dung"   (hoặc chỉ "nội dung" nếu tắt diarization)
      - Hiện timestamp: "[HH:MM:SS] Speaker X: nội dung"
    """
    lines = []
    for seg in segments:
        prefix = ""
        if show_timestamp:
            prefix += f"[{seconds_to_hms(seg['start'])}] "
        if diarized and seg.get("speaker"):
            prefix += f"{seg['speaker']}: "
        lines.append(prefix + seg["text"])
    return "\n".join(lines) if lines else "(Không có nội dung được nhận diện)"


# ===========================================================================
# 5) TÓM TẮT  (summarize)
# ===========================================================================
def ollama_available():
    """Kiểm tra Ollama có sẵn không (cache kết quả)."""
    global _ollama_ok
    if _ollama_ok is not None:
        return _ollama_ok
    try:
        import ollama
        ollama.list()  # ném lỗi nếu server không chạy
        _ollama_ok = True
    except Exception as exc:
        logger.warning("Ollama không khả dụng (%s) ⇒ sẽ dùng tóm tắt extractive.", exc)
        _ollama_ok = False
    return _ollama_ok


def _chunk_text(text, size):
    """Chia text thành các khối ~size ký tự, cắt theo dòng để không gãy giữa câu."""
    chunks, current = [], ""
    for line in text.splitlines():
        if len(current) + len(line) + 1 > size and current:
            chunks.append(current)
            current = ""
        current += line + "\n"
    if current.strip():
        chunks.append(current)
    return chunks


def _ollama_chat(prompt):
    """Gọi 1 lượt chat tới Ollama, trả về nội dung trả lời."""
    import ollama
    resp = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.3},
    )
    return resp["message"]["content"].strip()


def summarize_with_ollama(text, lang_name):
    """
    Tóm tắt bằng LLM local qua Ollama, viết bằng đúng ngôn ngữ gốc.
    Với bản ghi dài: map-reduce (tóm tắt từng phần rồi tóm tắt lại tổng hợp).
    """
    MAX_CHARS = 16000  # ngưỡng mỗi lần gọi (qwen2.5 ~32k context) — ít lượt gọi hơn cho file dài

    if len(text) <= MAX_CHARS:
        prompt = (
            f"Bạn là trợ lý tóm tắt chuyên nghiệp. Hãy viết bản tóm tắt BẰNG {lang_name} "
            "cho nội dung ghi âm bên dưới. Bao gồm: (1) tóm tắt tổng quan ngắn gọn, "
            "(2) các điểm chính dạng gạch đầu dòng, (3) quyết định/việc cần làm nếu có. "
            "Chỉ trả về bản tóm tắt, không thêm lời dẫn.\n\n--- NỘI DUNG ---\n"
            f"{text}\n--- HẾT ---"
        )
        return _ollama_chat(prompt)

    # Map: tóm tắt từng phần
    logger.info("Nội dung dài (%d ký tự) ⇒ tóm tắt theo nhiều phần.", len(text))
    partials = []
    for i, chunk in enumerate(_chunk_text(text, MAX_CHARS), 1):
        prompt = (
            f"Tóm tắt ngắn gọn BẰNG {lang_name} phần {i} của một bản ghi âm dài, "
            "giữ lại các ý chính và chi tiết quan trọng:\n\n"
            f"{chunk}"
        )
        partials.append(_ollama_chat(prompt))

    # Reduce: tóm tắt tổng hợp từ các bản tóm tắt phần
    combined = "\n\n".join(partials)
    prompt = (
        f"Dưới đây là các bản tóm tắt từng phần của một bản ghi âm. Hãy tổng hợp thành "
        f"MỘT bản tóm tắt hoàn chỉnh, mạch lạc BẰNG {lang_name}, gồm: tóm tắt tổng quan, "
        "các điểm chính (gạch đầu dòng), và quyết định/việc cần làm nếu có.\n\n"
        f"{combined}"
    )
    return _ollama_chat(prompt)


def summarize_extractive(text, max_sentences=7):
    """
    Tóm tắt extractive đơn giản (fallback khi không có Ollama):
    chấm điểm câu theo tần suất từ rồi chọn các câu điểm cao, giữ nguyên thứ tự.
    Không cần API trả phí.
    """
    # Tách câu cho cả chữ Latin (vi/en) lẫn CJK (zh/ko)
    sentences = [s.strip() for s in re.split(r"(?<=[\.\!\?。！？…])\s+|\n+", text) if s.strip()]
    if len(sentences) <= max_sentences:
        return text.strip()

    # Tần suất từ (\w bắt cả ký tự tiếng Việt có dấu và ký tự CJK)
    words = re.findall(r"\w+", text.lower())
    freq = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1

    scored = []
    for idx, sent in enumerate(sentences):
        tokens = re.findall(r"\w+", sent.lower())
        if not tokens:
            continue
        score = sum(freq.get(t, 0) for t in tokens) / len(tokens)
        scored.append((score, idx, sent))

    top = sorted(scored, key=lambda x: x[0], reverse=True)[:max_sentences]
    top_sorted = [s for _, _, s in sorted(top, key=lambda x: x[1])]
    return " ".join(top_sorted)


def summarize(text, language_code):
    """Tóm tắt nội dung; ưu tiên Ollama, fallback extractive nếu cần."""
    if not text.strip():
        return "(Không có nội dung để tóm tắt)"

    lang_name = SUMMARY_LANG_NAME.get(language_code, "ngôn ngữ gốc của bản ghi")

    if ollama_available():
        try:
            return summarize_with_ollama(text, lang_name)
        except Exception as exc:
            logger.warning("Ollama tóm tắt lỗi (%s) ⇒ chuyển sang extractive.", exc)
            gr.Warning(f"Không tóm tắt được bằng Ollama ({exc}). Dùng tóm tắt extractive đơn giản.")

    return summarize_extractive(text)


# ===========================================================================
# 6) XUẤT FILE .TXT  (build_txt_output)
# ===========================================================================
def build_txt_output(state, show_timestamp):
    """
    Dựng file .txt gồm 2 phần [TRANSCRIPT] và [TÓM TẮT], trả về đường dẫn file.
    Tên file = <tên audio gốc>_<timestamp xử lý>.txt
    """
    transcript = format_transcript(state["segments"], show_timestamp, state["diarized"])
    lang_label = SUMMARY_LANG_NAME.get(state["language"], state["language"])

    lines = [
        "=" * 64,
        "KẾT QUẢ XỬ LÝ GHI ÂM",
        f"File gốc      : {state['audio_name']}",
        f"Ngôn ngữ      : {lang_label}",
        f"Phân biệt nói : {'Có' if state['diarized'] else 'Không'}",
        f"Hiện timestamp: {'Có' if show_timestamp else 'Không'}",
        f"Thời điểm xử lý: {state['processed_at']}",
        "=" * 64,
        "",
        "[TRANSCRIPT]",
        transcript,
        "",
        "[TÓM TẮT]",
        state["summary"],
        "",
    ]
    content = "\n".join(lines)

    out_dir = Path(tempfile.gettempdir()) / "voctiv_stt_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(state["audio_name"]).stem
    file_path = out_dir / f"{stem}_{state['processed_stamp']}.txt"
    file_path.write_text(content, encoding="utf-8")
    logger.info("Đã ghi file kết quả: %s", file_path)
    return str(file_path)


# ===========================================================================
# HÀM XỬ LÝ CHÍNH (gắn vào nút "Bắt đầu xử lý")
# ===========================================================================
def process_audio(file_path, ui_lang, mode, enable_diarization, use_phowhisper,
                  show_timestamp, min_spk, max_spk, progress=gr.Progress()):
    """
    Toàn bộ pipeline: validate → load audio → transcribe → align → diarize →
    summarize → dựng transcript + file .txt.

    Trả về (theo đúng thứ tự output của UI):
      transcript_text, summary_text, download_path, state
    """
    t_start = time.time()

    # --- Kiểm tra đầu vào ---
    if not file_path:
        raise gr.Error("Vui lòng tải lên một file ghi âm trước khi xử lý.")
    path = Path(file_path)
    if not path.exists():
        raise gr.Error("Không tìm thấy file đã tải lên. Vui lòng thử lại.")
    if path.suffix.lower() not in SUPPORTED_EXTS:
        raise gr.Error(
            f"Định dạng '{path.suffix}' không được hỗ trợ. "
            f"Hỗ trợ: {', '.join(sorted(SUPPORTED_EXTS))}"
        )

    device, compute_type = get_device_and_compute_type()
    logger.info("===== BẮT ĐẦU XỬ LÝ: %s =====", path.name)
    logger.info("Thiết bị: %s | compute_type=%s", device, compute_type)

    language_code = UI_LANG_TO_CODE.get(ui_lang, None)
    model_name, beam_size, batch_size = PROCESSING_MODES.get(mode, PROCESSING_MODES[DEFAULT_MODE])
    logger.info("Chế độ: %s | model=%s beam=%d batch=%d threads=%d",
                mode, model_name, beam_size, batch_size, CPU_THREADS)
    min_speakers = _coerce_speaker_count(min_spk)
    max_speakers = _coerce_speaker_count(max_spk)
    if min_speakers and max_speakers and min_speakers > max_speakers:
        gr.Warning("Số người nói tối thiểu > tối đa ⇒ đã hoán đổi cho hợp lệ.")
        min_speakers, max_speakers = max_speakers, min_speakers

    try:
        # --- Nạp audio ---
        progress(0.05, desc="Đang đọc file audio...")
        try:
            audio = whisperx.load_audio(str(path))
        except Exception as exc:
            raise gr.Error(
                f"Không đọc được file audio. Hãy chắc chắn đã cài ffmpeg. Chi tiết: {exc}"
            )
        duration = len(audio) / SAMPLE_RATE
        logger.info("Thời lượng audio: %.1fs (%s)", duration, seconds_to_hms(duration))

        # --- Phiên âm (STT) ---
        progress(0.15, desc=f"Đang phiên âm bằng {model_name} (file dài có thể mất nhiều phút)...")
        result, detected_lang, engine = run_transcription(
            audio, language_code, use_phowhisper, duration, model_name, beam_size, batch_size
        )
        logger.info("Ngôn ngữ phát hiện: %s | engine: %s", detected_lang, engine)

        # --- Căn chỉnh timestamp ---
        progress(0.50, desc="Đang căn chỉnh timestamp...")
        result, aligned = align_result(result, detected_lang, audio)

        # --- Phân biệt người nói ---
        diarized = False
        if enable_diarization:
            progress(0.70, desc="Đang phân biệt người nói...")
            diarized, result = diarize(audio, result, min_speakers, max_speakers, aligned)

        # --- Chuẩn hóa segments ---
        segments, n_speakers = build_segments(result.get("segments", []), diarized)
        logger.info("Số người nói: %s",
                    n_speakers if diarized else "N/A (diarization tắt)")

        # --- Tóm tắt ---
        progress(0.85, desc="Đang tóm tắt nội dung...")
        text_for_summary = "\n".join(
            (f"{s['speaker']}: {s['text']}" if (diarized and s["speaker"]) else s["text"])
            for s in segments
        )
        summary = summarize(text_for_summary, detected_lang)

        # --- Đóng gói trạng thái ---
        now = datetime.datetime.now()
        state = {
            "segments": segments,
            "summary": summary,
            "language": detected_lang,
            "audio_name": path.name,
            "diarized": diarized,
            "processed_at": now.strftime("%Y-%m-%d %H:%M:%S"),
            "processed_stamp": now.strftime("%Y%m%d_%H%M%S"),
        }

        # --- Dựng transcript hiển thị + file tải về ---
        transcript_text = format_transcript(segments, show_timestamp, diarized)
        progress(0.95, desc="Đang tạo file kết quả...")
        download_path = build_txt_output(state, show_timestamp)

        elapsed = time.time() - t_start
        rtf = elapsed / duration if duration else 0
        logger.info("Thời gian xử lý: %.1fs (RTF=%.2fx, model=%s)", elapsed, rtf, model_name)
        logger.info("===== HOÀN TẤT =====")
        progress(1.0, desc="Hoàn tất!")

        return transcript_text, summary, download_path, state

    except gr.Error:
        raise  # lỗi đã có thông báo rõ ràng → giữ nguyên
    except Exception as exc:
        logger.exception("Lỗi không xác định khi xử lý")
        raise gr.Error(f"Đã xảy ra lỗi trong quá trình xử lý: {exc}")


def rerender_on_toggle(state, show_timestamp):
    """Khi bật/tắt công tắc timestamp: dựng lại transcript + file .txt từ state đã lưu."""
    if not state:
        return gr.update(), gr.update()
    transcript_text = format_transcript(state["segments"], show_timestamp, state["diarized"])
    download_path = build_txt_output(state, show_timestamp)
    return transcript_text, download_path


# ===========================================================================
# GIAO DIỆN GRADIO  (build_ui)
# ===========================================================================
def _status_markdown():
    """Tạo dòng trạng thái hệ thống hiển thị trên đầu giao diện."""
    device, compute_type = get_device_and_compute_type()
    hf = "✅ đã thiết lập" if HF_TOKEN else "❌ chưa có (phân biệt người nói sẽ bị tắt)"
    if ollama_available():
        ol = f"✅ sẵn sàng (model: {OLLAMA_MODEL})"
    else:
        ol = "❌ không kết nối được (sẽ dùng tóm tắt extractive)"
    diar = "✅" if DiarizationPipeline is not None else "❌ (thiếu pyannote.audio)"
    return (
        f"**Trạng thái hệ thống** &nbsp;|&nbsp; "
        f"Thiết bị: `{device}` ({compute_type}, {CPU_THREADS} luồng) &nbsp;|&nbsp; "
        f"HF_TOKEN: {hf} &nbsp;|&nbsp; "
        f"Diarization: {diar} &nbsp;|&nbsp; "
        f"Ollama: {ol}"
    )


def build_ui():
    """Dựng và trả về ứng dụng Gradio."""
    with gr.Blocks(title="Voctiv STT — Trích xuất & Tóm tắt ghi âm") as demo:
        gr.Markdown("# 🎙️ Trích xuất – Phân biệt người nói – Tóm tắt ghi âm")
        gr.Markdown(
            "Tải lên file ghi âm để **phiên âm (STT)**, **phân biệt người nói**, "
            "**timestamp từng câu** và **tóm tắt** tự động (Việt/Hàn/Anh/Trung)."
        )
        gr.Markdown(_status_markdown())

        # gr.State giữ kết quả đã xử lý để công tắc timestamp dựng lại tức thì
        state = gr.State(None)

        with gr.Row():
            # -------- CỘT TRÁI: ĐẦU VÀO & TÙY CHỌN --------
            with gr.Column(scale=1):
                audio_in = gr.File(
                    label="🎵 Kéo-thả hoặc chọn file audio (.mp3 .wav .m4a .flac .ogg)",
                    file_count="single",
                    file_types=[".mp3", ".wav", ".m4a", ".flac", ".ogg"],
                    type="filepath",
                )
                lang_dd = gr.Dropdown(
                    label="🌐 Ngôn ngữ",
                    choices=list(UI_LANG_TO_CODE.keys()),
                    value="Tự động (auto-detect)",
                )
                mode_dd = gr.Dropdown(
                    label="🎚️ Chế độ (tốc độ ↔ độ chính xác)",
                    choices=list(PROCESSING_MODES.keys()),
                    value=DEFAULT_MODE,
                    info="Máy không có GPU nên file dài xử lý lâu. 'turbo' là cân bằng tốt nhất; "
                         "chọn medium/small để nhanh hơn (kém chính xác hơn).",
                )
                with gr.Row():
                    diar_cb = gr.Checkbox(label="👥 Phân biệt người nói", value=True)
                    pho_cb = gr.Checkbox(label="🇻🇳 Tối ưu tiếng Việt (PhoWhisper)", value=False)
                # Công tắc timestamp — MẶC ĐỊNH ẨN (value=False)
                show_ts_cb = gr.Checkbox(label="⏱️ Hiện timestamp", value=False)

                with gr.Accordion("⚙️ Tùy chọn nâng cao — số người nói", open=False):
                    with gr.Row():
                        min_spk = gr.Number(label="Tối thiểu (0 = tự động)", value=0,
                                            precision=0, minimum=0)
                        max_spk = gr.Number(label="Tối đa (0 = tự động)", value=0,
                                            precision=0, minimum=0)

                run_btn = gr.Button("🚀 Bắt đầu xử lý", variant="primary", size="lg")

            # -------- CỘT PHẢI: KẾT QUẢ --------
            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.Tab("📝 Transcript"):
                        transcript_out = gr.Textbox(
                            label="Nội dung phiên âm",
                            lines=22,
                            placeholder="Kết quả phiên âm sẽ hiển thị tại đây...",
                        )
                    with gr.Tab("🧾 Tóm tắt"):
                        summary_out = gr.Markdown("*Bản tóm tắt sẽ hiển thị tại đây...*")
                download_btn = gr.DownloadButton("⬇️ Tải file .txt kết quả", variant="secondary")

        # -------- KẾT NỐI SỰ KIỆN --------
        run_btn.click(
            fn=process_audio,
            inputs=[audio_in, lang_dd, mode_dd, diar_cb, pho_cb, show_ts_cb, min_spk, max_spk],
            outputs=[transcript_out, summary_out, download_btn, state],
            concurrency_limit=1,  # tránh chạy song song gây quá tải GPU/RAM
        )
        # Bật/tắt timestamp → dựng lại transcript + file tải về (không xử lý lại audio)
        show_ts_cb.change(
            fn=rerender_on_toggle,
            inputs=[state, show_ts_cb],
            outputs=[transcript_out, download_btn],
        )

    return demo


# ===========================================================================
# ĐIỂM VÀO
# ===========================================================================
if __name__ == "__main__":
    logger.info("Khởi động Voctiv STT...")
    demo = build_ui()
    demo.queue()  # bật hàng đợi để thanh tiến trình hoạt động
    demo.launch(inbrowser=True, theme=gr.themes.Soft())
