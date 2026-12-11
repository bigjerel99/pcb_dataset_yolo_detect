from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "best.pt"
METRICS_PATH = APP_DIR / "metrics.json"
SAMPLES_DIR = APP_DIR / "samples"
IMAGE_SIZE = 1024
MAX_BATCH_IMAGES = 40
DETECTION_COLUMNS = ["image", "class", "confidence", "x1", "y1", "x2", "y2"]

st.set_page_config(page_title="PCB 결함 탐지", page_icon="🔎", layout="wide")

if not MODEL_PATH.is_file():
    st.error(f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}")
    st.stop()
if not METRICS_PATH.is_file():
    st.error(f"평가 지표 파일을 찾을 수 없습니다: {METRICS_PATH}")
    st.stop()

metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
sample_paths = sorted(SAMPLES_DIR.glob("*.jpg"))


@st.cache_resource
def load_model() -> YOLO:
    return YOLO(str(MODEL_PATH))


def class_name_for(result, class_id: int) -> str:
    names = result.names
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    return str(names[class_id])


def predict_image(model: YOLO, image: Image.Image, confidence: float):
    started = time.perf_counter()
    results = model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=confidence,
        device="cpu",
        verbose=False,
    )
    if not results:
        raise RuntimeError("모델에서 예측 결과를 반환하지 않았습니다.")

    result = results[0]
    detections = []
    if result.boxes is not None:
        boxes = result.boxes
        coords = boxes.xyxy.cpu().tolist()
        class_ids = boxes.cls.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        for box, class_id, score in zip(coords, class_ids, confidences):
            x1, y1, x2, y2 = box
            detections.append(
                {
                    "class": class_name_for(result, int(class_id)),
                    "confidence": round(float(score), 3),
                    "x1": round(x1, 1),
                    "y1": round(y1, 1),
                    "x2": round(x2, 1),
                    "y2": round(y2, 1),
                }
            )

    elapsed = time.perf_counter() - started
    annotated_rgb = result.plot()[:, :, ::-1].copy()
    return result, detections, annotated_rgb, elapsed


def image_source(source: Path | bytes) -> Image.Image:
    if isinstance(source, Path):
        return Image.open(source).convert("RGB")
    return Image.open(io.BytesIO(source)).convert("RGB")


def safe_filename(name: str) -> str:
    return Path(name.replace("\\", "/")).name


st.title("PCB 6종 결함 탐지")
st.caption(
    "YOLO11n 객체 탐지 · 추론은 CPU에서 실행됩니다. "
    "업로드한 이미지는 앱이 실행되는 서버로 전송되어 처리됩니다."
)

confidence = st.sidebar.slider(
    "검출 신뢰도 임계값",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05,
    help="값을 낮추면 더 많은 후보를 표시하고, 오검출도 늘어날 수 있습니다.",
)
st.sidebar.caption(f"모델 입력 크기: {IMAGE_SIZE} × {IMAGE_SIZE}")

test_metrics = metrics["test"]
metric_columns = st.columns(4)
metric_columns[0].metric("Test mAP50", f"{test_metrics['map50']:.3f}")
metric_columns[1].metric("Test mAP50–95", f"{test_metrics['map50_95']:.3f}")
metric_columns[2].metric("정밀도", f"{test_metrics['precision']:.3f}")
metric_columns[3].metric("재현율", f"{test_metrics['recall']:.3f}")
st.caption(
    f"독립 test set {sum(1 for _ in (APP_DIR / 'samples').glob('*.jpg'))}장 예시 포함 · "
    f"학습 {metrics['epochs_completed']}/{metrics['epochs_requested']} epoch · "
    "학습 시 최고 성능 epoch "
    f"{metrics['best_epoch']}"
)

single_tab, batch_tab, detail_tab = st.tabs(
    ["① 이미지 검사", "② 일괄 검사", "③ 성능·사용 안내"]
)

with single_tab:
    input_mode = st.radio(
        "이미지 선택 방법",
        ["예제 이미지", "이미지 업로드"],
        horizontal=True,
        key="single_input_mode",
    )
    selected_image = None
    image_label = ""

    if input_mode == "예제 이미지":
        if not sample_paths:
            st.warning("예제 이미지가 없습니다. 이미지 업로드를 선택해 주세요.")
        else:
            selected_path = st.selectbox(
                "test set 예제 (6개 결함 클래스별 6장)",
                sample_paths,
                format_func=lambda path: path.name,
                key="single_sample",
            )
            selected_image = image_source(selected_path)
            image_label = selected_path.name
    else:
        uploaded_image = st.file_uploader(
            "PCB 이미지 선택",
            type=["jpg", "jpeg", "png"],
            key="single_upload",
        )
        if uploaded_image is not None:
            selected_image = Image.open(uploaded_image).convert("RGB")
            image_label = uploaded_image.name

    if selected_image is not None:
        st.image(selected_image, caption=f"입력 이미지: {image_label}", use_container_width=True)
        if st.button("결함 검사", type="primary", key="single_predict"):
            with st.spinner("모델이 이미지를 검사하고 있습니다..."):
                model = load_model()
                result, detections, annotated, elapsed = predict_image(
                    model, selected_image, confidence
                )

            result_columns = st.columns([1.2, 1])
            result_columns[0].image(
                annotated, caption="검출 결과", use_container_width=True
            )
            result_columns[1].metric("검출 수", len(detections))
            result_columns[1].metric("처리 시간", f"{elapsed:.2f}초")
            if detections:
                result_columns[1].dataframe(
                    pd.DataFrame(detections), hide_index=True, use_container_width=True
                )
            else:
                result_columns[1].info(
                    "현재 신뢰도 기준 이상으로 검출된 결함이 없습니다. "
                    "정상 제품임을 보증하는 판정은 아닙니다."
                )

with batch_tab:
    batch_mode = st.radio(
        "검사할 이미지 선택 방법",
        ["예제 이미지 선택", "이미지 여러 장 업로드"],
        horizontal=True,
        key="batch_input_mode",
    )
    batch_sources: list[tuple[str, Path | bytes]] = []

    if batch_mode == "예제 이미지 선택":
        selected_samples = st.multiselect(
            "검사할 예제 이미지 (최대 40장)",
            sample_paths,
            format_func=lambda path: path.name,
            max_selections=MAX_BATCH_IMAGES,
            key="batch_samples",
        )
        batch_sources = [(path.name, path) for path in selected_samples]
    else:
        uploaded_images = st.file_uploader(
            "JPG 또는 PNG 이미지 선택",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="batch_uploads",
        )
        batch_sources = [
            (uploaded.name, uploaded.getvalue()) for uploaded in uploaded_images
        ]

    st.caption(f"한 번에 최대 {MAX_BATCH_IMAGES}장까지 처리합니다.")
    if len(batch_sources) > MAX_BATCH_IMAGES:
        st.error(f"이미지는 최대 {MAX_BATCH_IMAGES}장까지 선택할 수 있습니다.")
    elif batch_sources and st.button(
        "일괄 검사 시작", type="primary", key="batch_predict"
    ):
        model = load_model()
        progress = st.progress(0.0, text="검사 준비 중")
        rows = []
        previews = []
        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for index, (filename, source) in enumerate(batch_sources, start=1):
                image = image_source(source)
                result, detections, annotated, _ = predict_image(
                    model, image, confidence
                )
                safe_name = safe_filename(filename)
                if detections:
                    for detection in detections:
                        rows.append({"image": safe_name, **detection})
                else:
                    rows.append(
                        {
                            "image": safe_name,
                            "class": "검출 없음",
                            "confidence": None,
                            "x1": None,
                            "y1": None,
                            "x2": None,
                            "y2": None,
                        }
                    )

                encoded_image = io.BytesIO()
                Image.fromarray(annotated).save(encoded_image, format="JPEG", quality=90)
                archive.writestr(
                    f"images/{index:03d}_{Path(safe_name).stem}.jpg",
                    encoded_image.getvalue(),
                )
                if len(previews) < 6:
                    previews.append((annotated, safe_name, len(detections)))
                progress.progress(
                    index / len(batch_sources),
                    text=f"{index}/{len(batch_sources)}장 검사 완료",
                )

            results_frame = pd.DataFrame(rows, columns=DETECTION_COLUMNS)
            csv_data = results_frame.to_csv(index=False).encode("utf-8-sig")
            archive.writestr("results.csv", csv_data)

        detection_count = sum(
            1 for row in rows if row["class"] != "검출 없음"
        )
        st.success(
            f"{len(batch_sources)}장 검사 완료 · 결함 검출 {detection_count}건"
        )
        st.dataframe(results_frame, hide_index=True, use_container_width=True)

        download_columns = st.columns(2)
        download_columns[0].download_button(
            "CSV 결과 다운로드",
            data=csv_data,
            file_name="pcb_detection_results.csv",
            mime="text/csv",
        )
        download_columns[1].download_button(
            "검출 이미지와 CSV ZIP 다운로드",
            data=zip_buffer.getvalue(),
            file_name="pcb_detection_results.zip",
            mime="application/zip",
        )

        st.subheader("결과 이미지 미리보기 (최대 6장)")
        preview_columns = st.columns(3)
        for index, (annotated, filename, count) in enumerate(previews):
            preview_columns[index % 3].image(
                annotated,
                caption=f"{filename} · 검출 {count}건",
                use_container_width=True,
            )
    elif not batch_sources:
        st.info("예제 이미지를 선택하거나 업로드해 주세요.")

with detail_tab:
    st.write(
        "아래 수치는 모델 학습에 사용하지 않은 원판(test split) 이미지에서 측정했습니다."
    )
    per_class = pd.DataFrame.from_dict(
        test_metrics["per_class"], orient="index"
    ).rename(
        columns={
            "precision": "정밀도",
            "recall": "재현율",
            "ap50": "AP50",
            "ap50_95": "AP50–95",
        }
    )
    st.dataframe(per_class.style.format("{:.3f}"), use_container_width=True)
    st.caption(
        f"학습 시간 {metrics['train_minutes']:.1f}분 · "
        f"입력 크기 {metrics['imgsz']}px · "
        f"학습 결과: {metrics['epochs_completed']}/{metrics['epochs_requested']} epoch"
    )
    st.warning(
        "이 모델은 missing_hole, mouse_bite, open_circuit, short, spur, "
        "spurious_copper 결함의 객체 탐지 모델입니다. 정상 이미지 클래스로 학습한 "
        "분류기가 아니므로, 검출 결과가 없다는 이유만으로 정상 판정을 내리지 마세요."
    )
