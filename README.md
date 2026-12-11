# PCB 결함 탐지 Streamlit 앱

YOLO11n으로 PCB 이미지의 6개 결함 클래스를 탐지하는 교육용 데모입니다.
단일 이미지 검사, 여러 이미지 일괄 검사, CSV/ZIP 다운로드를 제공합니다.

## 구성

- `app.py`: Streamlit 앱
- `models/best.pt`: 학습된 YOLO11n 모델
- `samples/`: test split에서 클래스별 6장씩 고른 예제 이미지 36장
- `metrics.json`: 검증 및 시험 성능 지표
- `requirements.txt`: 앱 실행 의존성

원본 학습 데이터와 전체 변환 데이터셋은 포함하지 않습니다. 앱의 추론에는
`models/best.pt`만 필요합니다.

## 로컬 실행

이 폴더를 프로젝트 루트로 열고 다음을 실행합니다.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

앱은 CPU에서 실행되도록 설정되어 있습니다. Community Cloud에는 로컬 PC의
GPU가 연결되지 않으므로, 배포 환경에서 처리 속도가 달라질 수 있습니다.

## Streamlit Community Cloud 배포

이 폴더를 GitHub 저장소의 루트로 올린 뒤 Streamlit Community Cloud에서
저장소를 연결하고 `app.py`를 메인 파일로 지정합니다. 저장소에 `requirements.txt`
와 `models/best.pt`가 포함되어 있어야 합니다.

예제 이미지는 별도의 데이터셋 복사본이 아니라 test split의 36장입니다.
공개 저장소로 올리기 전에는 원본 데이터셋의 배포·재사용 조건을 확인하세요.

## 모델 범위

모델은 결함 bounding box를 예측합니다. 픽셀 단위 세그멘테이션, 이상탐지,
실시간 카메라, 레시피 정렬은 지원하지 않습니다. 학습 데이터에 정상 클래스가
없으므로 “검출 없음”은 정상 판정의 의미가 아닙니다.
