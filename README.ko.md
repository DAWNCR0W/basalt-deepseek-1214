# Basalt for DeepSeek V4.1 Flash 1214

[English](./README.md) · [Model](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt) · [Engine](https://github.com/DAWNCR0W/basalt-deepseek-1214) · [Windows x64](https://github.com/DAWNCR0W/basalt-deepseek-1214/releases/tag/v0.8.0-ds1214.3) · [Benchmark data](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt/blob/main/benchmarks.json)

[jesdga95/basalt 0.8.0](https://github.com/jesdga95/basalt/tree/bb70ebecd4fa0a0413aceaa42922f36b3fe810b7)의 [`bb70ebecd4fa0a0413aceaa42922f36b3fe810b7`](https://github.com/jesdga95/basalt/tree/bb70ebecd4fa0a0413aceaa42922f36b3fe810b7) 커밋에서 포크했습니다. **[dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt)**의 파일 구조에 맞춰 CUDA 커널, 전문가 로더, 프롬프트 스케줄러와 응답 처리를 함께 수정했습니다. Windows 실행 파일은 SM 120 GPU 한 장을 대상으로 빌드했습니다. [기존 Basalt 문서](README.upstream.md)도 보존했습니다.

## 응답 안정성 개선 · v0.8.0-ds1214.3

**기존 사용자는 [Windows x64 엔진 ZIP](https://github.com/DAWNCR0W/basalt-deepseek-1214/releases/tag/v0.8.0-ds1214.3)을 새 폴더에 풀고 기존 모델 폴더를 지정하세요.** 실행 파일과 Python 서버 코드가 함께 변경됐습니다. 모델 본체, 전문가 파일, 순위 프로필, 이미지 프로젝터는 그대로 사용합니다. 기본값은 RAM 상주 예산 41GiB, 3슬롯, 슬롯당 262,144토큰입니다. 실행 옵션으로 조정할 수 있습니다.

- **도구 호출**　완료된 호출의 인자와 결과를 함께 확인합니다. 같은 조회가 순환하면 중복만 걸러내고, 결과가 바뀌거나 정상적으로 대기하는 작업은 계속합니다.
- **추론과 답변**　짧은 생각이나 유사 문장이 되풀이되는지 검사합니다. 반복이 확인되면 아직 전송하지 않은 구간만 걷어내고 남은 예산 안에서 한 번 교정을 시도합니다. 반복 교정 시에만 반복 페널티를 높입니다. 이미 전송한 내용은 되돌릴 수 없습니다.
- **언어 유지**　짧은 후속 요청과 로그에서도 이전 한국어 요청을 참고합니다. 일반 문장에서 갑작스러운 외국어 전환과 이모지 연속 출력을 감지하며 코드, 인용, 번역과 구조화된 출력에는 예외를 둡니다.
- **출력 한도**　중복 호출을 교정하는 내부 지시는 컨텍스트에 포함합니다. 사용자가 지정한 출력 예산에서는 생성한 토큰만 차감합니다. 실제 한도에 도달하면 여전히 길이 제한으로 종료됩니다.

**검증 범위**　실제 1214 토크나이저와 모의 생성기로 Chat Completions, Responses, Messages의 스트리밍과 일반 응답을 검사했습니다. 교정 90건, API 동작 111건, 번역·코드·도구 보존 18건이 통과했습니다. 감지에는 오탐과 누락이 있을 수 있고 교정 시 응답 시간이 늘어날 수 있습니다. 이번 버전의 실제 모델 반복률, 언어 혼용률, PP·TG는 아직 측정하지 않았습니다. 아래 속도와 품질 수치는 이전 버전 기록입니다.

## 이미지 입력 · v0.8.0-ds1214.2

**기존 사용자**는 [새 Windows 엔진](https://github.com/DAWNCR0W/basalt-deepseek-1214/releases/tag/v0.8.0-ds1214.3)을 받고 기존 `.basalt`, `.basalt.experts`, `.prof` 파일을 새 실행기의 `models` 폴더에 그대로 두세요. 여기에 [BF16 비전 파일 972MB](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt/resolve/main/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-3bebb5f2e-ACQH58F.basalt.mmproj.gguf)만 추가하면 됩니다. 네 파일의 합계는 120.57GB입니다. 처음 설치한다면 아래 **실행 방법**을 따르세요.

~~~powershell
uvx --from huggingface_hub hf download dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt "DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-3bebb5f2e-ACQH58F.basalt.mmproj.gguf" --local-dir models
uv run --frozen python run_1214.py --check
~~~

기본값은 `--vision dynamic`입니다. 시작 시 [Unsloth BF16 비전 파일](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/mmproj-BF16.gguf)의 SHA-256을 확인하고, [엔진](https://github.com/DAWNCR0W/basalt-deepseek-1214/blob/v0.8.0-ds1214.3/src/models/deepseek41/vision_companion.hpp)은 이미지가 들어올 때 GPU에 인코더를 올립니다. 인코딩이 끝나면 비전 가중치와 임시 버퍼를 해제합니다. 텍스트 요청에는 기존 가중치, CUDA 커널과 입력 처리 설정을 유지했습니다. 이미지 한 장은 컨텍스트를 최대 1,024토큰 사용합니다. 처리 시간이 늘거나 전문가 캐시 일부를 비울 수 있습니다. `--vision off`로 실행하면 기존 세 파일만 사용합니다.

**ds1214.2의 RTX 5090 설치본**에서 3슬롯·슬롯당 262,144토큰으로 확인했습니다. 색 이름을 알려주지 않고 왼쪽부터 읽게 했을 때 Chat Completions는 ‘파랑, 노랑, 빨강’, Responses는 다른 PNG에서 ‘빨강, 초록, 파랑’을 맞혔습니다. 직후 텍스트로 요청한 17 × 23도 391로 답했습니다. 이번 확인 범위는 기본 이미지 입력입니다. OCR 정확도, 복잡한 이미지 추론 품질, 장문 PP·TG 변화량은 측정하지 않았습니다.

## 이전 텍스트 배포본 실사용 속도 · v0.8.0-ds1214.1

**입력 약 6.1만 토큰의 캐시 미사용 요청 2건에서 PP 8,164~8,889, TG 54.5~114.9토큰/초**를 기록했습니다. TC7S8-1280 / ACQH58F 모델과 **마지막 추론 패치가 적용된 설치본**에서 측정했습니다. 이전 .1 Windows 배포 파일은 진단용 경로 세 곳을 줄였으며 네이티브 실행 코드는 동일합니다. RTX 5090, Ryzen 9 9950X3D, 3슬롯·슬롯당 262,144토큰, FP8 KV, spec 3 조건입니다.

| 입력 토큰 | 생성 토큰 | PP 입력 처리(토큰/초) | TG 생성(토큰/초) |
|---:|---:|---:|---:|
| 178 | 1,004 | — | 62.8 |
| 10,786 | 396 | 2,400 | 30.9 |
| 61,064 | 266 | 8,889 | 54.5 |
| 61,224 | 1,791 | 8,164 | 114.9 |

표는 이 표본에서 입력 캐시를 사용하지 않고 정상 완료한 4건 전부입니다. 대시는 서버에서 PP를 기록하지 않은 경우입니다. 두 번의 서버 실행에서 집계한 19건 중 17건이 정상 완료됐습니다. 접두사 캐시를 재사용한 나머지 13건의 TG 중앙값은 **103.1토큰/초**(49.4~138.7)였습니다. 취소된 2건은 집계에서 제외했습니다. TG에는 추론과 채택된 추측 토큰이 포함됩니다. 답변 길이·내용·추측 적중률·동시 부하가 서로 다릅니다. 3슬롯이 설정돼 있어도 세 요청이 항상 동시에 생성된 것은 아닙니다.

최종 패치 후 M141과 동일 입력으로 비교한 기록이나 256K 속도 기록은 없습니다. 아래의 배율과 한도 근접 시험은 이전 빌드의 결과입니다. [수치 데이터](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt/blob/main/benchmarks.json)

## 실행 방법

[Windows 배포본](https://github.com/DAWNCR0W/basalt-deepseek-1214/releases/tag/v0.8.0-ds1214.3)의 압축을 풀고 그 폴더에서 실행합니다. [uv](https://docs.astral.sh/uv/getting-started/installation/), CUDA 13 지원 NVIDIA 드라이버, CUDA 13 cuBLAS, x64 MSVC 런타임을 설치하세요. `cublas64_13.dll`과 `cublasLt64_13.dll`은 실행 파일 옆이나 PATH에 있어야 합니다. 압축 파일에는 모델, 파이썬 환경, NVIDIA DLL을 포함하지 않았습니다. SSD에 모델용 121GB 외에 다운로드와 실행을 위한 여유 공간을 확보하세요.

~~~powershell
uv sync --frozen --python 3.12
uvx --from huggingface_hub hf download dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt --local-dir models
uv run --frozen python run_1214.py --check
uv run --frozen python run_1214.py --slots 3 --context 262144
~~~

**3슬롯 × 262,144토큰은 기본값입니다.** 한 세션에 128K를 쓰려면 `--slots 1 --context 131072`를 지정합니다. 서버에 요청할 수 있는 슬롯 수는 1~64개이고 모델의 슬롯당 컨텍스트 범위는 1,024~1,048,576토큰입니다. 입력·추론·최종 답변이 이 공간을 공유합니다. KV 캐시는 필요에 따라 늘어나고, 메모리가 부족하면 슬롯이 줄거나 시작이 거부될 수 있습니다. 1M 실제 추론과 64개 동시 실행은 측정하지 않았습니다.

기본 주소는 `http://127.0.0.1:8080/v1`, 모델 ID는 `deepseek-1214`입니다. `--port`, `--resident-gib`(기본 41), `--api-key-file`로 변경할 수 있습니다. 키를 지정하지 않으면 로컬 클라이언트는 인증 없이 접속합니다. 키 파일은 저장소 밖에 두세요. 실행기는 엔진에 동봉한 프로필을 읽어 절대 경로를 전달합니다. 본체, 전문가, 순위, BF16 비전 파일은 이름을 유지하고 같은 폴더에 두세요.

### PNG 보내기

서버를 먼저 실행하세요. 아래 예시는 공개 실행기의 기본 로컬 주소와 모델 이름을 사용하며 인증 키가 없는 환경을 가정합니다. 인증을 켰다면 Authorization 헤더에 Bearer 토큰을 넣으세요. Chat Completions에서는 `image_url` 안의 `url`에, Responses에서는 아래처럼 `input_image`의 `image_url`에 데이터 URL을 넣습니다.

~~~python
from base64 import b64encode
from pathlib import Path
import json
from urllib.request import Request, urlopen

image = b64encode(Path("example.png").read_bytes()).decode("ascii")
body = {
    "model": "deepseek-1214",
    "reasoning": {"effort": "none"},
    "input": [{"role": "user", "content": [
        {"type": "input_text", "text": "이미지를 한국어로 설명해 줘."},
        {"type": "input_image", "image_url": "data:image/png;base64," + image}
    ]}],
    "max_output_tokens": 256
}
request = Request("http://127.0.0.1:8080/v1/responses", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request, timeout=180) as response:
    print(json.load(response)["output"])
~~~

## 이 모델에 맞춘 엔진 변경점

**파일과 입출력**  분리된 전문가 테이블을 읽고 라우팅 순위로 초기 배치를 잡습니다. GPU·RAM에 없는 블록은 정렬된 직접 읽기로 SSD에서 가져옵니다.

[src/models/deepseek41/pack.cpp](src/models/deepseek41/pack.cpp) · [src/core/file_reads.cpp](src/core/file_reads.cpp)

**Engram**  가변 폭 행과 고정밀 보강 행을 인덱스로 찾습니다. 필요한 행을 미리 읽고 재사용해 전체 테이블을 RAM에 풀 필요가 없습니다.

[src/models/deepseek41/engram_tcq.hpp](src/models/deepseek41/engram_tcq.hpp) · [src/models/deepseek41/engram_hq.hpp](src/models/deepseek41/engram_hq.hpp)

**입력 처리(PP)**  전문가별 작업을 묶고 계산 중 다음 블록 읽기를 시작합니다. 압축 형식 전용 CUDA 행렬 커널과 단계별 버퍼 재사용, 접두사 캐시로 중복 작업을 줄입니다.

[src/models/deepseek41/prefill_ffn_ahead.cpp](src/models/deepseek41/prefill_ffn_ahead.cpp) · [src/prefill/expert_grid.cu](src/prefill/expert_grid.cu)

**토큰 생성(TG)**  CUDA 커널이 트렐리스 방식으로 압축한 전문가 행을 처리합니다. 활성 슬롯의 계산을 묶고 기본 추측 디코딩 폭은 3으로 둡니다. 이 배치에 맞춘 층별·전문가별 보정을 사용합니다.

[src/kernels/cuda/trellis_mapped.cuh](src/kernels/cuda/trellis_mapped.cuh) · [src/program/serve/batch_round.cpp](src/program/serve/batch_round.cpp)

**응답 제어**  토큰 주기와 문장 단위 반복을 추론·최종 답변에서 함께 감시합니다. 한국어 산문 처리 시 코드·번역·명시적 다국어 작업에 예외를 둡니다. 반복이 계속되면 답변으로 전환하거나 생성을 중단할 수 있습니다.

[src/program/serve/cycle_guard.hpp](src/program/serve/cycle_guard.hpp) · [serve/models/deepseek_repeat.py](serve/models/deepseek_repeat.py)

**API**  추론 상한은 low 1,024, medium 4,096, high 8,192, xhigh 16,384입니다. 생략하면 프로필 기본값 xhigh를 씁니다. 요청 예산·난이도·최종 답변 여유에 따라 더 줄어들 수 있고 끄기도 유지됩니다. Responses는 원문 추론을 숨기고 프로세스 내부 임시 참조로 재사용합니다.

[serve/models/deepseek_prompt.py](serve/models/deepseek_prompt.py) · [serve/api/local_replay.py](serve/api/local_replay.py)

## 기존 모델 대비 속도와 품질

속도·품질 기준은 더 큰 로컬 Basalt 변환본 **1214 Uncensored M141-2fd90fbc0-Q5K**입니다. 두 파일이 293.64GB에서 119.60GB로 **59.27% 감소**했습니다. 원본 체크포인트의 번호가 매겨진 48개 파일 합계는 510.30GB로, 비전 파일을 제외한 본체와 전문가 파일 합계가 76.56% 작습니다. 공식 체크포인트와 변환 전 OpenUncensored 원본의 속도·품질은 직접 측정하지 않았습니다.

### 같은 입력을 사용한 이전 측정

PP는 입력 처리 속도, TG는 생성 속도입니다. 단위는 모두 초당 토큰 수입니다.

| Input / output tokens | M141 PP | TC7S8 PP | PP × | M141 TG | TC7S8 TG | TG × | Client time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32,729 / 256 | 2,276.5 | 7,600.6 | **3.34×** | 25.7 | 68.9 | **2.68×** | 24.45 → 8.11 |
| 261,443 / 512 | 6,967.7 | 11,935.7 | **1.71×** | 29.5 | 66.1 | **2.24×** | 55.05 → 29.71 |

같은 RTX 5090, Ryzen 9 9950X3D, 사용 가능 RAM 약 62GiB, SSD, Windows에서 측정했습니다. 활성 요청 1개, 입력 캐시 0, FP8 KV, 상주 예산 41GiB, 그리디 코드 리뷰, 추론·추측 디코딩 끄기 조건입니다. 요청을 복원해 세션 ID 차이를 반영한 양쪽 해시를 대조했고 두 모델 모두 확인 코드 3개를 찾았습니다. 조건별 표본은 1회입니다.

기준은 구형 0a51d4732615 엔진·1슬롯·작업자 10개, 압축본은 최종 보정 전 v834prof·3슬롯·작업자 14개입니다. 배율에는 엔진과 설정 차이도 포함됩니다. 압축 단독 효과나 최종 배포판의 보장 속도로 해석할 수 없습니다. 교차 반복 시험과 해당 실행의 전력 제한 기록은 없습니다.

### 개발 세트에서 확인한 품질 변화

| Metric | M141 Q5K | TC7S8 with calibration | Change |
|---|---:|---:|---:|
| Next-token top-1 ↑ | 74.27% | 72.38% | −1.89 pp |
| Next-token top-5 ↑ | 92.76% | 91.99% | −0.76 pp |
| Mean negative log likelihood ↓ | 1.0873 | 1.2089 | +0.1216 |

446개 구간에서 한국어 29,722개·프로그래밍 9,013개·수학 17,232개, 총 55,967개 위치의 다음 토큰을 채점했습니다. 차이는 반올림 전 수치로 계산했습니다. 정답 앞부분을 제공해 다음 토큰을 예측하는 시험이며 모델 선택에도 사용했습니다. 별도 블라인드 시험이나 전체 능력의 하락률은 확인되지 않았습니다.

### 추론 패치 전 네이티브 엔진의 장문 실측

| Active | Input tokens | PP (tokens/s) | TG per request (tokens/s) | First visible / total (s) |
|---:|---|---:|---|---|
| 1 | 65,474 | 8,224 | 84.5 | 23.61 / 30.31 |
| 1 | 128,911 | 10,135 | 94.7 | 27.98 / 31.16 |
| 3 | 253,521 + 253,659 + 253,676 | ≈9,452 combined | 19.4 / 29.9 / 59.2 | — |
| 3 | 251,702 + 251,856 + 251,839 | ≈9,058 combined | 17.3 / 25.8 / 61.3 | — |

이전 .1 배포본과 같은 네이티브 코드로 최종 API 예산 패치 전에 기록한 v951pa 결과입니다. 3슬롯·슬롯당 262,144토큰·spec 3·입력 캐시 0 조건이며 앞 표와 요청이 다릅니다. TG에는 추론 토큰도 포함됩니다. 동시 PP는 입력 합계를 마지막 요청의 엔진 첫 토큰 시각까지의 시간으로 나눈 근삿값입니다. 각 TG에는 다른 요청의 입력 처리와 겹치는 구간이 있어 합산할 수 없습니다.

[benchmarks.json](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt/blob/main/benchmarks.json) · [provenance.json](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt/blob/main/provenance.json)

## 원본과 모델 변경점

- **계통** — [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)의 MXFP4 전문가와 복원 텐서 107개를 사용했습니다. [OpenUncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored/tree/227cd315e7a74007dae6a19f609dade894184dfa)가 수정한 FP8 투영 가중치 62개를 E8M0 스케일로 Q8_0으로 변환하고 [AtomicChat](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF)의 호환 섹션을 조합했습니다. 소스별 리비전은 출처 파일에 기록했습니다. Uncensored는 원본 변형의 이름입니다. 틀리거나 유해한 답변이 나올 수 있습니다.
- **전문가 압축** — 40개 층에서 층당 라우팅 전문가 384개와 공유 전문가를 유지합니다. 토큰당 6개를 선택합니다. 활성도에 따라 각 층의 368개 전문가 내부 폭을 2,304에서 1,280으로 줄였습니다. 나머지 16개는 0~19층에서 1,792, 20~39층에서 2,304를 남겼습니다. gate/up·down 투영 잔차를 보정한 뒤 TC7 비터비 부호화와 쌍별 8비트 스케일을 적용했습니다. 손실이 있는 압축입니다.
- **Engram** — 행당 256개 값, 총 768,022,850개 행을 가변 길이 TCQ7로 저장합니다. 복원 오차·에너지·예상 사용 빈도로 저장 정밀도를 선택하고 고빈도 8,388,608개 행은 Q5_K로 보강했습니다. TC7S8은 전문가 부호화 방식이며 모델 전체에 여러 형식을 씁니다.
- **파일 구성** — 본체 55,985,997,916바이트, .basalt.experts 63,611,338,752바이트, 라우팅 순위 61,460바이트입니다. 비전 파일은 972,208,288바이트이며 별도 MTP 가중치는 없습니다. 다른 리비전의 파일과 섞으면 내부 배치가 맞지 않을 수 있습니다.

## 이전 버전의 응답 안정성과 한계

압축 모델의 한국어 글쓰기·스트레스 요청 24건에서 v874 → v951pa로 변경한 뒤 언어 혼용 감지와 비정상 종료가 각각 15건에서 0건으로 줄었습니다. 평균 추론은 5,134 → 996토큰, 첫 화면 출력은 각 버전에서 시간 기록이 있는 17건 기준 평균 124.31 → 49.51초, 전체 24건의 평균 완료 시간은 147.54 → 59.23초였습니다. 전체 체크리스트를 통과한 답변은 18/24건, 길이 범위까지 충족한 답변은 12/24건입니다. 별도 프로그래밍·다국어 검사 6건은 모두 통과했습니다.

반복을 강제한 시험에서 UI 반복 지표는 4 → 2, 문장 반복 지표는 15 → 2로 줄었지만 두 요청 모두 길이 제한에 도달했습니다. 256K 근접 요청 6건 중 1건에서 언어 혼용이 감지됐습니다. 세부 사항 누락과 계산 오류도 남아 있습니다. 이 결과는 규칙 기반 검사입니다. 마지막 API 추론 상한 패치는 실제 토크나이저를 사용한 모의 HTTP 검사 18건을 통과했습니다. 위 안정성 시험은 패치 전 기록이며, 패치 후 실사용 속도는 문서 상단에 별도로 실었습니다.

## 검증과 소스

엔진 폴더에서 실행합니다. 첫 명령은 대용량 파일 두 개를 모두 읽어 SHA-256을 검사합니다. 나머지 두 명령은 임시 로컬 모의 서버로 검사합니다. 이미지 검사는 실제 토크나이저와 모의 이미지 임베딩을 사용합니다.

~~~powershell
uv run --frozen python run_1214.py --check --verify
uv run --frozen python check_1214.py
uv run --frozen python check_1214_vision.py
~~~

[SHA256SUMS](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt/blob/main/SHA256SUMS) · [profile-1214.json](https://huggingface.co/dawncr0w/DeepSeek-V4.1-Flash-1214-Uncensored-TC7S8-1280-ACQH58F-Basalt/blob/main/profile-1214.json) · [Basalt 0.8.0 @ bb70ebecd4fa0a0413aceaa42922f36b3fe810b7](https://github.com/jesdga95/basalt/tree/bb70ebecd4fa0a0413aceaa42922f36b3fe810b7)

### 네이티브 엔진 빌드

CMake 3.30 이상, CUDA 호환 Visual Studio C++ 도구와 CUDA Toolkit 13.0이 필요합니다. 제공 실행 파일은 CUDA 13.0.88로 SM 120용으로 빌드했습니다. Windows 배포본은 진단용 절대 경로 3곳을 상대 경로로 변경했고 이미지 입력을 확인한 실행 파일을 그대로 담았습니다.

~~~powershell
git clone --branch v0.8.0-ds1214.3 https://github.com/DAWNCR0W/basalt-deepseek-1214.git
cd basalt-deepseek-1214
cmake --preset release -DBASALT_MODELS=deepseek41 -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_BUILD_BENCH=OFF
cmake --build --preset release --target basalt
~~~

[Changes since Basalt 0.8.0](https://github.com/DAWNCR0W/basalt-deepseek-1214/compare/bb70ebecd4fa0a0413aceaa42922f36b3fe810b7...v0.8.0-ds1214.3) · [Build guide](https://github.com/DAWNCR0W/basalt-deepseek-1214/blob/v0.8.0-ds1214.3/docs/building.md) · [MIT](LICENSE) · [Third-party notices](THIRD_PARTY_LICENSES)
