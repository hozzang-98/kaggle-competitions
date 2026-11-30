# mercedes-benz-greener-manufacturing — 막혔던 것들

환경·도구 문제 기록. 대회 끝나고 몰아 쓰면 원인 연쇄를 잊는다. **걸렸을 때 바로 적는다.**

| # | 이슈 | 해결 |
|---|---|---|
| 1 | [Fasoo DRM — import 테스트는 통과하는데 `fit()` 에서 터진다](#1-fasoo-drm--import-테스트는-통과하는데-fit-에서-터진다) | 휠에서 `entry_points.txt` 추출해 덮어쓰기 |
| 2 | [Fasoo DRM 의 동작 특정 — `.txt` × 특정 경로 × 30초 지연](#2-fasoo-drm-의-동작-특정--txt--특정-경로--30초-지연) | `--no-cache-dir`, 볼트에서 작업 |
| 3 | [캐글 zip 안에 zip 이 또 있다](#3-캐글-zip-안에-zip-이-또-있다) | 2단 unzip |

> **먼저 의심할 것: exit code 0 이어도 실패일 수 있다.**
> AutoML·노트북 실행은 조용히 실패한다. **학습된 모델 개수를 직접 센다.**
> 실행 시간이 예상보다 짧으면 그게 첫 신호다.

---

# 1. Fasoo DRM — import 테스트는 통과하는데 `fit()` 에서 터진다

Otto ISSUE #4 의 재발인데, **탐지 지점이 다르다.**
Otto 교훈 3 에서 "새 venv 는 `fit()` 전에 백엔드 import 테스트"를 만들었는데,
**이번 건은 그 테스트를 통과한다.**

## 증상

import 테스트 13개 전부 OK:

```
marimo OK / polars OK / numpy OK / sklearn OK / lightgbm OK / xgboost OK / catboost OK ...
```

그런데 `LGBMRegressor.fit()` 에서:

```
UnicodeDecodeError: 'utf-8' codec can't decode byte 0x9b in position 0: invalid start byte
  ... lightgbm/sklearn.py:1062  nwd.is_into_dataframe(X)
  ... narwhals/plugins.py:66    _discover_entrypoints()
  ... importlib/metadata        read_text('entry_points.txt')
exit=1
```

## 원인

uv 로 설치한 패키지의 `entry_points.txt` 가 DRM 암호화됐다. 감염 16개 중
**실제로 문제가 되는 건 2개** — `numpy`, `fonttools` 의 `entry_points.txt`.

`import numpy` 는 이 파일을 읽지 않는다. 읽는 건
**`importlib.metadata.entry_points()` 가 전체 dist 를 순회할 때**이고,
LightGBM 4.7 이 narwhals 를 통해 DataFrame 타입을 판별하면서 이걸 호출한다.

```
import 경로        → entry_points.txt 안 읽음 → 통과
fit() → narwhals  → entry_points() 전체 순회 → 감염 파일에서 사망
```

Otto 때 "`import torch` 실패의 범인이 pandas `entry_points.txt`" 였던 것과 같은 구조다.
**증상 지점과 원인 패키지가 무관하다.**

## 해결

`pip install --force-reinstall` 도 실패한다 — pip 자신이 파싱하다 죽는다.

```
ERROR: Error parsing entry points for numpy: 'utf-8' codec can't decode byte 0x9b
```

휠을 받아서 정상 파일을 직접 꺼내 덮어쓴다. (직접 쓴 `.txt` 는 암호화되지 않는다)

```bash
.venv/bin/python -m pip download --no-deps --no-cache-dir numpy==2.4.6 fonttools==4.69.1 -d /tmp/whl
```

```python
import zipfile, pathlib
SP = pathlib.Path('.venv/lib/python3.11/site-packages')
for whl, dist in [('numpy-....whl', 'numpy-2.4.6.dist-info'), ...]:
    z = zipfile.ZipFile(whl)
    name = [n for n in z.namelist() if n.endswith('dist-info/entry_points.txt')][0]
    (SP / dist / 'entry_points.txt').write_text(z.read(name).decode('utf-8'), encoding='utf-8')
```

이후 lgbm/xgb/catboost `fit()` 전부 정상.

## 감염 파일 찾는 법

```python
import pathlib
bad = [p for p in pathlib.Path('.').rglob('*.txt') if p.open('rb').read(1) == b'\x9b']
```

16개 중 나머지 14개는 라이선스·테스트 데이터라 무해하다.
**`entry_points.txt` / `top_level.txt` 만 고치면 된다.**

## 교훈

> **import 테스트는 필요조건이지 충분조건이 아니다.**
> 새 venv 검증은 import 가 아니라 **더미 데이터로 `fit()` 까지** 해봐야 한다.
> 비용 3초, Otto 때는 이걸 안 해서 본 학습에서 터졌다.

---

# 2. Fasoo DRM 의 동작 특정 — `.txt` × 특정 경로 × 30초 지연

## 발단

모노레포 `requirements.txt` 가 암호화된 채 커밋돼 있었다.

```bash
$ git show HEAD:requirements.txt
\x9b DRMONE  This Document is encrypted and protected by Fasoo DRM
```

작업 파일만이 아니라 **깃 오브젝트 자체가 암호문**이다. 그 상태로 푸시됐다.
(이후 평문으로 고쳐 커밋했으나 **디스크 파일은 11초 만에 다시 암호화**됐다. 아래 참고)

## 실험 — 4개 확장자 × 4개 경로

같은 명령으로 같은 내용을 쓰고 시간 경과를 추적했다.

### 시점: 쓰는 순간은 평문, 30초 안에 암호화

| 시점 | `~/orca/kaggle-competitions/drmtest.txt` |
|---|---|
| 생성 직후 | `70` (= `'p'`) → **평문** |
| +30초 | `9b` → **DRM** |

> Otto ISSUE #4 에 적은 **"직접 쓴 `.txt` 는 암호화되지 않는다"는 틀렸다.**
> 쓰자마자 확인해서 평문으로 보였을 뿐이다. 백그라운드 스윕이 주기적으로 긁는다.

이것이 `requirements.txt` 미스터리를 설명한다.

```
17:17:0x  평문 작성 → git add   (인덱스에 평문 저장)
17:17:04  DRM 이 디스크 파일 암호화        ← mtime
17:17:15  git commit → 인덱스(평문) 커밋   ✓
```

깃에는 평문, 디스크에는 암호문. **11초 차이로 갈렸다.**

### 확장자: `.txt` 만

| 확장자 | 결과 |
|---|---|
| **`.txt`** | **DRM** |
| `.md` / `.py` / `.csv` / `.whatever` | 평문 |

내용 기반이 아니라 **확장자 기반 정책**이다. 그래서 노트북(`.py`)·문서(`.md`)·
제출물(`.csv`)은 안전하고, 하필 `requirements.txt` 와 파이썬 패키지 메타데이터
(`entry_points.txt`, `top_level.txt`)만 당한다.

### 경로: 작업 볼트와 `/tmp` 는 제외 (20분 관찰)

| 경로 | 결과 |
|---|---|
| `~/orca/**` | **DRM** ← 모노레포 |
| `~/Desktop/` (최상위) | **DRM** |
| `~/.cache/**` | **DRM** ← uv 캐시 |
| `~/Desktop/git/**` | 평문 ← 작업 볼트, download 폴더 |
| `/tmp/` | 평문 |

**작업 디렉토리(볼트)는 안전하고 모노레포는 아니다.**

## uv 캐시가 전파 경로다

```
~/.cache/uv  (2.5GB) 내 .txt 1,100개 중 51개가 DRM 암호화
```

감염 파일의 mtime 이 **uv 설치 시각과 정확히 일치**한다 (11-23 30개 = Otto 작업일,
11-26 16:16 15개 = 이번 venv 생성 시각).

```bash
uv pip install --no-cache-dir fonttools==4.69.1   →  plain
uv pip install --reinstall    uvloop==0.23.0      →  DRM   (11-23 감염 캐시)
```

캐시 파일과 venv 파일은 **inode 가 다르다**(`links=1`). APFS `clonefile` 복사라
**암호화된 내용만 그대로 복제**된다.

```
uv 설치 → 아카이브를 ~/.cache/uv 에 풀어놓음
            ↓ (DRM 스윕이 .txt 를 암호화)
         캐시에 암호문 고착
            ↓ (clonefile)
         venv/site-packages 에 암호문 복제
```

한 번 감염된 캐시 항목은 **재설치할 때마다 계속 뿌린다.** Otto 때
`uv cache clean` 으로 45.8GB 를 비우고도 재발한 이유다 — 새로 받은 아카이브가
캐시에 풀리는 순간 또 스윕에 걸린다.

## 대응

| 상황 | 대응 |
|---|---|
| venv 생성 | **`uv pip install --no-cache-dir`** 를 기본으로. 캐시를 안 거치면 감염 없음 |
| 이미 감염된 venv | 휠에서 `entry_points.txt` / `top_level.txt` 추출해 덮어쓰기 (#1) |
| 검증 | import 가 아니라 **더미 `fit()`** 까지 |
| 의존성 파일 | **`.txt` 를 쓰지 않는다.** `pyproject.toml` 로 옮기면 정책을 피한다 |
| 커밋 직전 | `git status` 에 `requirements.txt` 가 `M` 이면 **절대 add 하지 말 것.** 암호문을 올리게 된다 |

작업을 볼트(`~/Desktop/git/**`)에서 하고 모노레포로 rsync 하는 현재 워크플로는
**결과적으로 이 문제를 피하고 있었다.** 우리 산출물은 `.py` `.md` `.html` `.csv` `.npy`
`.parquet` 라 전부 비대상이다.

---

# 3. 캐글 zip 안에 zip 이 또 있다

`scripts/new_competition.sh` 가 sample submission 을 못 찾고 끝났다.

```
== 받은 파일 ==
sample_submission.csv.zip
test.csv.zip
train.csv.zip

== 제출 포맷 후보 ==
sample submission 으로 보이는 파일이 없다.
```

2017년 대회라 파일별로 개별 압축된 뒤 다시 묶여 있다.
스크립트는 1단만 푼다. 수동으로 2단을 풀었다.

```bash
cd data/raw && for z in *.csv.zip; do unzip -o -q "$z"; done && rm -f *.zip
```

스크립트 수정 후보지만, 이런 대회가 드물어서 일단 기록만 해둔다.
