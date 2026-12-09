"""모든 데이터·캐시·임시 파일을 이 프로젝트 폴더 안에 둔다. 다른 라이브러리보다 먼저 import 할 것.

  models/kanana-2-3b-instruct   원본 모델 (kakaocorp/kanana-2-3b-instruct)
  .cache/huggingface            HF 데이터셋 다운로드·가공 캐시 (HF_HOME)
  .cache/tmp                    임시 파일 (점검용 폴더, claude CLI 작업 폴더, 하위 프로세스의 TEMP)
  .cache/<기타>                 matplotlib·torch 컴파일 캐시
"""
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_MODEL = ROOT / "models" / "kanana-2-3b-instruct"
CACHE = ROOT / ".cache"
TMP = CACHE / "tmp"

for key, sub in {"HF_HOME": "huggingface", "MPLCONFIGDIR": "matplotlib",
                 "TORCHINDUCTOR_CACHE_DIR": "torchinductor", "TRITON_CACHE_DIR": "triton"}.items():
    os.environ.setdefault(key, str(CACHE / sub))  # 사용자가 따로 정했으면 그대로 둠
TMP.mkdir(parents=True, exist_ok=True)
os.environ["TMP"] = os.environ["TEMP"] = str(TMP)  # Windows 는 항상 정해져 있어 덮어씀 (하위 프로세스까지 적용)
tempfile.tempdir = str(TMP)
