"""llamafactory-cli 대신 쓰는 실행기: 캐시·임시 파일을 프로젝트 안에 두고 그대로 실행한다.
  python lf.py train lf_kanana_qlora.yaml [key=value ...]
  python lf.py export merge.yaml
"""
import subprocess
import sys

if __name__ == "__main__" and not sys.flags.utf8_mode:
    # transformers 가 모델 카드(README.md)를 인코딩 없이(한국어 Windows = cp949) 쓰고 peft·GGUF 변환기는 UTF-8 로 읽음
    # → 데이터셋 이름이 한글이면 학습 직후 죽음. UTF-8 모드로 자기 자신을 다시 실행 (execv 는 Windows 에서 기다리지 않음)
    sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))

import paths  # noqa: F401,E402  (반드시 llamafactory 보다 먼저)
from llamafactory.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
