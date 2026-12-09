"""llamafactory-cli 대신 쓰는 실행기: 캐시·임시 파일을 프로젝트 안에 두고 그대로 실행한다.
  python lf.py train lf_kanana_qlora.yaml [key=value ...]
  python lf.py export merge.yaml
"""
import paths  # noqa: F401  (반드시 llamafactory 보다 먼저)
from llamafactory.cli import main

if __name__ == "__main__":
    main()
