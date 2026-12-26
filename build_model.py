"""Run each training stage in isolation to release GPU allocations between stages."""
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    for stage in ('mixed.py', 'pretrain.py', 'chat_train.py', 'export_gguf.py'):
        print('Running', stage, flush=True)
        result = subprocess.run([sys.executable, '-u', str(Path(__file__).with_name(stage))])
        if result.returncode:
            sys.exit(result.returncode)
