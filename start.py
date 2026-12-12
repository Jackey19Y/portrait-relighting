"""Start the self-contained CPU portrait demo from any working directory."""
import os
from pathlib import Path
from sys import argv


if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      GRADIO_ANALYTICS_ENABLED='False')
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    from app_gradio import main
    argv.extend(['--config', 'configs/bundled.yaml', '--device', 'cpu',
                 '--normal-backend', 'depth', '--local-files-only'])
    main()
