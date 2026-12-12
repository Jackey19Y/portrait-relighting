"""Run a real CPU inference with network downloads disabled."""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

def main():
    with TemporaryDirectory() as tmp:
        os.environ.update(HF_HOME=tmp, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                          OMP_NUM_THREADS='4', GRADIO_ANALYTICS_ENABLED='False')
        import app_gradio as ui
        from src.curve_light import native_result
        from PIL import Image
        config = ui.ROOT/'configs/bundled.yaml'
        ui.build_app(config,'cpu','depth',True,False)
        src = Path(sys.argv[1]).resolve()
        files = ui.relight(src,ui.CURVE,None,None,None,-45,25,'',config,'cpu','depth',True,False)
        out = native_result(src,Path(files[0]).parent)
        with Image.open(out) as image:
            image.verify()
            print(out,image.size)

if __name__=='__main__':
    main()
