"""Replay the optional UI renderer against frozen PPM outputs."""
import tempfile
from pathlib import Path
import numpy as np
import yaml
from PIL import Image
from scripts.run_stage1 import generate
from src.curve_light import render_curve

def main():
    cfg = yaml.safe_load(Path('configs/default_3070.yaml').read_text())
    root = Path('cache/experiments/ppm_pilot')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for base,who in [(root,'71'),(root/'heldout','08'),(root/'mesh_test','92')]:
            src = Image.open(base/who/'input.png')
            for key,az in [('left',-45),('right',45)]:
                generate(src,path,cfg,geometry_dir=base/who/'geo',azimuth=az,elevation=25)
                note = render_curve(path,cfg)
                output = np.asarray(Image.open(path/'relit_clean.png'))
                ref = np.asarray(Image.open(base/'curve'/f'{who}_{key}.png'))
                print(who,key,note,np.max(abs(output.astype(float)-ref)),flush=True)
                np.testing.assert_allclose(output,ref,atol=1)
        render_curve(path,cfg,0.)
        np.testing.assert_array_equal(src,Image.open(path/'relit_clean.png'))

if __name__=='__main__':
    main()
