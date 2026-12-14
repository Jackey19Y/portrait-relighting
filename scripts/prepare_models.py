"""Download optional research models from upstream at pinned revisions."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profiles', nargs='+', choices=['dpr','matte','fc','fbc'])
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    if 'dpr' in args.profiles:
        path = ROOT/'cache/upstream/DPR'
        rev = '737efadaf09a2f0f2f8b1e7f8372c6734dfaa5bc'
        if not path.exists() and not args.offline:
            subprocess.run(['git','clone','https://github.com/zhhoper/DPR.git',path],check=True)
            subprocess.run(['git','-C',path,'checkout','--detach',rev],check=True)
        if subprocess.check_output(['git','-C',path,'rev-parse','HEAD'],text=True).strip()!=rev:
            raise RuntimeError('DPR revision mismatch. Existing checkout left intact.')
        if not (path/'trained_model/trained_model_03.t7').is_file():
            raise FileNotFoundError('Missing DPR 512 weights')
        print('DPR OK')
    os.environ['HF_HOME'] = str(ROOT/'weights/huggingface')
    from huggingface_hub import hf_hub_download
    for record in json.loads((ROOT/'configs/models.lock.json').read_text()):
        if not set(record['profiles']).intersection(args.profiles):
            continue
        repo,revision = record['repo'],record['revision']
        for name,digest in record['files'].items():
            p = Path(hf_hub_download(repo,name,revision=revision,local_files_only=args.offline))
            h = sha256()
            with p.open('rb') as f:
                for block in iter(lambda:f.read(4*1024**2),b''):
                    h.update(block)
            if h.hexdigest()!=digest:
                raise RuntimeError('Checksum mismatch: '+name)
        print(repo,'OK')
    if 'fbc' in args.profiles:
        hf_hub_download('lllyasviel/ic-light','iclight_sd15_fbc.safetensors',
                        revision='9cad1878695f546a7fb9eaca14e2a89131ba5ffe',local_files_only=args.offline)
        print('lllyasviel/ic-light (fbc) OK')


if __name__=='__main__':
    main()
