import json, hashlib, os
from pathlib import Path
from unittest.mock import patch
import numpy as np

def offline(*args, **kwargs):
    raise RuntimeError("External connection attempted during demo verification")

def verify():
    root = Path.cwd()
    manifest = json.loads((root/'demo-checks.json').read_text())
    for name, digest in manifest['files'].items():
        with (root/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise ValueError(f'Integrity failure: {name}')
    with patch('socket.socket.connect',offline):
        from app.studio import models, predict, reports, selected_key
        from app.smart_scan import detector
        assert len(models)==13 and set(models)==set(manifest['logits'])
        assert reports()['tables']['benchmark']
        assert not detector().empty()
        content = (root/'data/samples/metal.png').read_bytes()
        for key in models:
            result = predict(key,'cpu',content,key==selected_key(),None)
            np.testing.assert_allclose(result['logits'],manifest['logits'][key],atol=0.001,rtol=0.001)
            assert (result['accepted'] is not None)==(key==selected_key())
            if key==selected_key():
                assert result['cam']['overlay'].startswith('data:image/png')
            print('PASS',key,flush=True)
    print('Offline model checks passed.')

if __name__=='__main__':
    verify()
