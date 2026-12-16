"""Materialize test inputs and validate local cached assets without GPU access."""
import hashlib,json,subprocess,zipfile,yaml
from pathlib import Path
from PIL import Image
import torch,torchaudio,numpy as np
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[3]
B=ROOT/'.cache/round15'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
pins={}
for name,repo in [('RVM','PeterL1n/RobustVideoMatting'),('melgan','seungwonpark/melgan'),('Zero-DCE','Li-Chongyi/Zero-DCE'),('Pytorch_Retinaface','biubug6/Pytorch_Retinaface')]:
    pins[repo]=dict(revision=json.loads((B/f'{name}.json').read_text())['sha'],archive_sha256=sha(B/f'{name}.tgz'),
            python={str(f.relative_to(B/name)):sha(f) for f in sorted((B/name).rglob('*.py'))})
files=['melgan.pt','rvm.pth','Zero-DCE/Zero-DCE_code/snapshots/Epoch99.pth','Pytorch_Retinaface/weights/Alignment_RetinaFace.pth','Pytorch_Retinaface/weights/mobilenetV1X0.25_pretrain.tar']
lock={'projects':pins,'files':{f:sha(B/f) for f in files+['melgan/config/default.yaml','Pytorch_Retinaface/curve/test.jpg','RVM/documentation/image/showreel.gif']}}
lock['wheel']=sha(ROOT/'dist/metalport-0.14.0-py3-none-any.whl')
target=Path(__file__).with_name('lock.json')
if target.exists():assert json.loads(target.read_text())==lock
else:target.write_text(json.dumps(lock,indent=2)+'\n')
for f in files:torch.load(B/f,map_location='cpu',weights_only=True)
list(yaml.safe_load_all((B/'melgan/config/default.yaml').read_text()))
with zipfile.ZipFile(ROOT/'dist/metalport-0.14.0-py3-none-any.whl') as z:z.extractall(B/'released')
(B/'frames').mkdir(exist_ok=True)
with Image.open(B/'RVM/documentation/image/showreel.gif') as im:
    for i in range(12):
        im.seek(i)
        im.convert('RGB').save(B/f'frames/{i:03d}.png')
(B/'mel').mkdir(exist_ok=True)
torch.set_num_threads(2)
spec=torchaudio.transforms.MelSpectrogram(sample_rate=22050,n_fft=1024,hop_length=256,f_min=0,f_max=8000,n_mels=80,power=1,mel_scale='slaney',norm='slaney')
audio=pq.read_table(ROOT/'.cache/ports/speech/speech.parquet',columns=['audio'])['audio']
for i in range(2):
    raw=audio[i].as_py()['bytes']
    buf=subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-i','pipe:0','-ac','1','-ar','22050','-t','2','-f','f32le','pipe:1'],input=raw,capture_output=True,check=True).stdout
    mel=spec(torch.from_numpy(np.frombuffer(buf,'<f4').copy())).clamp_min(1e-5).log()
    assert mel.shape[0]==80 and torch.isfinite(mel).all()
    torch.save(mel,B/f'mel/speech{i}.mel')
    print(i,mel.shape)
