"""Check all three trajectories, decoded frame hashes, review and regression evidence."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import numpy as np
from PIL import Image
from fetch import ROOT,OUT,REV

RUN='224x384x17x20-89-'
SOURCE=OUT/(RUN+'source')


def read(file):
    return json.loads(file.read_bytes())


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def runtime(root):
    return {p.name:digest(p) for p in sorted((root/'metalport').iterdir()) if p.suffix in ('.py','.cu','.metal')}


def predictions(data):
    assert len(data['rows'])==40 and len(data['timesteps'])==20
    assert data['timesteps'][0]==1000 and all(a>b>0 for a,b in zip(data['timesteps'],data['timesteps'][1:]))
    assert data['device']=='mps' and data['fallback']=='0' and data['case']=='224x384x17x20'
    assert data['guidance']==6 and data['shift']==5 and data['seed']==89
    assert all(0<x['s'] and 0<x['driver']<12*1024**3 for x in data['rows'])
    hashes=[x['sha256'] for x in data['rows']]
    assert len(set(hashes))==40 and all(len(h)==64 for h in hashes)
    return hashes


def main():
    prev=read(ROOT/'evidence/round88/results.json')
    assert prev['runtime']==runtime(ROOT/'.cache/round89/before')
    current=runtime(ROOT)
    assert current==runtime(ROOT/'.cache/round89/unpacked')
    assert current==dict(prev['runtime'],**{'streaming.py':current['streaming.py']})
    for f in ['tests.log','wheel-tests.log']:
        assert re.search(r'Ran 346 tests .*\n\nOK\n',(OUT/f).read_text())
    report=dict(runtime=current,host=prev['host'],tests=346,wheel_tests=346,revision=REV,
                diffusers='0.37.1',stages={},encode=read(OUT/'encode.json'),decode=read(SOURCE/'decode.json'))
    lock=read(ROOT/'.cache/round83/full.json')
    assert lock['sha']==REV
    upstream={e['rfilename']:e for e in lock['siblings']}
    for stage in ['config','text','vae']:
        manifest=read(OUT/(stage+'-files.json'))
        for key,entry in manifest.items():
            assert upstream[key]['size']==entry['size']
            if 'lfs' in upstream[key]:
                assert upstream[key]['lfs']['sha256']==entry['sha256']
        report['stages'][stage]=manifest
    assert len(report['stages']['text'])==4 and len(report['stages']['vae'])==2
    assert report['encode']['sha256']==digest(OUT/'prompts.safetensors')
    assert report['encode']['device']=='cpu' and report['encode']['lengths']==[182,135]
    for mode in ('source','dynamic','native'):
        file=OUT/(RUN+mode+'.npy')
        r=read(file.with_suffix('.json'))
        assert r['mode']==mode and r['checkpoint']==prev['native']['checkpoint']
        assert r['sha256']==digest(file) and file.read_bytes()==SOURCE.with_suffix('.npy').read_bytes()
        if mode=='source':
            reference=predictions(r)
        else:
            assert predictions(r)==reference and r['timesteps']==report['source']['timesteps']
        assert r['calls']==({} if mode=='native' else {'gguf/Q4_K':17282,'gguf/Q5_K':4320,'tensor.cuda':1305})
        latent=np.load(file,allow_pickle=False)
        assert latent.shape==(1,32,5,14,24) and np.isfinite(latent).all()
        r['max_sample_driver_bytes']=max(x['driver'] for x in r['rows'])
        r['median_warm_forward_s']=median(x['s'] for x in r['rows'][2:])
        r['stage_sum_s']=report['encode']['encode_s']+r['denoise_s']+report['decode']['decode_s']
        report[mode]=r
        print(mode,r['denoise_s'],r['stage_sum_s'],r['median_warm_forward_s'],r['max_sample_driver_bytes'])
    report['transfer']={}
    for mode in ('source','dynamic'):
        c=read(OUT/('transfer-'+mode+'.json'))
        assert c['mode']==mode and c['device']=='mps' and c['fallback']=='0' and c['loads']==384
        assert c['idle_allocated']<c['max_loader_allocated']<c['resident_allocated']
        assert len(c['resident_ms'])==len(c['streamed_ms'])==len(c['tokens'])==4
        assert min(c['resident_ms']+c['streamed_ms'])>0 and c['calls']['tensor.cuda']>0
        report['transfer'][mode]=c
        assert c['logits_sha256']==report['transfer']['source']['logits_sha256']
    d=report['decode']
    assert d['input_sha256']==report['source']['sha256'] and d['device']=='mps' and not d['tiled']
    frames=np.stack([np.asarray(Image.open(SOURCE/f'{i}.png')) for i in range(17)])
    assert list(frames.shape)==d['shape']==[17,224,384,3]
    assert hashlib.sha256(frames.tobytes()).hexdigest()==d['pixels_sha256']
    assert len(d['motion'])==16 and min(d['motion'])>0 and min(d['frame_std'])>0
    movie=OUT/'HunyuanVideo-Goldfish.mp4'
    review=read(Path(__file__).with_name('review.json'))
    assert review['video_sha256']==digest(movie) and review['contact_sheet_sha256']==digest(SOURCE/'review.jpg')
    assert review['frame_indices']==list(range(17)) and not review['visible_grid_or_black_frames']
    stream=read(SOURCE/'stream.json')['streams'][0]
    assert stream['nb_read_frames']=='17' and stream['r_frame_rate']=='15/1' and stream['codec_name']=='h264'
    assert stream['width']==384 and stream['height']==224
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(movie),'-f','rawvideo','-pix_fmt','rgb24','-'])
    decoded=np.frombuffer(raw,np.uint8).reshape(frames.shape)
    err=np.abs(frames.astype(np.int16)-decoded)
    assert err.mean()<6
    report.update(stream=stream,review=review,encoded_mean_abs_error=float(err.mean()))
    (ROOT/'evidence/round89/results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
