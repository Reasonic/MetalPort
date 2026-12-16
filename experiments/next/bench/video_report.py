from pathlib import Path
import numpy as np, json,statistics
p=Path('outputs/next/video')
runs={k:[json.loads((p/f'{k}-{i}.json').read_text()) for i in range(3)] for k in ['reference','packed','delay']}
metrics={}
for k,values in runs.items():
    checks=metrics[k]=[]
    for idx in range(4):
        ref=np.load(p/f'reference-{idx}.npy',allow_pickle=False).astype(float)
        actual=np.load(p/f'{k}-{idx}.npy',allow_pickle=False).astype(float)
        r=[v['records'][idx] for v in values]
        baseline=runs['reference'][0]['records'][idx]
        assert all(row['seed']==baseline['seed'] and row['prompt']==baseline['prompt'] for row in r)
        checks.append(dict(same_pixels=all(x['sha']==baseline['sha'] for x in r),
                           same_latent=all(x['latent_sha']==baseline['latent_sha'] for x in r),
                           max_abs=float(np.abs(actual-ref).max()),temporal_mae=float(abs(np.diff(actual-ref,axis=0)).mean()),
                           median_s=statistics.median(x['seconds'] for x in r),median_denoise_s=statistics.median(x['infer'] for x in r)))
    print(k,[(round(x['median_s'],3),round(x['median_denoise_s'],3),x['same_pixels'],x['same_latent']) for x in checks],
          values[0]['records'][0]['stored_extra_qkv_bytes'])
Path('evidence/next/resident-video.json').write_text(json.dumps(dict(shape=[320,192,17],runs=runs,checks=metrics),indent=2)+'\n')
