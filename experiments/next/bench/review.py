"""Render comparison contact sheets, one row per option and three times per prompt."""
from video import out
import numpy as np
from PIL import Image,ImageDraw
labels=['control','vsa','blocks','magnitude','delta','reuse','bf16','fused','interp-even','interp-nine']
sheet=Image.new('RGB',(90+9*146,len(labels)*90))
draw=ImageDraw.Draw(sheet)
for i,name in enumerate(labels):
    draw.text((3,i*90+29),name)
    for j,idx in enumerate([0,2,3]):
        a=np.load(out/f'trial-{name}-{idx}.npy')
        for k,t in enumerate((1,9,15)):
            sheet.paste(Image.fromarray(a[t]).resize((142,86)),(90+j*438+k*144,i*90))
sheet.save(out/'variants.jpg',quality=91)
