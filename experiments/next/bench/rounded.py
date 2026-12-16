from dense import root,fusion,json
dest=root/'evidence/next/rounded.json'
if not dest.exists():
    data={str(shape):fusion(*shape) for shape in ((128,12,64),(4096,12,128),(8192,12,128))}
    dest.write_text(json.dumps(data,indent=2))
