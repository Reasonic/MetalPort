"""Measure greedy GGUF decoding with one loopback-only llama-server at a time."""
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
import secrets
import socket
import subprocess
from time import perf_counter, sleep


def digest(value):
    return hashlib.sha256(json.dumps(value,separators=(',',':')).encode()).hexdigest()


def metal_hash(executable):
    path=executable.resolve().parent/'libggml-metal.1.dylib'
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def profile_flags(profile):
    flags=[]
    for option in profile.split('+'):
        if option in ('plain','recheck'):
            continue
        if option in ('mtp1','mtp2','mtp3','mtp4','mtp5','mtp6','mtp8'):
            flags.extend(['--spec-type','draft-mtp','--spec-draft-n-max',option[-1]])
        elif option=='ngram':
            flags.extend(['--spec-type','ngram-simple','--spec-ngram-simple-size-n','6',
                          '--spec-ngram-simple-size-m','6'])
        elif option in ('ub128','ub256','ub512','ub640','ub768','ub832','ub896',
                        'ub1024','ub1152','ub1536','ub2048','ub3072','ub4096'):
            flags.extend(['-ub',option[2:]])
        elif option in ('adaptive','p10','p25','p35','p75'):
            threshold='0.5' if option=='adaptive' else str(int(option[1:])/100)
            flags.extend(['--spec-draft-p-min',threshold])
        elif option=='checkpoint512':
            flags.extend(['-b','512','--checkpoint-min-step','0'])
        elif option=='nocp':
            flags.extend(['--ctx-checkpoints','0','--cache-ram','0'])
        elif option in ('b1536','b1792','b2304','b3072','b4096','b6144','b8192'):
            flags.extend(['-b',option[1:]])
        elif option=='tb8':
            flags.extend(['-tb','8'])
        elif option=='greedy':
            flags.extend(['--samplers','temperature','--temp','0'])
        elif option=='backend':
            flags.append('--backend-sampling')
        else:
            raise ValueError(option)
    parts=profile.split('+')
    if (len(parts)!=len(set(parts)) or (len(parts)>1 and {'plain','recheck'} & set(parts)) or
            ('checkpoint512' in profile and profile!='checkpoint512') or
            flags.count('--spec-type')>1 or flags.count('-ub')>1 or flags.count('-b')>1 or
            flags.count('--spec-draft-p-min')>1 or
            ('--spec-draft-p-min' in flags and 'draft-mtp' not in flags)):
        raise ValueError('conflicting options')
    return flags


@contextmanager
def server(args,profile,log):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    env={k:v for k,v in os.environ.items() if not k.startswith('LLAMA_')}
    env['LLAMA_API_KEY']=secrets.token_hex(24)
    command=[str(args.server.resolve()),'-m',str(args.model.resolve()),'--host','127.0.0.1',
             '--port',str(port),'--offline','-lv','4','--no-ui','--no-cache-prompt','--no-context-shift',
             '-np','1','-c',str(args.context),'-fa','on','-ngl','99','-fit','off',
             '-lm','mmap','-t','4']
    options=profile_flags(profile)
    if '-b' not in options:
        command.extend(['-b','2048'])
    if args.cpu_ple:
        command.extend(['-ot','per_layer_token_embd=CPU','-lzm','on'])
    command.extend(options)
    start=perf_counter()
    proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)

    def request(route,body=None,*,read_stream=None):
        if proc.poll() is not None:
            raise RuntimeError(f'server stopped ({proc.returncode})')
        conn=http.client.HTTPConnection('127.0.0.1',port,timeout=180)
        try:
            conn.request('GET' if body is None else 'POST','/'+route,
                         json.dumps(body) if body is not None else None,
                         {'Authorization':'Bearer '+env['LLAMA_API_KEY'],'Content-Type':'application/json'})
            response=conn.getresponse()
            if response.status==200 and read_stream is not None:
                return read_stream(response)
            data=json.loads(response.read())
            if response.status==503 and route=='health':
                return None
            if response.status!=200:
                raise RuntimeError((response.status,data))
            return data
        finally:
            conn.close()
    try:
        while True:
            if perf_counter()-start>180:
                raise TimeoutError('server did not become ready')
            try:
                if request('health'):
                    break
            except (ConnectionRefusedError,ConnectionResetError):
                pass
            sleep(.1)
        yield request,perf_counter()-start
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
