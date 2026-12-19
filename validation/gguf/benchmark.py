"""Measure greedy GGUF decoding with one loopback-only llama-server at a time."""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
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
                        'ub1024','ub1152','ub1536','ub2048'):
            flags.extend(['-ub',option[2:]])
        elif option in ('adaptive','p10','p25','p35','p75'):
            threshold='0.5' if option=='adaptive' else str(int(option[1:])/100)
            flags.extend(['--spec-draft-p-min',threshold])
        elif option=='checkpoint512':
            flags.extend(['-b','512','--checkpoint-min-step','0'])
        elif option=='nocp':
            flags.extend(['--ctx-checkpoints','0','--cache-ram','0'])
        elif option in ('b1536','b1792','b2304','b3072','b4096'):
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


def prompts(request,length):
    def encode(text):
        return request('tokenize',dict(content=text,add_special=False))['tokens']
    yield 'prose',encode('Explain how to design a garden for pollinators, including examples that bloom in different seasons.\n\nA garden for pollinators')
    yield 'code',encode('# Python 3. Write an iterative binary search, followed by unit tests for empty lists and duplicates.\nfrom typing import Sequence\n\ndef binary_search(values: Sequence[int], target: int) -> int:\n')
    rows=''.join(f'{i},warehouse_{i%7},{(i*137)%199},{(i*53)%101}\n' for i in range(length//4))
    header=encode('Analyze the following inventory report.\nID,site,volume,cost\n')
    end=encode('\nDescribe the main patterns, possible anomalies, and what you would check next.\nAnalysis:\n')
    prompt=header+encode(rows)[:length-len(header)-len(end)]+end
    if len(prompt)!=length:
        raise ValueError('unable to construct the requested length')
    yield 'table',prompt


def chat_prompts(request):
    questions={
        'reasoning': 'A train goes 120 km at 60 km/h and returns at 40 km/h. Explain why the arithmetic mean gives the wrong round trip speed. Show two different ways to compute the correct result.',
        'programming': 'Write a self-contained Python LRU cache with integer keys, including edge cases, a walkthrough and tests. Do not use functools.lru_cache.',
        'writing': 'Write a 400 word original short story about a mapmaker in a town with a river that changes course every night. Use concrete sensory detail.',
    }
    for key,text in questions.items():
        prompt=request('apply-template',dict(messages=[dict(role='user',content=text)]))['prompt']
        yield key,request('tokenize',dict(content=prompt,parse_special=True,add_special=False))['tokens']


def measure(request,label,prompt,count,*,reuse=False):
    start=perf_counter()
    data=request('completion',dict(prompt=prompt,temperature=0,top_k=1,n_predict=count,
                 seed=71,cache_prompt=reuse,return_tokens=True,ignore_eos=True,stream=False))
    wall=1000*(perf_counter()-start)
    tokens=data['tokens']
    times=data['timings']
    cached=times.get('cache_n',0)
    if (data.get('truncated') or len(tokens)!=count or times['prompt_n']+cached!=len(prompt)
            or cached<0 or (not reuse and cached)
            or times['predicted_n']!=count or any(type(v) is not int for v in tokens)):
        raise ValueError((label,len(tokens),len(prompt),times))
    return dict(case=label,input_hash=digest(prompt),output_hash=digest(tokens),wall_ms=wall,cache_n=cached,
                unique_tokens=len(set(tokens)),unique_4grams=len(set(zip(tokens,tokens[1:],tokens[2:],tokens[3:]))),
                **{k:times[k] for k in ('prompt_n','prompt_ms','predicted_n','predicted_ms',
                   'predicted_per_second','draft_n','draft_n_accepted') if k in times})


def shared_document(request,args):
    prefix=dict(prompts(request,args.length))['table']
    prime=measure(request,'document',prefix,args.tokens)
    pairs=[]
    for name,suffix in [('cost','Which sites have the highest costs?'),
                        ('volume','Compare shipment volumes by warehouse.'),
                        ('checks','Propose three tests to detect data errors.')]:
        prompt=prefix+request('tokenize',dict(content=suffix,add_special=False))['tokens']
        # The slot contains a different preceding question on every cache hit.
        # The following uncached request repopulates it for the next question.
        hot=measure(request,name,prompt,args.tokens,reuse=True)
        cold=measure(request,name,prompt,args.tokens)
        exact=hot['output_hash']==cold['output_hash']
        print(name,hot['cache_n'],round(cold['wall_ms']/hot['wall_ms'],2),exact,flush=True)
        pairs.append(dict(reused=hot,fresh=cold,exact=exact))
    return dict(prime=prime,pairs=pairs)


def run(args,profile):
    profile_flags(profile)
    path=args.out/(profile+'.json')
    if path.exists():
        raise FileExistsError(path)
    with (args.out/(profile+'.log')).open('w') as log,server(args,profile,log) as (request,setup):
        cases=list(chat_prompts(request) if args.chat else prompts(request,args.length))
        warm=measure(request,'warmup',cases[0][1],32)
        print(profile,'ready',round(setup,2),warm,flush=True)
        rows=[]
        if args.document:
            from validation.gguf.document import inventory
            shared=inventory(request,args)
        else:
            shared=shared_document(request,args) if args.shared else None
        for rep in range(0 if shared else args.repeats):
            for name,prompt in cases[rep%3:]+cases[:rep%3]:
                result=measure(request,name,prompt,args.tokens)
                print(profile,rep,name,round(result['predicted_per_second'],2),
                      result['output_hash'][:8],result.get('draft_n_accepted'),flush=True)
                rows.append(result)
    record=dict(profile=profile,model=args.model.name,server_hash=hashlib.sha256(args.server.read_bytes()).hexdigest(),
                metal_sha256=metal_hash(args.server),
                context=args.context,cpu_ple=args.cpu_ple,setup_s=setup,warm=warm,rows=rows)
    if shared:
        record['shared']=shared
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('server','model','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--cpu-ple',action='store_true')
    suite=parser.add_mutually_exclusive_group()
    suite.add_argument('--chat',action='store_true',help='Use held-out questions and the model chat template')
    suite.add_argument('--document',action='store_true',help='Compare reuse at chat message boundaries')
    suite.add_argument('--shared',action='store_true',help='Compare cache reuse on three distinct follow-ups')
    parser.add_argument('--context',type=int,default=4608)
    parser.add_argument('--length',type=int,default=4096)
    parser.add_argument('--tokens',type=int,default=128)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('profiles',nargs='+')
    args=parser.parse_args()
    if args.length<128 or args.tokens<32 or args.repeats<1 or args.length+args.tokens+16>args.context:
        parser.error('invalid prompt length, generation count, context size or repeats')
    args.out.mkdir(exist_ok=True,parents=True)
    for profile in args.profiles:
        run(args,profile)
