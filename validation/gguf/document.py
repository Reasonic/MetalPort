"""Compare separate chat turns that share an identical, trusted system context."""
from time import perf_counter
from .benchmark import digest


def ask(request,context,question,*,count,reuse=False,benchmark=False):
    """Ask an independent question. Only use trusted instructions as system context."""
    if not context or not question or type(count) is not int or count<1:
        raise ValueError('expected nonempty context, question and positive response budget')
    messages=[dict(role='system',content=context),dict(role='user',content=question)]
    options=dict(messages=messages,temperature=0,top_k=1,max_tokens=count,cache_prompt=reuse,
                 seed=71,stream=False)
    if benchmark:
        options.update(logprobs=True,ignore_eos=True)
    response=request('v1/chat/completions',options)
    if response.get('truncated') or response['timings']['cache_n']+response['timings']['prompt_n']!=response['usage']['prompt_tokens']:
        raise ValueError('context accounting failed')
    return response


def paired_chat(request,context,questions,*,count=64,repeats=3):
    """Compare a fresh computation to the immediately preceding slot's shared context."""
    if len(questions)<2 or len(set(questions))!=len(questions) or repeats<1:
        raise ValueError('need distinct follow-up questions')
    def generate(text,reuse):
        start=perf_counter()
        response=ask(request,context,text,count=count,reuse=reuse,benchmark=True)
        wall=1000*(perf_counter()-start)
        messages=[dict(role='system',content=context),dict(role='user',content=text)]
        t=response['timings']
        choice=response['choices'][0]
        tokens=[tok['id'] for tok in choice['logprobs']['content']]
        cached=t.get('cache_n',0)
        total=response['usage']['prompt_tokens']
        if (choice['finish_reason']!='length' or len(tokens)!=count or t['predicted_n']!=count
                or any(type(i) is not int for i in tokens) or t['prompt_n']+cached!=total
                or cached<0 or (not reuse and cached)):
            raise ValueError('incomplete generation or inconsistent prefix accounting')
        return dict(input_hash=digest(messages),output_hash=digest(tokens),wall_ms=wall,
                    cache_n=cached,prompt_n=t['prompt_n'],prompt_ms=t['prompt_ms'],
                    predicted_n=t['predicted_n'],predicted_ms=t['predicted_ms'])

    prime=generate('Give a brief overview of these records.',False)
    pairs=[]
    for trial in range(repeats):
        for index,question in enumerate(questions):
            # Each pair inherits the slot of a different question. The fresh run
            # at the end of the pair is also the next question's cache source.
            hot=generate(question,True)
            cold=generate(question,False)
            if hot['cache_n']+hot['prompt_n']!=cold['prompt_n']:
                raise ValueError('prompt lengths differ')
            exact=hot['output_hash']==cold['output_hash']
            print(trial,index,hot['cache_n'],round(cold['wall_ms']/hot['wall_ms'],2),exact,flush=True)
            pairs.append(dict(trial=trial,index=index,reused=hot,fresh=cold,exact=exact))
    return dict(prime=prime,pairs=pairs)


def inventory(request,args):
    context='Use this inventory report for the next request.\nID,site,volume,cost\n'
    context+=''.join(f'{i},warehouse_{i%7},{(i*137)%199},{(i*53)%101}\n' for i in range(150))
    return paired_chat(request,context,['Which sites have the highest costs?',
                                      'Compare shipment volumes by warehouse.',
                                      'Propose three tests to detect data errors.'],
                       count=args.tokens,repeats=args.repeats)


if __name__=='__main__':
    import argparse
    import json
    from pathlib import Path
    import tempfile
    from .benchmark import server
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('server','model','instructions'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--cpu-ple',action='store_true')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--reuse',action='store_true',help='Reuse the previous prefix on follow-ups')
    parser.set_defaults(profile='plain')
    mode.add_argument('--mtp',dest='profile',action='store_const',const='mtp1',
                      help='Use one draft token with a compatible prediction head')
    mode.add_argument('--mtp-adaptive',dest='profile',action='store_const',const='mtp2+adaptive',
                      help='Try up to two draft tokens with a compatible prediction head. Can change greedy output.')
    mode.add_argument('--mtp-four',dest='profile',action='store_const',const='ub1024+mtp4+p25',
                      help='Use the four-token, 1024-microbatch order-analysis profile. Can change greedy output.')
    parser.add_argument('--context',type=int,default=4608)
    parser.add_argument('--tokens',type=int,default=256)
    parser.add_argument('questions',nargs='+')
    args=parser.parse_args()
    instructions=args.instructions.read_text(encoding='utf-8')
    with tempfile.TemporaryFile() as log,server(args,args.profile,log) as (request,_):
        for i,question in enumerate(args.questions):
            result=ask(request,instructions,question,count=args.tokens,reuse=args.reuse and i>0)
            choice=result['choices'][0]
            print(json.dumps(dict(question=i+1,answer=choice['message'].get('content'),
                                  finish=choice['finish_reason'],timings=result['timings']),
                             ensure_ascii=False),flush=True)
