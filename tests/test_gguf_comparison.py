import copy
import unittest
from validation.gguf.benchmark import measure,profile_flags
from validation.gguf.compare import select,summarize
from validation.gguf.document import ask,paired_chat
from validation.gguf.score_cache import score


class TrialComparison(unittest.TestCase):
    def setUp(self):
        record=dict(profile='plain',model='model.gguf',server_hash='test',context=2048,cpu_ple=False)
        record['rows']=[dict(case=name,input_hash=name,output_hash=name+'out',prompt_n=256,
                             predicted_n=128,predicted_per_second=500.,prompt_ms=120.,
                             predicted_ms=255.,wall_ms=380.) for name in ('one','two') for _ in range(3)]
        self.fast=copy.deepcopy(record)
        self.fast['profile']='ub1024'
        self.data={'plain':record,'ub1024':self.fast}
        for r in self.fast['rows']:
            r.update(wall_ms=320.,prompt_ms=60.)

    def test_select(self):
        result=summarize(self.data)
        self.assertEqual(result['recommended'],'ub1024')
        self.assertEqual(result['options'],['-ub','1024'])

    def test_quality_gate(self):
        self.fast['rows'][0]['output_hash']='different'
        self.assertEqual(summarize(self.data)['recommended'],'plain')
        self.data['plain']['rows'][1]['output_hash']='unstable'
        with self.assertRaises(ValueError):
            summarize(self.data)

    def test_regression_and_eligibility(self):
        for r in self.fast['rows'][:3]:
            r['wall_ms']=402.
        self.assertEqual(summarize(self.data)['recommended'],'plain')
        for record in self.data.values():
            record['rows']=record['rows'][1:]
        self.assertEqual(summarize(self.data)['recommended'],'plain')

    def test_mismatched_inputs(self):
        for key,value in [('input_hash','other'),('prompt_n',1),('predicted_n',1),
                          ('wall_ms',float('nan')),('draft_n_accepted',20)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                data=copy.deepcopy(self.data)
                data['ub1024']['rows'][0][key]=value
                summarize(data)
        self.fast['rows'].pop()
        with self.assertRaises(ValueError):
            summarize(self.data)

    def test_conflicts(self):
        for profile in ('mtp1+mtp2','ub256+ub512','--host','unknown','adaptive','recheck+ngram'):
            with self.assertRaises(ValueError):
                profile_flags(profile)

    def test_control_drift(self):
        control=copy.deepcopy(self.fast)
        control['profile']='recheck'
        self.data['recheck']=control
        result=summarize(self.data)
        self.assertEqual(result['recommended'],'plain')
        self.assertEqual(result['control'],'recheck')
        control['rows'][0]['output_hash']='drift'
        with self.assertRaises(ValueError):
            summarize(self.data)

    def test_inactive_drafter(self):
        self.fast['profile']='mtp1'
        self.data['mtp1']=self.data.pop('ub1024')
        self.assertEqual(summarize(self.data)['recommended'],'plain')

    def test_holdout_veto(self):
        held=copy.deepcopy(self.data)
        self.assertEqual(select([self.data,held])['profile'],'ub1024')
        held['ub1024']['rows'][2]['output_hash']='other'
        self.assertEqual(select([self.data,held])['profile'],'plain')
        held['plain']['model']='other.gguf'
        with self.assertRaises(ValueError):
            select([self.data,held])

    def test_independent_questions(self):
        seen=[]
        def request(route,params):
            self.assertEqual(route,'v1/chat/completions')
            self.assertNotIn('ignore_eos',params)
            self.assertNotIn('logprobs',params)
            seen.append(params)
            return dict(usage=dict(prompt_tokens=6),timings=dict(cache_n=0,prompt_n=6))
        ask(request,'context','first',count=3)
        ask(request,'context','second',count=3,reuse=True)
        self.assertEqual([p['cache_prompt'] for p in seen],[False,True])
        self.assertEqual(seen[0]['messages'][0],seen[1]['messages'][0])
        self.assertEqual(seen[1]['messages'][1],dict(role='user',content='second'))
        self.assertEqual(len(seen[1]['messages']),2)

    def test_incomplete_or_unpaired(self):
        def request(route,params):
            return dict(usage=dict(prompt_tokens=5),timings=dict(cache_n=1,prompt_n=5))
        with self.assertRaises(ValueError):
            ask(request,'context','question',count=4,reuse=True)
        with self.assertRaises(ValueError):
            paired_chat(request,'context',['same','same'])

    def test_cache_counter_and_hash_checks(self):
        fresh=dict(predicted_n=8,cache_n=0,prompt_n=120,input_hash='q',output_hash='x',wall_ms=20.)
        used=dict(fresh,cache_n=90,prompt_n=30,wall_ms=10.)
        pair=dict(fresh=fresh,reused=used,exact=True)
        report=dict(shared=dict(prime=fresh,pairs=[pair]))
        self.assertEqual(score(report)['speedup'],2.)
        used['output_hash']='different'
        with self.assertRaises(ValueError):
            score(report)
        pair['exact']=False
        self.assertEqual(score(report)['matches'],0)
        used['cache_n']=92
        with self.assertRaises(ValueError):
            score(report)

    def test_prefix_accounting(self):
        answer=dict(tokens=[9,8],timings=dict(predicted_n=2,cache_n=2,prompt_n=1))
        def request(route,body):
            self.assertTrue(body['return_tokens'])
            return answer
        x=[1,2,3]
        with self.assertRaises(ValueError):
            measure(request,'sample',x,2)
        self.assertEqual(measure(request,'sample',x,2,reuse=True)['cache_n'],2)
        answer['timings']['cache_n']=1
        with self.assertRaises(ValueError):
            measure(request,'sample',x,2,reuse=True)
        answer['timings'].update(cache_n=0,prompt_n=3)
        answer['tokens']=[1]
        with self.assertRaises(ValueError):
            measure(request,'sample',x,2)
