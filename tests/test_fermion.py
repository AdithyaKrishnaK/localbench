"""Offline Fermion adapter contract tests; no vendor imports or model execution."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from localbench.inferences.transport import FermionHTTPWorker
from localbench.runtime import worker, config


class FermionTransportTests(unittest.TestCase):
    def setUp(self):
        self.req=dict(id='fixture',prompt='Return only 7.',limit=2048,seed=721123)
        self.http=FermionHTTPWorker('http://127.0.0.1:18474/v1/')
        self.http.model='neutrino-2'
    def reply(self,n=31,finish='stop'):
        return dict(model='neutrino-2',choices=[dict(message=dict(content='7',reasoning_content='private reasoning, never grade as final'),finish_reason=finish)],usage=dict(prompt_tokens=11,completion_tokens=n,completion_tokens_details=dict(reasoning_tokens=20)),fermion_stats=dict(completion_tokens=n,prefill_s=.125,decode_tok_s=75.5,spec_active=True,spec_mode='tree'))
    def test_seed_total_budget_reasoning_and_honest_timing(self):
        with patch.object(self.http,'_complete',return_value=(self.reply(),{},2.0)) as complete:
            result=self.http.ask(self.req)
        payload=complete.call_args.args[0]
        self.assertEqual(payload['messages'],[dict(role='user',content=self.req['prompt'])])
        self.assertEqual(payload['max_tokens'],2048)
        self.assertEqual(payload['thinking_budget'],1024)
        self.assertEqual(payload['reasoning_effort'],'medium')
        self.assertEqual((payload['temperature'],payload['seed'],payload['top_p']),(.3,721123,1.0))
        self.assertEqual(result['answer'],'7')
        self.assertEqual(result['generated'],31) # includes all thinking, not only visible tokens
        self.assertEqual(result['usage']['completion_tokens_details']['reasoning_tokens'],20)
        self.assertIsNone(result['ttft'])
        self.assertEqual(result['prefill_seconds'],.125)
        self.assertEqual(result['fermion_stats']['decode_tok_s'],75.5)
        self.assertAlmostEqual(result['provider_decode_seconds'],31/75.5)
    def test_incident_budget_and_cap(self):
        req=dict(self.req,limit=384)
        with patch.object(self.http,'_complete',return_value=(self.reply(384,'length'),{},3.0)) as complete:
            result=self.http.ask(req)
        self.assertEqual(complete.call_args.args[0]['thinking_budget'],192)
        self.assertEqual(complete.call_args.args[0]['max_tokens'],384)
        self.assertEqual(result['finish'],'length')
        too_many=self.reply(385,'length')
        with patch.object(self.http,'_complete',return_value=(too_many,{},3.0)):
            with self.assertRaisesRegex(ValueError,'generated'):self.http.ask(req)
    def test_repetition_is_truncation_and_context_clamp_rejected(self):
        reply=self.reply();reply['fermion_stats']['stopped_repetition']=True
        with patch.object(self.http,'_complete',return_value=(reply,{},1)):
            result=self.http.ask(self.req)
        self.assertEqual(result['provider_finish_reason'],'stop')
        self.assertEqual(result['finish'],'length')
        with patch.object(self.http,'_complete',return_value=(self.reply(31,'length'),{},1)):
            with self.assertRaisesRegex(ValueError,'effective token budget'):self.http.ask(self.req)

    def test_malformed_200_never_counts_as_an_answer(self):
        for problem in ('model','content','stats','error'):
            reply=self.reply()
            if problem=='model':reply['model']='wrong-model'
            elif problem=='content':del reply['choices'][0]['message']['content']
            elif problem=='stats':del reply['fermion_stats']
            else:reply['error']={'message':'failed'}
            with self.subTest(problem=problem),patch.object(self.http,'_complete',return_value=(reply,{},1)):
                with self.assertRaises(ValueError):self.http.ask(self.req)
        reply=self.reply();reply['choices'][0]['message']['content']=''
        with patch.object(self.http,'_complete',return_value=(reply,{},1)):
            self.assertEqual(self.http.ask(self.req)['answer'],'')

    def test_bad_stats_or_finish_rejected(self):
        for change in ('count','prefill','finish'):
            reply=self.reply()
            if change=='count':reply['fermion_stats']['completion_tokens']=32
            elif change=='prefill':reply['fermion_stats']['prefill_s']=float('nan')
            else:reply['choices'][0]['finish_reason']='tool_calls'
            with self.subTest(change=change),patch.object(self.http,'_complete',return_value=(reply,{},1)):
                with self.assertRaises(ValueError):self.http.ask(self.req)


class FermionRuntimeTests(unittest.TestCase):
    def test_server_argv_offline_existing_files_and_cleanup(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);model=root/'model.n2';draft=root/'draft.n2';model.write_bytes(b'fixture');draft.write_bytes(b'fixture')
            cfg=dict(backend='fermion',model=str(model),draft=str(draft),speculative=True,executable='fermion-test',effort='medium')
            server=Mock(pid=12345);server.poll.return_value=None
            with patch('localbench.runtime.subprocess.Popen',return_value=server) as popen,patch('localbench.runtime.track_process',side_effect=lambda p:p),patch('localbench.runtime.socket.socket'),patch.object(FermionHTTPWorker,'ready'),patch('localbench.runtime.stop_process') as stop:
                with worker(cfg,root) as (http,pid):self.assertEqual(pid,12345)
                stop.assert_called_once_with(server)
            argv=popen.call_args.args[0];env=popen.call_args.kwargs['env']
            self.assertEqual(argv[:3],['fermion-test','serve','neutrino-2'])
            self.assertIn('--spec',argv);self.assertIn(str(draft),argv)
            self.assertNotIn('--model',argv) # conflicting alias + flag forbidden by vendor
            self.assertEqual(env['FERMION_NEUTRINO2_MODEL'],str(model))
            self.assertEqual(env['HF_HUB_OFFLINE'],'1')
            self.assertEqual(env['TRANSFORMERS_OFFLINE'],'1')
            self.assertEqual(env['FERMION_NO_PREFIX_AUTOWARM'],'1')
            self.assertEqual(env['COLLIDER_NO_PREFIX_CACHE'],'1')
    def test_no_spec_and_missing_weights_fail_before_launch(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);model=root/'model.n2';model.write_bytes(b'fixture')
            cfg=dict(backend='fermion',model=str(model),speculative=False)
            server=Mock(pid=12345);server.poll.return_value=None
            with patch('localbench.runtime.subprocess.Popen',return_value=server) as popen,patch('localbench.runtime.track_process',side_effect=lambda p:p),patch('localbench.runtime.socket.socket'),patch.object(FermionHTTPWorker,'ready'),patch('localbench.runtime.stop_process'):
                with worker(cfg,root):pass
                self.assertIn('--no-spec',popen.call_args.args[0])
            missing=root/'missing-run';missing.mkdir()
            with patch('localbench.runtime.subprocess.Popen') as popen:
                with self.assertRaisesRegex(ValueError,'missing Neutrino-2'):
                    with worker(dict(cfg,model=str(root/'absent')),missing):pass
                popen.assert_not_called()
    def test_config_backend_registration(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'fermion.json';path.write_text(json.dumps(dict(backend='fermion')))
            self.assertEqual(config(path)['backend'],'fermion')

if __name__=='__main__':unittest.main()
