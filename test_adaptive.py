import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from run import block_loss, cuda_retry, fit, network, original, score


class AdaptiveTest(unittest.TestCase):
    def test_microbatch_gradient_on_uneven_tail(self):
        torch.manual_seed(3)
        weights = torch.nn.Parameter(torch.randn(9,9))
        def model(x, graph, mask):
            return (x @ weights).softmax(-1), None
        x = torch.rand(13,81,9).softmax(-1)
        mask = torch.zeros(13,81,dtype=torch.bool)
        graph = torch.eye(81,dtype=torch.bool)
        objective = original.CustomSudokuLossMSE()
        a = block_loss(model,objective,graph,x,mask,13,True)
        grad = weights.grad.clone()
        weights.grad=None
        b = block_loss(model,objective,graph,x,mask,5,True)
        self.assertAlmostEqual(a,b,places=6)
        torch.testing.assert_close(weights.grad,grad,atol=1e-8,rtol=1e-5)

    def test_retry_clears_partial_work(self):
        state = []
        seen = []
        def work(n):
            state.append(n)
            seen.append(n)
            if n>3:
                raise torch.OutOfMemoryError()
            return sum(state)
        with patch('torch.cuda.get_rng_state',return_value=None), patch('torch.cuda.set_rng_state'), patch('torch.cuda.empty_cache'):
            result, cap=cuda_retry(work,12,torch.device('cuda'),state.clear)
        self.assertEqual((result,cap,seen),(3,3,[12,6,3]))

    def test_resume_restores_training_state(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head=torch.nn.Linear(9,9)
            def forward(self,x,adj,blank):
                logits=self.head(x) + torch.rand_like(x)*0.1
                return logits.softmax(-1),logits

        x=torch.zeros(9,81,9)
        data=(x,torch.ones(9,81,dtype=torch.bool),x)
        task=original.SudokuTask(original.CustomSudokuLossMSE(),original.CustomSudokuAccuracy())
        graph=torch.eye(81,dtype=torch.bool)
        def train_at(root,resume=False):
            torch.manual_seed(1479)
            m=Tiny()
            result=fit(m,task,graph,data,data,root,4,epochs=20,resume=resume)
            return result,m.state_dict()
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            full,partial=Path(a),Path(b)
            expected,reference_weights=train_at(full)
            save=original.save_atomic
            def interrupt(obj,path):
                save(obj,path)
                if path.name=="training-state.pt" and obj["epoch"]==10:
                    raise InterruptedError()
            with patch.object(original,"save_atomic",side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    train_at(partial)
            selected,weights=train_at(partial,resume=True)
            self.assertEqual(expected,selected)
            for k in weights:
                torch.testing.assert_close(weights[k],reference_weights[k],rtol=0,atol=0)

    def test_eval_matches_reference_rng_and_counts(self):
        torch.manual_seed(3)
        x = torch.rand(20,81,9)
        mask = torch.rand(20,81)>0.4
        labels = x.clone()
        x[mask] = 0
        graph = torch.ones(81,81,dtype=torch.bool)
        task = original.SudokuTask(original.CustomSudokuLossMSE(),original.CustomSudokuAccuracy())
        # Exercise initialization, masking, stochastic forward, and both counts.
        # This synthetic checker gives nontrivial counts in only three steps.
        def check(pred):
            return pred[:,0,0] > 0.2
        task.acc_fn.get_per_instance_accuracy=check
        m=network().eval()
        ds={'id':(x,mask,labels),'ood':(x[:12],mask[:12],labels[:12])}
        steps=(1,2,3)
        actual,_=score(m,task,graph,ds,250,steps)
        totals={s:torch.zeros(len(steps),2,dtype=torch.long) for s in ds}
        with tempfile.TemporaryDirectory() as tmp, patch.object(original,'report_metrics'), patch.object(original,'STEPS',steps), patch.object(original.dist,'all_reduce'):
            # evaluate() reports rates for the rank counts normalized by the full split.
            for rank in range(4):
                torch.manual_seed(2861+rank)
                for s,data in ds.items():
                    rows=original.evaluate(m,task,data,graph,rank,4,Path(tmp),s,{})
                    for i,k in enumerate(steps):
                        totals[s][i]+=torch.tensor([rows[str(k)]['solved_by_step'],rows[str(k)]['solved_at_step']])
        for s in ds:
            for i,k in enumerate(steps):
                self.assertEqual(totals[s][i].tolist(),[actual[s][str(k)]['solved_by_step'],actual[s][str(k)]['solved_at_step']])


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
