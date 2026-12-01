"""Small deterministic counterexamples. These fixtures are software tests."""
import unittest

import numpy as np
import pandas as pd
import torch

from online import Jobs
from online_data import features,history
from online_models import DurationGRU,endurance


def sample(run=None):
    base=pd.Timestamp("2026-01-31T23:00:00Z")
    return pd.DataFrame(dict(site="fixture",role="software",delay=2,local_day="2026-02-01",
                             issue=base,minute=np.arange(31),valid_history=True,full_realized=True,
                             run_minutes=np.zeros(31) if run is None else run))


class MinuteTests(unittest.TestCase):
    def test_minute_and_midnight_clock(self):
        t=pd.date_range("2026-01-31 23:03:00Z",periods=120,freq="min")
        h=history(np.arange(len(t)),[62,63],2)
        self.assertEqual(h[0,-1],59)
        self.assertEqual(h[1,0],1)

    def test_unreleased_and_future_poison(self):
        a=np.arange(240,dtype=float)
        b=a.copy()
        b[98:]*=-1
        np.testing.assert_array_equal(history(a,[100],2),history(b,[100],2))

    def test_missing_history_cannot_authorize_start(self):
        inp=sample(np.full(31,20))
        inp["valid_history"]=False
        score=Jobs(inp).evaluate(np.ones(31,bool),15)
        self.assertEqual((score["starts"],score["verify"],score["oracle_opportunities"]),(0,1,1))
        x=np.full((1,60),700.)
        x[0,-7:]=np.nan
        _,_,valid=features(x,pd.DatetimeIndex(["2026-02-01T00:02:00Z"]),23,100,"Asia/Shanghai")
        self.assertFalse(valid.item())

    def test_unknown_realized_not_scored(self):
        inp=sample(np.full(31,25))
        inp.loc[8,"full_realized"]=False
        self.assertEqual(len(Jobs(inp).meta),0)

    def test_wait_opportunity_and_final_hour_cutoff(self):
        inp=sample(np.r_[np.full(17,2),np.full(14,17)])
        out=Jobs(inp)
        a=out.evaluate(None,15,scheduled=True)
        b=out.evaluate(np.arange(31)>=17,15)
        c=out.evaluate(np.arange(31)>=17,60)
        self.assertEqual((a["false_start"],b["success"],b["mean_wait_success_min"],c["starts"]),(1,1,17,0))

    def test_probability_is_nested_and_joint_is_separate(self):
        x=torch.zeros((3,60,2))
        c=torch.zeros((3,14))
        model=DurationGRU(True)
        with torch.inference_mode():
            p,j=model(x,c)
        nested=endurance(p.exp().numpy())
        np.testing.assert_allclose(p.exp().sum(1).numpy(),1,atol=1e-6)
        self.assertTrue((np.diff(nested,axis=1)<=0).all())
        self.assertEqual(tuple(j.shape),(3,))


if __name__=="__main__":
    unittest.main(verbosity=2)
