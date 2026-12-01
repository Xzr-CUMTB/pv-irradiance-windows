"""Independent small and measured-window checks for the P07 mechanism."""
from itertools import groupby
import unittest

import numpy as np
import pandas as pd

from acquire import OUTPUT
from bridge import grid_distance
from windows import contiguous, cross_hour, longest_signal, paired_window


class WindowsTest(unittest.TestCase):
    def test_missing_minute_is_not_a_pass(self):
        data=np.full((1,60),620.)
        data[0,0]=np.nan
        start,anywhere,delay=contiguous(data,600,15)
        self.assertFalse(start[0])
        self.assertTrue(anywhere[0])
        self.assertEqual(delay[0],1)

    def test_length_sixty_includes_last_minute(self):
        data=np.full((1,60),620.)
        data[0,-1]=590
        self.assertFalse(contiguous(data,600,60)[1][0])
        self.assertEqual(longest_signal(data,600)[0],59)

    def test_cross_hour_labels_need_next_hour(self):
        data=np.full((2,60),500.)
        data[0,54:]=800.
        data[1,:9]=800.
        found,eligible=cross_hour(data,600,15,np.full(2,True))
        self.assertTrue(found[0] and eligible[0])
        self.assertFalse(eligible[1])
        self.assertFalse(contiguous(data[:1],600,15)[1][0])

    def test_nonoverlapping_pair(self):
        data=np.full((2,60),800.)
        with self.assertRaises(ValueError):
            paired_window(data,np.full(2,30.),600,15,np.full(2,True),gap=-1)
        counts,witness=paired_window(data,np.full(2,30.),600,15,np.full(2,True),witness=True)
        self.assertGreater(counts["four_11"],0)
        self.assertTrue((witness.second_offset_min>=witness.first_offset_min+15).all())

    def test_same_location_distance(self):
        self.assertEqual(grid_distance(30,110,30,110),0)
        self.assertAlmostEqual(grid_distance(0,0,0,1),111.1949266,places=5)

    @unittest.skipUnless((OUTPUT / "window_witnesses.csv").is_file(), "Run the physical comparison to check archived witnesses")
    def test_actual_witnesses_independent_runner(self):
        n=pd.read_parquet(OUTPUT/"new_minutes.parquet",columns=["utc","support_id","ghi","measured_poa"])
        observations={id_: d.set_index("utc") for id_,d in n.groupby("support_id")}
        w=pd.read_csv(OUTPUT/"window_witnesses.csv")
        actual=0
        columns=["hour_utc","hourly_proxy_wm2","window_min_wm2","start_delay_min"]
        for support,field in (("NOAA_SURFRAD_DRA","ghi"),("NOAA_SURFRAD_PSU","ghi"),("NREL_PVDAQ_4","measured_poa")):
            x=w.loc[w.support_id.eq(support)&w.signal.eq(field),columns]
            picks=x.iloc[np.linspace(0,len(x)-1,8).astype(int)]
            for row in picks.itertuples(index=False):
                axis=pd.date_range(row.hour_utc, periods=60, freq="min")
                sel=observations[support].loc[axis,field]
                arr=sel.to_numpy()
                self.assertTrue(np.isfinite(arr).all())
                self.assertAlmostEqual(np.mean(arr),row.hourly_proxy_wm2,places=8)
                i=0
                starts=[]
                for eligible, run in groupby(arr>=600):
                    length=len(list(run))
                    if eligible and length>=15:
                        starts.append(i)
                    i+=length
                self.assertEqual(starts[0],row.start_delay_min)
                self.assertAlmostEqual(min(arr[starts[0]:starts[0]+15]),row.window_min_wm2,places=8)
                actual+=1
        self.assertEqual(actual,24)


if __name__=="__main__":
    unittest.main(verbosity=2)
