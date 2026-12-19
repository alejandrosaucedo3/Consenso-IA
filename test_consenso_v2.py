import unittest
import io
import urllib.error
from unittest.mock import patch
import prospective_generate as pg
import numpy as np
import consenso_v2 as v
class HistoryRetryTests(unittest.TestCase):
    @patch("prospective_generate.time.sleep")
    @patch("prospective_generate.urllib.request.urlopen")
    def test_retries_503(self, get, sleep):
        get.side_effect = [
            urllib.error.HTTPError("https://data.ny.gov", 503, "Unavailable", {}, None),
            io.BytesIO(b'[{"ok": true}]'),
        ]
        self.assertEqual(pg.fetch_history_json("https://data.ny.gov"), [{"ok": True}])
        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once_with(4)

    @patch("prospective_generate.time.sleep")
    @patch("prospective_generate.urllib.request.urlopen")
    def test_permanent_http_error_fails_immediately(self, get, sleep):
        get.side_effect = urllib.error.HTTPError("https://data.ny.gov", 404, "Not found", {}, None)
        with self.assertRaises(urllib.error.HTTPError):
            pg.fetch_history_json("https://data.ny.gov")
        self.assertEqual(get.call_count, 1)
        sleep.assert_not_called()

    @patch("prospective_generate.time.sleep")
    @patch("prospective_generate.urllib.request.urlopen")
    def test_exhaustion_fails_without_inventing_data(self, get, sleep):
        get.side_effect = urllib.error.URLError("temporarily unavailable")
        with self.assertRaises(urllib.error.URLError):
            pg.fetch_history_json("https://data.ny.gov")
        self.assertEqual(get.call_count, 5)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [4,8,16,32])

class V2Tests(unittest.TestCase):
    def test_tie_and_diversity(self):
        a=np.ones(69);z=np.ones(26)
        self.assertEqual(v.top(a,z),[1,2,3,4,5,1])
        ls=v.diversify(a,z,np.random.default_rng(2))
        self.assertEqual(ls[-1],[1,2,3,4,5,1])
        self.assertEqual(len(set(x for l in ls for x in l[:5])),20)
    def test_make(self):
        rng=np.random.default_rng(4)
        names=["intervals","markov","chronos","lightgbm","lstm","timesfm","timesfm3","ensemble_three","ensemble_all"]
        def l():return v.sample(np.ones(69),np.ones(26),rng)
        r={"target":"2026-12-16","lines":{k:[l() for _ in range(5)] for k in names}}
        ls,meta=v.make("powerball",r,[],[l() for _ in range(60)])
        self.assertEqual(meta["stacking"],"deferred_until_10_resolved_draws")
        self.assertEqual(ls["v1_ensemble_all"],r["lines"]["ensemble_all"][:4])
        self.assertEqual(len(ls),12)
        for lines in ls.values():
            self.assertEqual(len(lines),4)
            for line in lines:
                self.assertEqual(len(set(line[:5])),5)
                self.assertTrue(all(1<=n<=69 for n in line[:5]))
                self.assertTrue(1<=line[5]<=26)
        prior=[(r,l()) for _ in range(10)]
        self.assertEqual(v.make("powerball",r,prior,[l() for _ in range(60)])[1]["stacking"],"fitted")
    def test_mc(self):
        r={"lines":{"a":[[1,2,3,4,5,1]]*4}}
        result=v.null_mc([(r,[1,2,3,4,5,1])],["a"],69,26,123,nsim=10000)["a"]
        self.assertEqual(result["observed_joint"],24)
        self.assertLess(abs(result["null_mean"]-4*(25/69+1/26)),.12)
        self.assertLess(result["conditional_tail_fraction"],.01)
if __name__=="__main__":unittest.main()
