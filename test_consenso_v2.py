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

class OfficialFallbackTests(unittest.TestCase):
    def fixture(self, game):
        _,start,_,_,_=pg.GAMES[game]
        target=(pg.dt.date.fromisoformat(start)+pg.dt.timedelta(days=365)).isoformat()
        dates=list(pg.draw_days(game,start,(pg.dt.date.fromisoformat(target)-pg.dt.timedelta(days=1)).isoformat()))
        rows=[]
        for i,day in enumerate(dates):
            d=pg.dt.date.fromisoformat(day)
            white=[5,2,3,4,1]
            bonus=i%20+1
            rows.append((day,white+[bonus]))
        return target,rows

    def texas_csv(self,game,rows):
        name={"powerball":"Powerball","megamillions":"Mega Millions"}[game]
        out=io.StringIO()
        writer=pg.csv.writer(out)
        for day,line in reversed(rows):
            d=pg.dt.date.fromisoformat(day)
            writer.writerow([name,d.month,d.day,d.year,*line]+([2] if game=="powerball" else []))
        return out.getvalue().encode("utf-8-sig")

    @patch("prospective_generate.time.sleep")
    @patch("prospective_generate.urllib.request.urlopen")
    def test_fallback_after_persistent_503(self,get,sleep):
        for game in pg.GAMES:
            with self.subTest(game=game):
                target,rows=self.fixture(game)
                get.reset_mock();sleep.reset_mock()
                get.side_effect=[urllib.error.HTTPError("https://data.ny.gov",503,"Unavailable",{},None) for _ in range(5)]+[io.BytesIO(self.texas_csv(game,rows))]
                got=pg.history(game,target)
                self.assertEqual(got,pg.validate_history(game,target,rows))
                self.assertEqual(get.call_count,6)
                self.assertEqual(get.call_args.args[0],pg.TEXAS[game])
                self.assertEqual(sleep.call_count,4)

    def test_csv_cutoff_and_hash_equivalence(self):
        for game in pg.GAMES:
            with self.subTest(game=game):
                target,rows=self.fixture(game)
                future=(target,[1,2,3,4,5,1])
                with patch("prospective_generate.urllib.request.urlopen",return_value=io.BytesIO(self.texas_csv(game,rows+[future]))):
                    tx=pg.validate_history(game,target,pg.texas_rows(game,target))
                ny=pg.validate_history(game,target,rows)
                self.assertEqual(pg.digest(tx),pg.digest(ny))
                self.assertNotIn(target,tx[0])

    def test_gap_duplicate_stale_and_out_of_range_rejected(self):
        target,rows=self.fixture("powerball")
        bad=[rows[:8]+rows[9:],rows+[rows[0]],rows[:-1],[(rows[0][0],[1,2,3,4,70,1])]+rows[1:]]
        for data in bad:
            with self.assertRaises(ValueError):
                pg.validate_history("powerball",target,data)

    def test_monday_schedule_change(self):
        self.assertEqual(list(pg.draw_days("powerball","2021-08-18","2021-08-25")),["2021-08-18","2021-08-21","2021-08-23","2021-08-25"])

    def test_both_sources_unavailable_fails_closed(self):
        target,_=self.fixture("powerball")
        with patch("prospective_generate.new_york_rows",side_effect=urllib.error.URLError("offline")),patch("prospective_generate.texas_rows",side_effect=ValueError("invalid csv")):
            with self.assertRaisesRegex(RuntimeError,"No verified official history"):
                pg.history("powerball",target)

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
