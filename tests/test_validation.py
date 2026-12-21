import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"tools")]
from ami.validation import band_profile
from reproduce import compare, git_blob_id, verify_sources, measure_file, MANIFEST


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.fs = 48000
        self.t = np.arange(self.fs)/self.fs
        self.signal = np.sin(2*np.pi*734*self.t)

    def test_sine_frequency_and_crest(self):
        r = band_profile(self.signal, self.fs)
        self.assertAlmostEqual(r["centroidHz"], 734, places=5)
        self.assertAlmostEqual(r["crestDb"], 20*np.log10(np.sqrt(2)), places=5)
        self.assertGreater(r["bandFractions"]["0_1000"], 0.999999)

    def test_relative_gain_invariance_and_energy_fractions(self):
        x = self.signal + .5*np.sin(2*np.pi*1615*self.t)
        a,b = (band_profile(v,self.fs) for v in (x, 7*x))
        for band in a["bandFractions"]:
            self.assertAlmostEqual(a["bandFractions"][band], b["bandFractions"][band], places=12)
        self.assertAlmostEqual(a["bandFractions"]["0_1000"], .8, places=7)
        self.assertAlmostEqual(a["bandFractions"]["1000_2000"], .2, places=7)
        self.assertAlmostEqual(sum(a["bandFractions"].values()), 1)
        self.assertAlmostEqual(a["centroidHz"], b["centroidHz"], places=10)

    def test_invalid_signal_and_band_edges(self):
        for x in (np.zeros(100), np.ones(100), [1,2,float("nan")], [[1,2,3]], []):
            with self.subTest(x=np.shape(x)), self.assertRaises(ValueError):
                band_profile(x,self.fs)
        for edges in ((0,2000,1000), (0,25000), (0,0), (-1,10)):
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                band_profile(self.signal,self.fs,edges)

    def test_archive_manifest(self):
        manifest = json.loads(MANIFEST.read_text())
        self.assertEqual(verify_sources(ROOT,manifest), 10)

    def test_hash_detects_changed_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"source"
            p.write_bytes(b"old")
            manifest = {"sourceFiles":{"source":git_blob_id(b"old")}}
            self.assertEqual(verify_sources(Path(tmp),manifest), 1)
            p.write_bytes(b"new")
            with self.assertRaises(ValueError):
                verify_sources(Path(tmp),manifest)

    def test_comparison_detects_change_or_mismatched_labels(self):
        row = dict(sample="A",phase="early",**band_profile(self.signal,self.fs))
        tol = {"centroidHz":1e-4,"crestDb":1e-5,"bandFractions":1e-7}
        self.assertTrue(compare([row],[row],tol)[0]["passed"])
        self.assertFalse(compare([dict(row,centroidHz=735)],[row],tol)[0]["passed"])
        with self.assertRaises(ValueError):
            compare([dict(row,sample="B")],[row],tol)
        with self.assertRaises(ValueError):
            compare([row,row],[row],tol)

    def test_raw_waveform_length_and_format(self):
        manifest = {"sampleRateHz":self.fs,"durationSeconds":1,
                    "bandEdgesHz":[0,1000,2000,4000,8000],
                    "windowsSeconds":{"early":[0,.25]}}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"wave.f64"
            self.signal.astype("<f8").tofile(p)
            self.assertAlmostEqual(measure_file(p,"A",manifest)[0]["centroidHz"],734,delta=.01)
            p.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                measure_file(p,"A",manifest)


if __name__ == "__main__":
    unittest.main()
