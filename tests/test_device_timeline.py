"""Check paired timestamp exports without accelerator access."""
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import device_timeline as timeline


class DeviceTimelineTest(unittest.TestCase):
    def test_controller_mapping_and_overflow(self):
        folder = unittest.mock.MagicMock()
        (folder/"wrapper.log").read_text.return_value = "[MAP] mid1=accel6/uverbs0"
        report = unittest.mock.Mock()
        report.name = "profiling_accel6_1_spmu.res"
        folder.glob.return_value = [report]
        raw = "".join(f"=== hbm{i//2}_mc{i%2}_cs_spmu SPMU result ===\n"
                      + "".join(f"1,000 : [{k}] event\n" for k in (27, 28, 52, 72, 75, 76))
                      + "Overflow flag : 0\n" for i in range(12))
        report.read_text.return_value = raw
        self.assertEqual(timeline.controller_events(folder, 1), [[report.name] + [12000]*6])
        folder.glob.assert_called_once_with("*_accel6_*_spmu.res")
        self.assertEqual(timeline.controller_events(folder, 6), [])
        report.read_text.return_value = raw.replace("flag : 0", "flag : 1", 1)
        with self.assertRaisesRegex(ValueError, "unreliable"):
            timeline.controller_events(folder, 1)

    def test_source_candidates_exclude_unknown_ops(self):
        keys = ("banz_packed_gu", "MME_8x4096x2048", "native_rank_sum4", "absent", "../x")
        views = {"a": {"rows": [[0, 0, "", 0, k] for k in keys]}}
        result = timeline.source_map(views, Path(__file__).resolve().parents[1])
        self.assertEqual(set(keys[:3]), result.keys())
        self.assertTrue(result[keys[0]][0].endswith("banz_prmoe_f8mac_gu_swiglu_fp8.c"))
        self.assertIn("compile_rank_sum", result[keys[2]][2][0])

    def test_reads_and_vendor_comparison(self):
        log, manifest = unittest.mock.Mock(), unittest.mock.Mock()
        manifest.read_text.return_value = "abc  a.bin\nxyz  b.bin\n"
        log.open.return_value = io.StringIO(
            'FW_FILE {"name":"a.bin","accessed":true,"sha256":"abc"}\n'
            'FW_FILE {"name":"b.bin","accessed":true,"sha256":"patched"}\n'
            'FW_FILE {"name":"c.bin","accessed":false,"sha256":"unused"}\n')
        self.assertEqual(timeline.firmware_matches(log, manifest),
                         [["a.bin", "abc", True], ["b.bin", "patched", False]])

    def setUp(self):
        self.a = (0, 1, 0)
        self.b = (0, 2, 1)
        self.unused = (0, 3, 1)
        self.old = {self.a: ("TPC_1", 3, 2**32-104, 2**32-96, 8),
                    self.b: ("MME", 0, 2**32-92, 2**32-84, 1),
                    self.unused: ("TPC_1", 1, 12, 24, 2)}
        self.new = {self.a: ("TPC_1", 3, 2**32-4, 4, 8),
                    self.b: ("MME", 0, 8, 16, 1), self.unused: self.old[self.unused]}

    def run_pair(self):
        with patch.object(timeline, "snapshot", side_effect=[(1, self.old), (2001, self.new)]):
            return timeline.pair(Path("device_b1_m0_s5.ticks"), {(0, "TPC_1"): "gate"})

    def host_rows(self, end=120, dropped=0, child_end=118):
        text = ("id,parent,layer,name,start_ns,end_ns,a,b,c\n"
                f"-1,-2,-1,step,100,{end},1,{dropped},2\n"
                "0,-1,-1,submit,104,119,0,0,0\n"
                f"1,0,4,scal_submit,105,{child_end},0,0,0\n")
        with patch.object(timeline, "snapshot", return_value=(120, {})), \
             patch.object(Path, "glob", return_value=[Path("host.csv")]), \
             patch.object(Path, "open", return_value=io.StringIO(text)):
            return timeline.host_spans(Path("device_b8_m5_s5.ticks"))

    def test_host_anchor(self):
        self.assertEqual(self.host_rows()[-1], ["scal_submit", 0, 5, 18, 4])
        self.assertEqual(self.host_rows(end=121), [])
        with self.assertRaises(ValueError):
            self.host_rows(dropped=1)
        with self.assertRaises(ValueError):
            self.host_rows(child_end=120)

    def test_wrap_and_exclude_unreplayed(self):
        rows, scale, gap = self.run_pair()
        self.assertEqual((scale, gap), (20, 2000))
        self.assertEqual([r[4:7] for r in rows], [["gate", 0, 8], ["MME", 12, 8]])

    def test_snapshot_reads_the_queue_mask(self):
        text = "7,0,1,2,MME_6x5120x24,0,100,300,0x3\n7,0,1,3,TPC_1,4,300,400\n"
        with patch.object(Path, "open", return_value=io.StringIO(text)):
            host, ops = timeline.snapshot(Path("device_b1_m0_s5.ticks"))
        self.assertEqual(host, 7)
        self.assertEqual(ops[0, 1, 2], ("MME_6x5120x24", 0, 100, 300, 3))
        self.assertEqual(ops[0, 1, 3], ("TPC_1", 4, 300, 400, 16))  # a row without the mask: the lane's bit
        with patch.object(Path, "open", return_value=io.StringIO("7,0,1,2,MME,0,1,2,0x3,9\n")):
            with self.assertRaisesRegex(ValueError, "fields"):
                timeline.snapshot(Path("device_b1_m0_s5.ticks"))

    def test_pair_carries_the_mask_and_the_page_draws_every_queue(self):
        self.old[self.b] = ("MME", 0, 2**32-92, 2**32-84, 3)
        self.new[self.b] = ("MME", 0, 8, 16, 3)
        rows, _, _ = self.run_pair()
        self.assertEqual({r[4]: r[9] for r in rows}, {"gate": 8, "MME": 3})
        self.assertIn("lanesOf", timeline.PAGE)
        self.assertIn("raw_end,mask,", timeline.PAGE)

    def test_changed_mask(self):
        self.new[self.b] = ("MME", 0, 8, 16, 3)
        with self.assertRaisesRegex(ValueError, "invalid sample"):
            self.run_pair()

    def test_bad_order(self):
        self.new[self.b] = ("MME", 0, 24, 16, 1)
        with self.assertRaises(ValueError):
            self.run_pair()

    def test_unmatched_name(self):
        self.new[self.b] = ("TPC_1", 0, 8, 16, 1)
        with self.assertRaises(ValueError):
            self.run_pair()


if __name__ == "__main__":
    unittest.main()
