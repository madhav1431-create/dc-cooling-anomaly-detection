"""Exercise the bundled dashboard and frozen scorer using synthetic snapshots."""
from importlib.util import find_spec
from pathlib import Path
import unittest
from unittest.mock import patch

APP = Path(__file__).with_name("app.py")
HEADER = b"TEI,TEO,TCI,TCO,TRE,TRC,T_suc,TR_dis\n"
READINGS = (HEADER + b"10,7,28,32,4,38,7,51\n"
            b"10,7,28,32.9,4,40,7,51\n"
            b"10,7,28,32.9,4,38,7,51\n"
            b"10,7,28,33,4,38,7,51\n")


@unittest.skipUnless(find_spec("streamlit"), "Optional local dashboard needs Streamlit")
class Dashboard(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.segmented_control[0].value, "RP-1043")
        self.assertEqual(app.radio[0].value, "Combined")
        self.assertFalse(app.checkbox[0].value)
        self.app = app.segmented_control[0].set_value("FrostByte").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(app.button[0].disabled)
        self.assertIn("Download synthetic example", [button.label for button in app.get("download_button")])

    def analyze(self, data):
        self.app.file_uploader[0].upload("test.csv", data, "text/csv").run()
        self.assertFalse(self.app.metric)
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)

    def test_rules_review_and_reset(self):
        app = self.app
        self.analyze(READINGS)
        self.assertFalse(app.error)
        self.assertEqual([metric.value for metric in app.metric], ["4", "1", "2", "1", "1", "3", "2"])
        with patch("frostbyte.inference.score_csv", side_effect=AssertionError("Unexpected rescore")):
            app.radio[0].set_value("Sensitive v4").run()
            self.assertEqual(app.metric[1].value, "3")
            app.radio[0].set_value("Improved v5").run()
            self.assertEqual(app.metric[1].value, "2")
            app.radio[1].set_value("For review").run()
            self.assertEqual(app.dataframe[0].value["csv_row"].tolist(), [4])
            app.radio[1].set_value("Changed vs guarded (v5)").run()
            row = app.dataframe[0].value
            self.assertEqual(row["csv_row"].tolist(), [3])
            self.assertEqual(row["diagnosis"].tolist(), ["Reduced condenser flow"])
            self.assertIn("Download all predictions", [button.label for button in app.get("download_button")])
        app.segmented_control[0].set_value("RP-1043").run()
        self.assertFalse(app.exception)
        self.assertNotIn("frostbyte_result", app.session_state)
        self.assertEqual(app.file_uploader[0].key, "rp1043_upload")

    def test_invalid_replacement_and_clear(self):
        app = self.app
        self.analyze(READINGS)
        self.assertIn("frostbyte_result", app.session_state)
        app.file_uploader[0].clear().run()
        self.assertNotIn("frostbyte_result", app.session_state)
        for data in (READINGS.replace(b"TEI", b"TEO"), READINGS.replace(b"32,", b"nan,")):
            self.analyze(data)
            self.assertTrue(app.error)
            self.assertFalse(app.metric)
            self.assertNotIn("frostbyte_result", app.session_state)
            app.file_uploader[0].clear().run()

    def test_comparison_tables(self):
        app = self.app
        main = app.dataframe[0].value
        self.assertEqual(main["Correct mild warnings"].round(2).tolist(), [20.34, 32.40, 32.47])
        self.assertEqual(main["False alarms"].round(2).tolist(), [0.41, 1.15, 0.00])
        for experiment in app.selectbox[0].options:
            for design in app.selectbox[1].options:
                app.selectbox[0].set_value(experiment)
                app.selectbox[1].set_value(design).run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertEqual(len(app.dataframe[0].value), 3)
        self.assertAlmostEqual(app.dataframe[0].value.iloc[2]["Correct mild warnings"], 26.55, places=2)
