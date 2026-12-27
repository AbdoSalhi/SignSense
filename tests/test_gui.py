"""Real Tk widgets and worker error handling; no learned predictions are simulated."""
import tempfile
import time
import unittest
from pathlib import Path
from signsense.common import write_json,ROOT,read_json


class GuiTests(unittest.TestCase):
    def test_start_without_source_and_missing_models_stop_close(self):
        from signsense.gui import App
        with tempfile.TemporaryDirectory() as folder:
            cfg=read_json(ROOT/"config.json")
            cfg["detector"]="missing_detector.pt"; cfg["classifier"]="missing_classifier.pt"
            path=Path(folder)/"config.json"; write_json(path,cfg)
            app=App(path); app.withdraw()
            try:
                app.start(); self.assertIn("Choisir",app.status.get())
                app.source=("image","not_real.jpg")
                app.start()
                deadline=time.monotonic()+5
                while time.monotonic()<deadline:
                    app.update()
                    if app.thread and not app.thread.is_alive() and str(app.start_button["state"])=="normal": break
                    time.sleep(.01)
                self.assertFalse(app.thread.is_alive())
                self.assertIn("Trained models missing",app.detail["text"])
                self.assertEqual(str(app.stop_button["state"]),"disabled")
                app.stop(); self.assertTrue(app.stop_event.is_set())
            finally:
                app.close()


if __name__=="__main__": unittest.main()
