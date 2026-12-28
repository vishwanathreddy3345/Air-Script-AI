import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image, ImageDraw
import prepare_dataset as dataset
from character_image import preprocess
from predict import to_input, predict


class Phase5Tests(unittest.TestCase):
    def test_blank_rejected(self):
        self.assertIsNone(preprocess(Image.new('RGB', (80, 60), 'white')))
        with self.assertRaises(ValueError):
            to_input(Image.new('RGB', (80, 60), 'white'))

    def test_crop_proportions_and_center(self):
        img = Image.new('RGB', (100, 100), 'white')
        ImageDraw.Draw(img).rectangle((60, 10, 69, 49), fill='black')
        out = preprocess(img)
        ys, xs = np.where(out > .5)
        self.assertEqual((np.ptp(xs)+1, np.ptp(ys)+1), (5, 20))
        self.assertAlmostEqual(float(xs.mean()), 14)
        self.assertAlmostEqual(float(ys.mean()), 13.5)
        np.testing.assert_array_equal(out, to_input(img))

    def test_thin_mark_survives(self):
        img = Image.new('RGB', (640, 480), 'white')
        draw = ImageDraw.Draw(img)
        for box in [(100, 50, 109, 449), (499, 50, 508, 449), (300, 200, 304, 204)]:
            draw.rectangle(box, fill='black')
        self.assertGreater(float(preprocess(img)[:, 12:17].sum()), 0)

    def test_invalid_tensor(self):
        for array in [np.zeros((10, 10)), np.full((28, 28), np.nan), np.full((28, 28), 2)]:
            with self.assertRaises(ValueError):
                to_input(array)

    def test_top_k_validation(self):
        for k in [0, 63]:
            with self.assertRaises(ValueError):
                predict(np.zeros((28, 28)), k)

    def archive(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w') as z:
            for name in dataset.WANTED:
                z.writestr(name, b'test member')
        return buf.getvalue()

    def test_cache_needs_no_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            archive = raw/'gzip.zip'
            archive.write_bytes(self.archive())
            with patch.object(dataset, 'RAW', raw), patch.object(dataset, 'ZIP_PATH', archive), patch.object(dataset, 'remote_size', side_effect=AssertionError('network')):
                result = dataset.download()
                self.assertEqual(result['bytes'], archive.stat().st_size)

    def test_missing_download_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            archive = raw/'gzip.zip'
            with patch.object(dataset, 'RAW', raw), patch.object(dataset, 'ZIP_PATH', archive), patch.object(dataset, 'remote_size', return_value=None), patch('urllib.request.urlopen', return_value=io.BytesIO(self.archive())):
                dataset.download()
                self.assertTrue(archive.exists())


if __name__ == '__main__':
    unittest.main()