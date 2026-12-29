"""A synthetic pack exercises the real stripe reader, alignment and corruption checks."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import cache as c


class CacheTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        top = Path(temp.name)
        self.model = top / "test.basalt"
        self.work, self.a, self.b = top / "install", top / "d0", top / "d1"
        for p in (self.a, self.b, self.work / "bin"):
            p.mkdir(parents=True)
        c.SIZE, c.START, c.LENGTH, c.END = 48431, 22528, 16210, 40960
        c.PAD, c.STRIPE, c.CHUNK, c.SPACE_MARGIN = (-c.LENGTH) % 4096, 8192, 3111, 0
        self.raw = bytes(x % 251 for x in range(c.SIZE))
        self.model.write_bytes(self.raw)
        c.PACK_HASH = hashlib.sha256(self.raw).hexdigest()
        c.ENGRAM_HASH = hashlib.sha256(self.raw[c.START:c.START+c.LENGTH]).hexdigest()

    def prepare(self):
        c.stage(self.model, self.work, self.a, self.b)

    def test_split_and_repeat(self):
        self.prepare()
        self.prepare()
        rows = c.json.loads((self.work / "cache-state.json").read_text())
        self.assertEqual(len(rows), 4)
        for i, off, pos, n in c.regions():
            self.assertEqual(Path(rows[2+i][0]).read_bytes()[off:off+n], self.raw[pos:pos+n])
        x = Path(str(self.model) + ".engram")
        self.assertEqual(x.read_bytes(), self.raw[c.START:c.START+c.LENGTH]+bytes(c.PAD))
        self.assertEqual(self.model.read_bytes(), self.raw)
        with Path(rows[2][0]).open("r+b") as bad:
            bad.write(b"\xff")
        with self.assertRaises(ValueError):
            self.prepare()

    def test_wrong_pack(self):
        self.model.write_bytes(bytes(c.SIZE))
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse((self.work / "cache-state.json").exists())
        self.assertFalse(list(self.a.iterdir()))

    def test_engram_only(self):
        c.stage(self.model, self.work, self.a, None)
        self.assertFalse((self.work / "bin/weight-cache.conf").exists())
        self.assertEqual(Path(str(self.model) + ".engram").stat().st_size, c.LENGTH+c.PAD)


if __name__ == "__main__":
    unittest.main()

