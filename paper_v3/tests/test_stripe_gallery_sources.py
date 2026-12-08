"""Check compressed and HTTP-decoded BSDS transfers without network access."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import tarfile
import unittest

from paper_v3.experiments.stripe_gallery_synthetic import extract_photos


class GalleryArchiveTest(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.photo = Path(self.folder.name) / "test.jpg"
        self.payload = b"a pinned sample"
        stream = BytesIO()
        with tarfile.open(fileobj=stream, mode="w") as bundle:
            member = tarfile.TarInfo("images/test.jpg")
            member.size = len(self.payload)
            bundle.addfile(member, BytesIO(self.payload))
        self.tar = stream.getvalue()
        self.tgz = gzip.compress(self.tar)
        self.spec = dict(member_folder="images", archive_sha256=sha256(self.tgz).hexdigest(),
                         archive_tar_sha256=sha256(self.tar).hexdigest(),
                         files={"test.jpg": sha256(self.payload).hexdigest()})

    def test_both_registered_transfers_extract_identical_bytes(self):
        for data in (self.tgz, self.tar):
            with self.subTest(size=len(data)):
                extract_photos(BytesIO(data), self.spec, [self.photo])
                self.assertEqual(self.photo.read_bytes(), self.payload)
                self.photo.unlink()

    def test_unregistered_archive_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "archive SHA-256"):
            extract_photos(BytesIO(self.tar + b"changed"), self.spec, [self.photo])
        self.assertFalse(self.photo.exists())

    def test_photo_hash_is_checked_before_writing(self):
        self.spec["files"]["test.jpg"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "photo SHA-256"):
            extract_photos(BytesIO(self.tgz), self.spec, [self.photo])
        self.assertFalse(self.photo.exists())
