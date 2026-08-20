from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from format_utils import (
    make_catalog_label,
    resolve_catalog_path,
    sorted_shape_keys,
    validate_h3_shapes,
    validate_packed_shapes,
)


class FormatUtilsTests(unittest.TestCase):
    def test_shape_keys_are_numeric(self):
        self.assertEqual(
            sorted_shape_keys(["latent_shape_1", "other", "latent_shape_0"]),
            ["latent_shape_0", "latent_shape_1"],
        )

    def test_packed_h3_shapes(self):
        video = (1, 24, 7, 32, 48)
        audio = (1, 32, 2, 37)
        width = 24 * 7 * 32 * 48 + 32 * 2 * 37
        validate_packed_shapes((1, 1, width), (video, audio))
        validate_h3_shapes((video, audio))

    def test_rejects_swapped_h3_streams(self):
        with self.assertRaisesRegex(ValueError, "video latent"):
            validate_h3_shapes(((1, 32, 2, 37), (1, 24, 7, 32, 48)))

    def test_accepts_nonstandard_temporal_lengths(self):
        for video_t, audio_t in ((1, 1), (3, 17), (13, 101), (37, 207)):
            with self.subTest(video_t=video_t, audio_t=audio_t):
                validate_h3_shapes(
                    ((1, 24, video_t, 32, 48), (1, 32, 2, audio_t))
                )

    def test_rejects_empty_temporal_dimension(self):
        with self.assertRaisesRegex(ValueError, "audio latent"):
            validate_h3_shapes(((1, 24, 13, 32, 48), (1, 32, 2, 0)))

    def test_rejects_h3_batch_greater_than_one(self):
        with self.assertRaisesRegex(ValueError, "batch size 1"):
            validate_h3_shapes(((2, 24, 7, 32, 48), (2, 32, 2, 37)))

    def test_catalog_path_stays_inside_root(self):
        root = os.path.join(os.getcwd(), "_nonexistent_test_root")
        label = make_catalog_label("input", os.path.join("h3", "clip.latent"))
        resolved = resolve_catalog_path(label, {"input": root, "output": root})
        self.assertEqual(resolved, os.path.realpath(os.path.join(root, "h3", "clip.latent")))

        with self.assertRaisesRegex(ValueError, "outside"):
            resolve_catalog_path("input::../escape.latent", {"input": root, "output": root})


if __name__ == "__main__":
    unittest.main()
