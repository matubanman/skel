#!/usr/bin/env python3

import os
import sys
import unittest


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from coop_nav2.compact_codec import (  # noqa: E402
    CompactCodecError,
    compress_payload,
    decode_global_raw,
    decode_local_raw,
    decompress_payload,
    encode_global_raw,
    encode_local_raw,
)


class CompactCodecTest(unittest.TestCase):
    def test_local_round_trip_preserves_cell_centres_and_segments(self):
        ox, oy, res = -12.25, 3.5, 0.05
        points = [(10, 20, 0.35), (11, 20, 0.40), (10, 20, 0.20)]
        paths = [[(10, 20), (11, 20), (12, 21)],
                 [(30, 40), (40000, 50000)]]
        raw = encode_local_raw(ox, oy, res, points, paths)
        compressed, raw_size, crc = compress_payload(raw)
        decoded_raw = decompress_payload(compressed, raw_size, crc)
        decoded_points, segments, meta = decode_local_raw(decoded_raw)

        self.assertEqual(raw, decoded_raw)
        self.assertEqual(meta["point_count"], 2)
        self.assertEqual(meta["path_count"], 2)
        self.assertEqual(decoded_points[0],
                         (ox + 10.5 * res, oy + 20.5 * res, 0.35))
        self.assertEqual(decoded_points[1],
                         (ox + 11.5 * res, oy + 20.5 * res, 0.40))
        self.assertEqual(len(segments), 3)

    def test_global_round_trip_preserves_values_and_edge_coordinates(self):
        nodes = [
            (0.1, 0.2, 0.3, 3, 1, 7),
            (1.1, 1.2, 0.4, 2, 2, 8),
            (2.1, 2.2, 0.5, 1, 3, 9),
        ]
        edges = [((0.1, 0.2), (1.1, 1.2)),
                 ((1.1, 1.2), (2.1, 2.2))]
        raw = encode_global_raw(nodes, edges)
        decoded_nodes, decoded_edges = decode_global_raw(raw)
        self.assertEqual(decoded_nodes, nodes)
        self.assertEqual(decoded_edges, edges)

    def test_crc_rejects_corruption(self):
        raw = encode_local_raw(0.0, 0.0, 0.05, [], [])
        compressed, raw_size, crc = compress_payload(raw)
        with self.assertRaises(CompactCodecError):
            decompress_payload(compressed, raw_size, crc ^ 1)


if __name__ == "__main__":
    unittest.main()
