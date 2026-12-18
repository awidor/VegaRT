"""CPU checks for hardware diagnostic reporting."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from compare_nano_hardware import integrate
from nano_hardware import probe, topology


class Diagnostics(unittest.TestCase):
    def test_nodes_match_by_pci_not_enumeration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, addr in enumerate((0, 512, 256)):
                path = root / str(i)
                path.mkdir()
                (path / "properties").write_text(
                    f"simd_count {240 if i else 0}\nlocation_id {addr}\nnum_sdma_engines {i}\n")
            cards = topology(root)
            self.assertEqual(len(cards), 2)
            self.assertEqual(cards["0000:01:00.0"]["num_sdma_engines"], 2)
            self.assertIsNone(cards["0000:02:00.0"]["hive_id"])

    def test_unknown_attribute_and_no_peer_are_distinct(self):
        import json
        report = "\n".join(json.dumps(dict(gpu=i, pci="", peer=i - 1, concurrent=1,
            cooperative=1, map_host=1, mask48=-1, cus=60)) for i in range(2))
        with patch("nano_hardware.subprocess.check_output", return_value=report):
            cards = probe("unused")
        self.assertIsNone(cards[0]["peer"])
        self.assertEqual(cards[1]["peer"], 0)
        self.assertIsNone(cards[1]["mask48"])

    def test_power_integration_uses_actual_sample_spacing(self):
        self.assertIsNone(integrate([(0, 10)]))
        self.assertEqual(integrate([(1, 200), (1.5, 300), (3, 300)]), 575)


if __name__ == "__main__":
    unittest.main()
