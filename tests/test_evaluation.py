"""Offline regression tests. Only NumPy is required."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.compare_egoper_runs import parse_error_detection, select_run_dir
from scripts.setup_loaders import setup
from utils.evaluation import (
    create_run_directory, evaluation_split, prepare_run, scoring_labels, split_ids, validation_directory,
)
from utils.metrics import computeIoU_acc, get_labels_start_end_time, mstcn_f_score


class SegmentMetricsTest(unittest.TestCase):
    def test_wrong_class_at_zero_threshold(self):
        self.assertEqual(mstcn_f_score([1, 1], [2, 2], 0)[:3], (0, 1, 1))

    def test_touching_intervals_at_zero_threshold(self):
        self.assertEqual(mstcn_f_score([1, 0], [0, 1], 0, [0])[:3], (0, 1, 1))

    def test_last_frame_is_not_dropped(self):
        labels = [1, 1, 2]
        self.assertEqual(get_labels_start_end_time(labels), ([1, 2], [0, 2], [2, 3]))
        self.assertEqual(mstcn_f_score(labels, labels, 0.5)[:3], (2, 0, 0))

    def test_iou_threshold_is_inclusive(self):
        self.assertEqual(mstcn_f_score([1, 0], [1, 1], 0.5, [0])[:3], (1, 0, 0))
        self.assertEqual(mstcn_f_score([1, 0], [1, 1], 0.51, [0])[:3], (0, 1, 1))

    def test_only_one_prediction_matches_a_segment(self):
        self.assertEqual(mstcn_f_score([1, 0, 1], [1, 1, 1], 0, [0])[:3], (1, 1, 0))

    def test_empty_or_all_background(self):
        self.assertEqual(mstcn_f_score([], [], 0)[:3], (0, 0, 0))
        self.assertEqual(mstcn_f_score([1], [0], 0, [0])[:3], (0, 1, 0))

    def test_no_omission_support_is_distinct_from_zero_recall(self):
        self.assertEqual(computeIoU_acc([], []), (None, None))
        self.assertEqual(computeIoU_acc([set()], [{1}]), (0, 0))


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.task = self.root / "tea"
        self.task.mkdir()
        self.cfg = dict(root_data_dir=self.root, dataset_name="tea", naming="EgoPER",
                        train_split="training", val_split="validation", test_split="test")

    def write(self, name, data):
        (self.task / (name + ".txt")).write_text(data, encoding="utf-8")

    def test_training_can_select_without_any_test_files(self):
        self.write("training", "a\nb\n")
        self.write("validation", "c\n")
        first = split_ids(self.cfg, is_eval=False)
        self.assertEqual(first, {"train": ["a", "b"], "val": ["c"]})
        self.assertEqual(first[evaluation_split(is_training=True)], ["c"])
        self.write("test", "unrelated\nunrelated\n")
        self.assertEqual(first, split_ids(self.cfg, is_eval=False))

    def test_evaluation_does_not_need_training_or_validation(self):
        self.write("test", "z\n")
        splits = split_ids(self.cfg, is_eval=True)
        self.assertEqual(splits, {"test": ["z"]})
        self.assertEqual(splits[evaluation_split(is_training=False)], ["z"])

    def test_split_leaks_are_rejected(self):
        self.write("training", "a\nb")
        self.write("validation", "b\nc")
        with self.assertRaisesRegex(ValueError, "overlap"):
            split_ids(self.cfg, is_eval=False)
        self.cfg["val_split"] = "test"
        with self.assertRaisesRegex(ValueError, "test split"):
            split_ids(self.cfg, is_eval=False)

    def test_captaincook_legacy_config_holds_out_training_videos(self):
        self.cfg.update(naming="CaptainCook4D", val_split="training")
        self.write("training", "e\nd\nc\nb\na")
        splits = split_ids(self.cfg, is_eval=False)
        self.assertEqual(splits["val"], ["a"])
        self.assertEqual(set(splits["train"]), set("bcde"))

    def test_class_policy_uses_the_mapping(self):
        mapping = {"Normal": 0, "Error_Slip": 1, "Other": 2}
        self.assertEqual(scoring_labels("EgoPER", mapping), ["Normal"])
        self.assertEqual(scoring_labels("CaptainCook4D", mapping), ["Normal", "Other"])

    def test_evaluation_and_validation_outputs_are_exclusive(self):
        path = create_run_directory(self.task, "eval", "named_run")
        first = validation_directory(path, 1)
        self.assertNotEqual(first, validation_directory(path, 2))
        with self.assertRaises(FileExistsError):
            create_run_directory(self.task, "eval", "named_run")
        with self.assertRaises(FileExistsError):
            validation_directory(path, 1)

    def test_legacy_runner_arguments(self):
        args = SimpleNamespace(config="smoke.json", eval=False, vis=False, dir="best")
        checkpoint, run = prepare_run(self.task, args)
        self.assertIsNone(checkpoint)
        self.assertTrue(run.name.startswith("best_"))
        (run / "best_checkpoint.pth").touch()
        args.eval, args.dir = True, run.name
        checkpoint, output = prepare_run(self.task, args)
        self.assertEqual(checkpoint, run / "best_checkpoint.pth")
        self.assertTrue(output.name.startswith("eval_"))

    def test_missing_checkpoint_does_not_reserve_an_output(self):
        args = SimpleNamespace(eval=True, dir="unused", load_dir="chosen", save_dir="eval_result")
        with self.assertRaises(FileNotFoundError):
            prepare_run(self.task, args)
        self.assertFalse((self.task / "eval_result").exists())
        (self.task / "chosen").mkdir()
        (self.task / "chosen" / "best_checkpoint.pth").touch()
        checkpoint, output = prepare_run(self.task, args)
        self.assertEqual(checkpoint.parent.name, "chosen")
        self.assertEqual(output.name, "eval_result")

    def test_compare_requires_unambiguous_input(self):
        parent = self.root / "ckpts" / "EgoPER" / "tea"
        for name in ("vm_1", "vm_2"):
            (parent / name / "log").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            select_run_dir(self.root, "tea", "vm")
        self.assertEqual(select_run_dir(self.root, "tea", "vm_1"), parent / "vm_1")

    def test_omission_log_without_support_and_broken_log(self):
        path = self.task / "error_detection.txt"
        path.write_text("Avg F1@0.500: 34.5\n|oIoU:NA|oAcc:NA|valid_sequences:0|")
        self.assertIsNone(parse_error_detection(path)["omit_oiou"])
        path.write_text("Avg F1@0.500: 34.5")
        with self.assertRaises(ValueError):
            parse_error_detection(path)

    def test_modified_loaders_are_preserved(self):
        path = self.task / "gtg_dataset_loader.py"
        path.write_bytes(b"local changes")
        with patch("scripts.setup_loaders.urlopen") as download:
            with self.assertRaisesRegex(ValueError, "Checksum"):
                setup(self.task)
            download.assert_not_called()
        self.assertEqual(path.read_bytes(), b"local changes")


if __name__ == "__main__":
    unittest.main()
