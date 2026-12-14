import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from results_log import RunLogger, aggregate_eval, aggregate_train, make_run_name


def _rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class AggregateTest(unittest.TestCase):
    def test_train_weighted_loss_and_epsilon_stats(self):
        out = aggregate_train([
            {"num-examples": 100, "train-loss": 1.0, "epsilon": 2.0},
            {"num-examples": 300, "train-loss": 3.0, "epsilon": 4.0},
        ])
        self.assertAlmostEqual(out["train_loss"], 2.5)
        self.assertEqual(out["epsilon_max"], 4.0)
        self.assertEqual(out["epsilon_mean"], 3.0)

    def test_train_pools_local_model_mae_by_test_size(self):
        out = aggregate_train([
            {"num-examples": 100, "train-loss": 1.0, "local-mae-kmh": 2.0, "num-test": 1},
            {"num-examples": 100, "train-loss": 1.0, "local-mae-kmh": 6.0, "num-test": 3},
        ])
        self.assertAlmostEqual(out["local_mae_kmh"], 5.0)
        self.assertNotIn("local_mae_kmh", aggregate_train([{"num-examples": 1, "train-loss": 1.0}]))

    def test_train_without_dp_has_no_epsilon(self):
        out = aggregate_train([{"num-examples": 1, "train-loss": 1.0}])
        self.assertNotIn("epsilon_max", out)

    def test_eval_pools_naive_baseline_when_present(self):
        out = aggregate_eval([
            {"num-examples": 1, "eval-loss": 0.1, "mae-kmh": 2.0, "mse-kmh": 4.0, "naive-mae-kmh": 3.0},
            {"num-examples": 3, "eval-loss": 0.3, "mae-kmh": 6.0, "mse-kmh": 36.0, "naive-mae-kmh": 7.0},
        ])
        self.assertAlmostEqual(out["naive_mae_kmh"], 6.0)
        self.assertNotIn("naive_mae_kmh", aggregate_eval([
            {"num-examples": 1, "eval-loss": 0.1, "mae-kmh": 2.0, "mse-kmh": 4.0}]))

    def test_eval_pools_finetuned_mae_and_max_epsilon(self):
        out = aggregate_eval([
            {"num-examples": 1, "eval-loss": 0.1, "mae-kmh": 2.0, "mse-kmh": 4.0,
             "ft-mae-kmh": 1.0, "ft-epsilon": 3.7},
            {"num-examples": 3, "eval-loss": 0.3, "mae-kmh": 6.0, "mse-kmh": 36.0,
             "ft-mae-kmh": 5.0, "ft-epsilon": 3.9},
        ])
        self.assertAlmostEqual(out["ft_mae_kmh"], 4.0)
        self.assertEqual(out["ft_epsilon_max"], 3.9)
        plain = aggregate_eval([{"num-examples": 1, "eval-loss": 0.1, "mae-kmh": 2.0, "mse-kmh": 4.0}])
        self.assertNotIn("ft_mae_kmh", plain)
        self.assertNotIn("ft_epsilon_max", plain)

    def test_eval_counts_finetune_divergence(self):
        out = aggregate_eval([
            {"num-examples": 1, "eval-loss": 0.1, "mae-kmh": 2.0, "mse-kmh": 4.0, "ft-mae-kmh": 2.0, "ft-diverged": 1},
            {"num-examples": 1, "eval-loss": 0.1, "mae-kmh": 2.0, "mse-kmh": 4.0, "ft-mae-kmh": 1.0, "ft-diverged": 0},
        ])
        self.assertEqual(out["n_ft_diverged"], 1)

    def test_train_reports_edge_cost_per_vd(self):
        out = aggregate_train([
            {"num-examples": 1, "train-loss": 1.0, "upload-bytes": 2048, "raw-bytes": 40960, "train-seconds": 0.2},
            {"num-examples": 1, "train-loss": 1.0, "upload-bytes": 2048, "raw-bytes": 81920, "train-seconds": 0.4},
        ])
        self.assertAlmostEqual(out["upload_kb"], 2.0)       # 每個 VD 每輪上傳量
        self.assertAlmostEqual(out["raw_kb"], 60.0)         # 若改傳原始訓練資料的平均量
        self.assertAlmostEqual(out["train_seconds_max"], 0.4)

    def test_eval_rmse_is_sqrt_of_pooled_mse(self):
        out = aggregate_eval([
            {"num-examples": 1, "eval-loss": 0.1, "mae-kmh": 2.0, "mse-kmh": 4.0},
            {"num-examples": 3, "eval-loss": 0.3, "mae-kmh": 6.0, "mse-kmh": 36.0},
        ])
        self.assertAlmostEqual(out["mae_kmh"], 5.0)
        self.assertAlmostEqual(out["rmse_kmh"], math.sqrt(28.0))
        self.assertAlmostEqual(out["eval_loss"], 0.25)


class RunLoggerTest(unittest.TestCase):
    def test_non_scalar_metric_is_skipped_not_crash(self):
        # 沒開安全閘道時也不能讓列表型指標在 float() 讓伺服器當掉
        with tempfile.TemporaryDirectory() as d:
            log = RunLogger(Path(d) / "run", config={})
            good = {"round": 1, "partition-id": 0, "num-examples": 10, "train-loss": 1.0}
            agg = log.on_train([good, {**good, "partition-id": 1, "train-loss": [0.5]}])
            self.assertEqual(agg["train_loss"], 1.0)
            ev = {"round": 1, "partition-id": 0, "num-examples": 5, "eval-loss": 0.2, "mae-kmh": 3.0, "mse-kmh": 9.0}
            log.on_eval([ev, {**ev, "partition-id": 1, "mae-kmh": [3.0]}, {**ev, "partition-id": 2, "num-examples": "5"}])
            log.on_train([{**good, "round": 2, "diverged": float("nan")}, {**good, "round": 2, "dp-steps": float("inf")}])
            log.on_eval([{**ev, "round": 2, "ft-diverged": float("nan")}])
            # 誠實 VD 都斷線、只剩自報 0 筆測試資料的回覆：本地 MAE 沒有分母，略過而不是除以零
            agg = log.on_train([{**good, "round": 3, "num-test": 0, "local-mae-kmh": 1.0}])
            self.assertNotIn("local_mae_kmh", agg)

    def test_incomplete_replies_are_skipped_not_crash(self):
        # 可用性：VD 少送欄位或送負的 MSE，不能讓紀錄程式（進而整個伺服器）當掉
        with tempfile.TemporaryDirectory() as d:
            log = RunLogger(Path(d) / "run", config={})
            good = {"round": 1, "partition-id": 0, "num-examples": 10, "train-loss": 1.0}
            log.on_train([good, {"round": 1, "partition-id": 1, "num-examples": 10}])
            ev = {"round": 1, "partition-id": 0, "num-examples": 5, "eval-loss": 0.2, "mae-kmh": 3.0, "mse-kmh": 9.0}
            log.on_eval([ev, {**ev, "partition-id": 1, "mse-kmh": -1.0}, {**ev, "partition-id": 2, "num-jam": 3},
                         {"round": 1, "partition-id": 3, "num-examples": 5}])
            self.assertEqual(len(_rows(Path(d, "run", "clients.csv"))), 1)
            self.assertAlmostEqual(float(_rows(Path(d, "run", "metrics.csv"))[0]["rmse_kmh"]), 3.0)

    def test_audit_log_appends_one_json_line_per_update(self):
        with tempfile.TemporaryDirectory() as d:
            log = RunLogger(Path(d) / "run", config={})
            log.on_audit([{"round": 1, "pid": 0, "accepted": True, "digest": "ab", "tag": "cd"}])
            log.on_audit([{"round": 2, "pid": 0, "accepted": False, "digest": "ef", "tag": ""}])
            lines = (Path(d) / "run" / "audit.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(x)["round"] for x in lines], [1, 2])

    def test_security_stats_are_written_per_round(self):
        with tempfile.TemporaryDirectory() as d:
            log = RunLogger(Path(d) / "run", config={})
            log.on_security(2, {"n_rejected": 1, "n_tampered": 1, "n_dropped": 3})
            row = _rows(Path(d) / "run" / "metrics.csv")[0]
            self.assertEqual((row["round"], row["n_rejected"], row["n_dropped"]), ("2", "1", "3"))

    def test_writes_round_metrics_clients_and_config(self):
        with tempfile.TemporaryDirectory() as d:
            log = RunLogger(Path(d) / "run1", config={"use-dp": True, "noise-multiplier": 1.1},
                            vdid_map={0: "A", 1: "B"})
            replies = [
                {"round": 1, "partition-id": 0, "num-examples": 10, "train-loss": 1.0, "epsilon": 0.5},
                {"round": 1, "partition-id": 1, "num-examples": 10, "train-loss": 3.0, "epsilon": 0.7},
            ]
            log.on_train(replies)
            log.on_eval([
                {"round": 1, "partition-id": 0, "num-examples": 5, "eval-loss": 0.2, "mae-kmh": 3.0, "mse-kmh": 9.0},
                {"round": 1, "partition-id": 1, "num-examples": 5, "eval-loss": 0.4, "mae-kmh": 5.0, "mse-kmh": 25.0},
            ])
            m = _rows(Path(d, "run1", "metrics.csv"))
            self.assertEqual(len(m), 1)
            self.assertEqual(m[0]["round"], "1")
            self.assertAlmostEqual(float(m[0]["train_loss"]), 2.0)
            self.assertAlmostEqual(float(m[0]["mae_kmh"]), 4.0)
            self.assertAlmostEqual(float(m[0]["epsilon_max"]), 0.7)

            c = _rows(Path(d, "run1", "clients.csv"))
            self.assertEqual(len(c), 2)
            self.assertEqual(c[1]["vdid"], "B")
            self.assertAlmostEqual(float(c[1]["epsilon"]), 0.7)
            self.assertAlmostEqual(float(c[1]["mae_kmh"]), 5.0)

            cfg = json.loads(Path(d, "run1", "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["run_config"]["noise-multiplier"], 1.1)
            self.assertIn("started_at", cfg)

    def test_partial_replies_warn_and_are_counted(self):
        with tempfile.TemporaryDirectory() as d:
            log = RunLogger(Path(d), config={}, expected_clients=3)
            with self.assertWarnsRegex(UserWarning, "2/3"):
                log.on_train([
                    {"round": 1, "partition-id": 0, "num-examples": 1, "train-loss": 1.0,
                     "epsilon": 0.5, "dp-steps": 4, "sample-rate": 0.25},
                    {"round": 1, "partition-id": 1, "num-examples": 1, "train-loss": 1.0,
                     "epsilon": 0.5, "dp-steps": 4, "sample-rate": 0.25},
                ])
            self.assertEqual(_rows(Path(d, "metrics.csv"))[0]["n_train_clients"], "2")
            c = _rows(Path(d, "clients.csv"))[0]
            self.assertEqual((c["dp_steps"], c["sample_rate"]), ("4", "0.25"))

    def test_sampled_training_round_does_not_warn(self):
        import warnings
        with tempfile.TemporaryDirectory() as d:
            log = RunLogger(Path(d), config={}, expected_clients=3, expected_train=1)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                log.on_train([{"round": 1, "partition-id": 2, "num-examples": 1, "train-loss": 1.0}])

    def test_make_run_name(self):
        self.assertTrue(make_run_name({"use-dp": True, "noise-multiplier": 1.1}).startswith("dp_sigma1.1_"))
        self.assertTrue(make_run_name({"use-dp": False}).startswith("nodp_"))
        self.assertEqual(make_run_name({"use-dp": False, "run-name": "x"}), "x")


if __name__ == "__main__":
    unittest.main()
