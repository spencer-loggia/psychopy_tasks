"""Calibration reuse must survive both standalone and manager-copied configs."""

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

from bin.config import load_config
from bin.eye_tracking import EyeCalibration
from bin.eye_tracking_config import CALIBRATION_KEYS, load_eye_tracking_settings


class EyeTrackingConfigTests(unittest.TestCase):
    def test_disabled_does_not_require_calibration_or_read_file(self):
        self.assertIsNone(load_eye_tracking_settings({}))
        self.assertIsNone(
            load_eye_tracking_settings(
                {"eye_tracking": {"enabled": False, "calibration_file": "missing.json"}}
            )
        )
        # State injection alone must not open a UART port for every task.
        self.assertIsNone(load_eye_tracking_settings(asdict(EyeCalibration())))

    def test_tasks_require_calibration_but_calibrator_accepts_null_placeholders(self):
        with self.assertRaisesRegex(ValueError, "x_scale is missing"):
            load_eye_tracking_settings({"eye_tracking": {"enabled": True}})
        config = dict.fromkeys(asdict(EyeCalibration()))
        config.update(initial_x_scale=0.002, initial_y_scale=None)
        settings = load_eye_tracking_settings(config, for_calibration=True)
        self.assertEqual(settings.calibration.x_scale, 0.002)
        self.assertEqual(settings.calibration.y_scale, -0.005)

    def test_relative_saved_file_settings_and_explicit_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved = EyeCalibration(x_offset=-0.4).to_json_dict()
            saved.update(
                uart={"device": "/dev/test", "simulate": True},
                filter={"ema_gamma": 0.25},
                gain_anchor_px=[80, 40],
            )
            (root / "calibration.json").write_text(
                json.dumps({"eye_tracker_calibration": saved})
            )
            source = root / "task.json"
            source.write_text(
                json.dumps(
                    {
                        "eye_tracking": {
                            "enabled": True,
                            "calibration_file": "calibration.json",
                            "uart": {"simulate": False},
                            "filter": {"ema_gamma": 0.1},
                        },
                        "x_scale": 0.002,
                        "x_offset": None,
                    }
                )
            )
            config = load_config(source)
            self.assertEqual(
                config["eye_tracking"]["calibration_file"],
                str((root / "calibration.json").resolve()),
            )
            copied = root / "block" / "config.json"
            copied.parent.mkdir()
            copied.write_text(json.dumps(config))
            settings = load_eye_tracking_settings(load_config(copied))
        self.assertEqual(settings.calibration.x_offset, -0.4)
        self.assertEqual(settings.calibration.x_scale, 0.002)
        self.assertEqual(settings.uart.device, "/dev/test")
        self.assertFalse(settings.uart.simulate)
        self.assertEqual(settings.filter.ema_gamma, 0.1)
        self.assertEqual(settings.gain_anchor_px, (80, 40))

    def test_latest_embedded_history_or_flat_calibration(self):
        calibration = EyeCalibration(
            x_offset=-0.5, y_offset=0.3, x_cross=0.001, y_cross=-0.002,
            x_quad_xx=1e-5, x_quad_xy=-2e-5, x_quad_yy=3e-5,
            y_quad_xx=-4e-5, y_quad_xy=5e-5, y_quad_yy=-6e-5,
        )
        for fields in (
            asdict(calibration),
            {"eye_tracker_calibration": calibration.to_json_dict()},
            {
                "eye_tracker_calibration": [
                    asdict(EyeCalibration()),
                    calibration.to_json_dict(),
                ]
            },
            {
                "eye_tracking": {
                    "enabled": True,
                    "calibration": calibration.to_json_dict(),
                }
            },
        ):
            with self.subTest(fields=fields):
                config = {"eye_tracking": {"enabled": True}, **fields}
                self.assertEqual(
                    load_eye_tracking_settings(config).calibration, calibration
                )

    def test_legacy_four_coefficient_calibration_defaults_cross_terms_to_zero(self):
        legacy = {"x_scale": 0.001, "y_scale": -0.002, "x_offset": -0.4, "y_offset": 0.2}
        settings = load_eye_tracking_settings(
            {"eye_tracking": {"enabled": True}, "eye_tracker_calibration": legacy}
        )
        self.assertEqual(settings.calibration, EyeCalibration(**legacy))
        self.assertEqual(settings.calibration.x_cross, 0)
        self.assertEqual(settings.calibration.y_cross, 0)

    def test_affine_cross_terms_round_trip_file_and_flat_overrides(self):
        calibration = EyeCalibration(x_cross=0.003, y_cross=-0.004)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibration.json"
            path.write_text(json.dumps({"eye_tracker_calibration": calibration.to_json_dict()}))
            config = {"eye_tracking": {"enabled": True, "calibration_file": str(path)}}
            self.assertEqual(load_eye_tracking_settings(config).calibration, calibration)
            config.update(x_cross=-0.002, y_cross=None)
            loaded = load_eye_tracking_settings(config).calibration
            self.assertEqual(loaded.x_cross, -0.002)
            self.assertEqual(loaded.y_cross, -0.004)

    def test_quadratic_file_round_trip_overrides_and_affine_initialization(self):
        calibration = EyeCalibration(x_quad_xx=1e-5, x_quad_xy=-2e-5, x_quad_yy=3e-5,
                                     y_quad_xx=-4e-5, y_quad_xy=5e-5, y_quad_yy=-6e-5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'calibration.json'
            path.write_text(json.dumps({'eye_tracker_calibration': calibration.to_json_dict()}))
            config = {'eye_tracking': {'enabled': True, 'calibration_file': str(path)}}
            self.assertEqual(load_eye_tracking_settings(config).calibration, calibration)
            config.update(x_quad_xx=-1e-5, y_quad_xx=None)
            loaded = load_eye_tracking_settings(config).calibration
            self.assertEqual(loaded.x_quad_xx, -1e-5)
            self.assertEqual(loaded.y_quad_xx, -4e-5)
        affine = EyeCalibration(x_cross=0.003, y_cross=-0.004, x_offset=-0.5)
        legacy = {key: value for key, value in asdict(affine).items() if 'quad' not in key}
        self.assertEqual(load_eye_tracking_settings({'eye_tracker_calibration': legacy},
                                                    for_calibration=True).calibration, affine)
        initial = load_eye_tracking_settings({'initial_x_quad_xy': 3e-5}, for_calibration=True)
        self.assertEqual(initial.calibration.x_quad_xy, 3e-5)

    def test_calibration_initial_cross_terms_are_supported(self):
        settings = load_eye_tracking_settings(
            {"initial_x_cross": 0.003, "initial_y_cross": -0.002},
            for_calibration=True,
        )
        self.assertEqual(settings.calibration.x_cross, 0.003)
        self.assertEqual(settings.calibration.y_cross, -0.002)

    def test_zero_gain_directions_survive_saved_file_and_history_round_trip(self):
        for initial, zero_gains in (
            (EyeCalibration(x_scale=0, y_scale=0, x_cross=0.01, y_cross=-0.02), (0, 0)),
            (EyeCalibration(x_scale=0.003, x_cross=-0.004, y_cross=0.006, y_scale=0.008), (0, 0)),
            (EyeCalibration(x_scale=0.003, x_cross=0.004, y_cross=-0.006, y_scale=0.008), (0, 0.01)),
            (EyeCalibration(x_quad_xx=1e-5, x_quad_xy=-3e-5, x_quad_yy=2e-5,
                            y_quad_xx=4e-5, y_quad_xy=5e-5, y_quad_yy=-6e-5), (0, 0)),
            (EyeCalibration(x_scale=0, y_scale=0, x_quad_xy=-1e-5, y_quad_yy=2e-5), (0, 0)),
        ):
            with self.subTest(initial=initial, zero_gains=zero_gains):
                anchor = (100, 50)
                anchor_position = initial.map_position(*anchor)
                initial.set_gains(x_scale=zero_gains[0], y_scale=zero_gains[1], anchor_px=anchor)
                saved = initial.to_json_dict()
                # Runtime direction caches must not change the coefficient API.
                self.assertEqual(
                    set(asdict(initial)),
                    set(CALIBRATION_KEYS),
                )
                initial.set_gains(x_scale=-0.025, y_scale=0.012, anchor_px=anchor)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "calibration.json"
                    path.write_text(json.dumps({"eye_tracker_calibration": saved}))
                    configurations = (
                        {"eye_tracking": {"enabled": True, "calibration_file": str(path)}},
                        {"eye_tracking": {"enabled": True}, "eye_tracker_calibration": [saved]},
                        {"eye_tracking": {"enabled": True}, **saved},
                    )
                    for cfg in configurations:
                        loaded = load_eye_tracking_settings(cfg).calibration
                        loaded.set_gains(x_scale=-0.025, y_scale=0.012, anchor_px=anchor)
                        for key, value in asdict(initial).items():
                            self.assertAlmostEqual(getattr(loaded, key), value)
                        for actual, expected in zip(loaded.map_position(*anchor), anchor_position):
                            self.assertAlmostEqual(actual, expected)

    def test_nonzero_coefficients_override_saved_zero_gain_direction(self):
        calibration = EyeCalibration(x_scale=0, y_scale=0, x_cross=0.01, y_cross=-0.02)
        calibration.set_gains(x_scale=0, y_scale=0, anchor_px=(100, 50))
        loaded = load_eye_tracking_settings({
            "eye_tracking": {"enabled": True},
            "eye_tracker_calibration": calibration.to_json_dict(),
            "x_scale": 0.005, "y_scale": -0.005,
        }).calibration
        loaded.set_gains(x_scale=0.01, y_scale=-0.01, anchor_px=(100, 50))
        self.assertEqual((loaded.x_scale, loaded.y_scale), (0.01, -0.01))
        self.assertEqual((loaded.x_cross, loaded.y_cross), (0, 0))

    def test_invalid_saved_gain_directions_are_rejected(self):
        for directions in (
            [], {}, {"x": [1, 0]}, {"x": [1, 0], "y": [0, 1], "z": [1, 0]},
            {"x": [1], "y": [0, 1]}, {"x": [0, 0], "y": [0, 1]},
            {"x": [2, 0], "y": [0, 1]}, {"x": [-1, 0], "y": [0, 1]},
            {"x": [1, 0], "y": [0, -1]}, {"x": [float("nan"), 0], "y": [0, 1]},
            {"x": [1, 0], "y": [float("inf"), 0]}, {"x": [True, 0], "y": [0, 1]},
            {"x": [None, 0], "y": [0, 1]},
            {"x": [1, 0, 0], "y": [0, 1]},
            {"x": [0, 0, float("nan"), 0, 0], "y": [0, 1]},
            {"x": [0, 0, -1, 0, 0], "y": [0, 1]},
        ):
            with self.subTest(directions=directions), self.assertRaisesRegex(ValueError, "gain_directions"):
                load_eye_tracking_settings({
                    "eye_tracking": {"enabled": True},
                    "eye_tracker_calibration": {
                        **EyeCalibration().to_json_dict(), "gain_directions": directions,
                    },
                })

    def test_video_policy_is_per_block_and_overrides_saved_recording_expectation(self):
        for record_video in (False, True):
            cfg = {
                **asdict(EyeCalibration()),
                "eye_tracking": {"enabled": True, "record_video": record_video},
                "eye_tracker_calibration": {"uart": {"expect_recording": not record_video,
                                                      "record_video": not record_video}},
            }
            settings = load_eye_tracking_settings(cfg)
            self.assertIs(settings.uart.record_video, record_video)
            self.assertIs(settings.uart.expect_recording, record_video)
            del cfg["eye_tracking"]["record_video"]
            self.assertIsNone(load_eye_tracking_settings(cfg).uart.record_video)
        with self.assertRaisesRegex(ValueError, "manage_tracking"):
            load_eye_tracking_settings({
                "eye_tracking": {"record_video": False}, "uart": {"manage_tracking": False},
            }, for_calibration=True)
        for invalid in (None, 0, 1, "false"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "record_video"):
                load_eye_tracking_settings({"eye_tracking": {"record_video": invalid}}, for_calibration=True)

    def test_only_selected_task_configs_record_eye_video(self):
        root = Path(__file__).resolve().parents[1]
        enabled = set()
        for directory in ("config_files", "test_configs"):
            for path in (root / directory).rglob("*.json"):
                cfg = json.loads(path.read_text())
                if not isinstance(cfg, dict):
                    continue
                section = cfg.get("eye_tracking", {})
                if section.get("enabled") or cfg.get("config_name") == "eye_calibration":
                    self.assertIsInstance(section.get("record_video"), bool, str(path))
                    if section["record_video"]:
                        enabled.add(str(path.relative_to(root)))
        self.assertEqual(enabled, {
            "config_files/csc2/af_ephys_20261218.json",
            "config_files/csc2/af_ephys_expanded_20261221.json",
            "config_files/csc2/af_train_20261218.json",
            "config_files/csc2/ephys_rsvp_fixation.json",
            "config_files/video/play_video_config.json",
        })

    def test_recording_has_no_polling_rate_and_uart_defaults_to_100_hz(self):
        cfg = {**asdict(EyeCalibration()), "eye_tracking": {"enabled": True}}
        self.assertEqual(load_eye_tracking_settings(cfg).uart.poll_rate_hz, 125)
        cfg["eye_tracking"]["record_rate_hz"] = 50
        with self.assertRaisesRegex(ValueError, "record_rate_hz was removed"):
            load_eye_tracking_settings(cfg)

    def test_invalid_units_eye_coefficients_and_boolean_flags_rejected(self):
        for override in (
            {"input_units": "volts"},
            {"eye_id": 1},
            {"coordinate_units": "pixels"},
            {"x_scale": float("nan")},
            {"x_cross": float("inf")},
            {"y_cross": float("nan")},
            *({key: float('nan')} for key in CALIBRATION_KEYS if 'quad' in key),
            {"gain_anchor_px": [1]},
            {"gain_anchor_px": [1, float("inf")]},
            {"uart": {"simulate": "false"}},
            {"filter": {"ema_gamma": 1}},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                load_eye_tracking_settings(
                    {
                        "eye_tracking": {"enabled": True},
                        "eye_tracker_calibration": {
                            **EyeCalibration().to_json_dict(),
                            **override,
                        },
                    }
                )
        for key in ("enabled", "show_preview"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_eye_tracking_settings(
                    {
                        **asdict(EyeCalibration()),
                        "eye_tracking": {"enabled": True, key: "false"},
                    }
                )


if __name__ == "__main__":
    unittest.main()
