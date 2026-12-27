import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import generate_main  # noqa: E402

REFERENCE = (Path(__file__).parent / "reference_pipeline.yaml").read_text(encoding="utf-8")


def build(text: str) -> str:
    return generate_main.generate(generate_main.load(text))


class GenerateMainTest(unittest.TestCase):
    maxDiff = None

    def test_reproduces_the_handwritten_main(self):
        self.assertEqual(build(REFERENCE), (ROOT / "src" / "Main.cpp").read_text(encoding="utf-8"))

    def test_the_projects_own_pipeline_is_valid(self):
        build((ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8"))

    def test_counts_readers_per_output(self):
        code = build(REFERENCE.replace("sources: [poses_napa]", "sources: [poses_napa, tags_napa]"))
        self.assertIn("tags_napa_channel(3, ", code)
        self.assertIn('console_publisher.topic<TagDetection>("tags_napa")', code)

    def test_only_includes_used_components(self):
        code = build("""
threads: [{id: t}]
cameras: [{id: cam, device: 'C:\\clips\\a "b".avi', playback: true}]
detectors: [{id: tags, type: ArucoTagDetector, source: cam, thread: t}]
publishers: [{id: out, type: ConsolePublisher, sources: [tags], thread: t}]
""")
        self.assertNotIn("Napa", code)
        self.assertNotIn("NetworkTables", code)
        self.assertNotIn("network", code)
        self.assertNotIn("heading", code)
        self.assertNotIn("_setup", code)
        self.assertNotIn("field_layout", code)
        self.assertIn(r'.device = "C:\\clips\\a \"b\".avi"', code)
        self.assertIn(".playback = true", code)

    def test_gyro_estimators_get_the_heading_without_a_network_publisher(self):
        code = build("""
threads: [{id: t}]
cameras: [{id: cam, device: a.avi}]
detectors: [{id: tags, type: ArucoTagDetector, source: cam, thread: t}]
estimators: [{id: poses, type: OpenCvGyroRobotPoseEstimator, source: tags, thread: t}]
publishers: [{id: out, type: ConsolePublisher, sources: [poses], thread: t}]
""")
        self.assertIn("NetworkTablesClient network_client(", code)
        self.assertIn("HeadingReceiver heading_receiver(network_client, ", code)
        self.assertIn('"poses"), std::bind_front(&network::HeadingReceiver::at, &heading_receiver));', code)

    def test_lut_estimators_get_their_tables_from_the_runtime_config(self):
        code = build(REFERENCE.replace("type: NapaGyroRobotPoseEstimator", "type: LutRobotPoseEstimator"))
        self.assertIn("estimate::LutRobotPoseEstimator poses_napa_gyro_estimator(front_setup, field_layout, "
                      "runtime.get<estimate::LutRobotPoseEstimatorConfig>", code)

    def test_rejects_mistakes_with_a_clear_message(self):
        cases = [
            ("source: front", "source: back", "source 'back' doesn't exist"),
            ("source: tags_napa", "source: front", "needs Detections<TagDetection>, but 'front' produces Frame"),
            ("thread: detector1", "thread: detector9", "thread 'detector9' is not listed"),
            ("thread: detector1", "thread: detector0", "threads 'detector1': nothing runs on this thread"),
            ("type: ArucoTagDetector", "type: Magic", "unknown type 'Magic'"),
            ("id: tags_aruco", "id: tags_napa", "is used in both"),
            ("id: front", "id: Front-1", "lower-case"),
            ("width: 1280", "width: big", "'width' must be of type int"),
            ("fps: 30", "fsp: 30", "unknown key(s): fsp"),
            ("    device: /dev/video0", "    # no device", "missing 'device'"),
            ("sources: [poses_napa, poses_opencv, ", "sources: [poses_napa, ", "nothing uses the output of 'poses_opencv'"),
            ("sources: [poses_napa]", "sources: [front]", "can't publish the images"),
            ("publishers:", "outputs:", "unknown section(s): outputs"),
            ("threads:", "threads: [", "not valid YAML"),
        ]
        for old, new, message in cases:
            with self.subTest(new=new):
                self.assertIn(old, REFERENCE)
                with self.assertRaises(generate_main.PipelineError) as caught:
                    build(REFERENCE.replace(old, new, 1))
                self.assertIn(message, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
