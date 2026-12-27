#!/usr/bin/env python3
"""Turns a pipeline graph (config/pipeline.yaml) into the program's main.cpp.

    generate_main.py pipeline.yaml main.cpp

CMake runs this before compiling. To make a new detector, estimator or publisher available in the YAML file, add
one line to COMPONENTS below.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Component:
    header: str
    cpp_class: str  # within namespace mosaic
    cpp_config: str
    input: str = ""  # type it reads ("" = anything, for publishers)
    output: str = ""  # type it produces
    uses_heading: bool = False
    uses_network: bool = False


FRAME = "Frame"
TAG_DETECTIONS = "Detections<TagDetection>"
ROBOT_POSES = "Detections<RobotPose>"

_ROBOT_POSE_CONFIG = "estimate::RobotPoseEstimatorConfig"
_GYRO_POSE_CONFIG = "estimate::GyroRobotPoseEstimatorConfig"

COMPONENTS: dict[str, dict[str, Component]] = {
    "detectors": {
        "ArucoTagDetector": Component(
            "stages/detect/ArucoTagDetector.hpp", "detect::ArucoTagDetector", "detect::ArucoTagDetectorConfig",
            FRAME, TAG_DETECTIONS),
        "NapaTagDetector": Component(
            "stages/detect/NapaTagDetector.hpp", "detect::NapaTagDetector", "detect::NapaTagDetectorConfig",
            FRAME, TAG_DETECTIONS),
    },
    "estimators": {
        "NapaRobotPoseEstimator": Component(
            "stages/estimate/NapaRobotPoseEstimator.hpp", "estimate::NapaRobotPoseEstimator", _ROBOT_POSE_CONFIG,
            TAG_DETECTIONS, ROBOT_POSES),
        "OpenCvRobotPoseEstimator": Component(
            "stages/estimate/OpenCvRobotPoseEstimator.hpp", "estimate::OpenCvRobotPoseEstimator", _ROBOT_POSE_CONFIG,
            TAG_DETECTIONS, ROBOT_POSES),
        "NapaGyroRobotPoseEstimator": Component(
            "stages/estimate/NapaGyroRobotPoseEstimator.hpp", "estimate::NapaGyroRobotPoseEstimator",
            _GYRO_POSE_CONFIG, TAG_DETECTIONS, ROBOT_POSES, uses_heading=True, uses_network=True),
        "OpenCvGyroRobotPoseEstimator": Component(
            "stages/estimate/OpenCvGyroRobotPoseEstimator.hpp", "estimate::OpenCvGyroRobotPoseEstimator",
            _GYRO_POSE_CONFIG, TAG_DETECTIONS, ROBOT_POSES, uses_heading=True, uses_network=True),
        "LutRobotPoseEstimator": Component(
            "stages/estimate/LutRobotPoseEstimator.hpp", "estimate::LutRobotPoseEstimator",
            "estimate::LutRobotPoseEstimatorConfig", TAG_DETECTIONS, ROBOT_POSES, uses_heading=True,
            uses_network=True),
    },
    "publishers": {
        "ConsolePublisher": Component(
            "stages/publish/ConsolePublisher.hpp", "publish::ConsolePublisher", "publish::ConsolePublisherConfig"),
        "NetworkTablesPublisher": Component(
            "stages/publish/NetworkTablesPublisher.hpp", "publish::NetworkTablesPublisher",
            "publish::NetworkTablesPublisherConfig", uses_network=True),
    },
}

ALWAYS_INCLUDED = [
    "config/CameraSetup.hpp", "config/FieldLayout.hpp", "config/RuntimeConfig.hpp",
    "infrastructure/BroadcastChannel.hpp",
    "infrastructure/Executor.hpp", "infrastructure/ShutdownSignal.hpp", "infrastructure/Worker.hpp",
    "stages/capture/CameraCapture.hpp", "types/Detections.hpp", "types/RobotPose.hpp",
]

# Allowed keys per section: name -> (type, default). A default of ... means the key is required.
KEYS = {
    "threads": {"id": (str, ...), "cpu": (int, -1)},
    "cameras": {"id": (str, ...), "device": (str, ...), "width": (int, 1920), "height": (int, 1080), "fps": (int, 30),
                "cpu": (int, -1), "playback": (bool, False)},
    "detectors": {"id": (str, ...), "type": (str, ...), "source": (str, ...), "thread": (str, ...)},
    "estimators": {"id": (str, ...), "type": (str, ...), "source": (str, ...), "thread": (str, ...)},
    "publishers": {"id": (str, ...), "type": (str, ...), "sources": (list, ...), "thread": (str, ...)},
}


class PipelineError(Exception):
    """The YAML file doesn't describe a valid pipeline."""


def load(text: str) -> dict[str, list[dict]]:
    """Parses the YAML text, checks every entry on its own and fills in the defaults."""

    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise PipelineError(f"not valid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise PipelineError("the file must contain sections such as 'threads:' and 'cameras:'")
    if unknown := set(raw) - set(KEYS):
        raise PipelineError(f"unknown section(s): {', '.join(sorted(map(str, unknown)))}")

    graph: dict[str, list[dict]] = {}
    seen: dict[str, str] = {}
    for section, keys in KEYS.items():
        entries = raw.get(section) or []
        if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
            raise PipelineError(f"'{section}' must be a list of entries starting with '- id: ...'")
        graph[section] = [_checked_entry(section, entry, keys) for entry in entries]
        for entry in graph[section]:
            if entry["id"] in seen:
                raise PipelineError(f"id '{entry['id']}' is used in both '{seen[entry['id']]}' and '{section}'")
            seen[entry["id"]] = section
    for section in ("cameras", "detectors"):
        if not graph[section]:
            raise PipelineError(f"the pipeline needs at least one entry in '{section}'")
    return graph


def _checked_entry(section: str, entry: dict, keys: dict) -> dict:
    where = f"{section} '{entry.get('id', '?')}'"
    if unknown := set(entry) - set(keys):
        raise PipelineError(f"{where}: unknown key(s): {', '.join(sorted(map(str, unknown)))}")
    out = {}
    for key, (kind, default) in keys.items():
        value = entry.get(key, default)
        if value is ...:
            raise PipelineError(f"{where}: missing '{key}'")
        if type(value) is not kind:  # not isinstance: True is an int
            raise PipelineError(f"{where}: '{key}' must be of type {kind.__name__}, got {value!r}")
        out[key] = value
    if not re.fullmatch(r"[a-z][a-z0-9_]*", out["id"]) or "__" in out["id"]:
        raise PipelineError(f"{where}: ids may only contain lower-case letters, digits and single _")
    if out.get("cpu", -1) < -1:
        raise PipelineError(f"{where}: cpu must be 0 or more, or -1 for any")
    for key in ("width", "height", "fps"):
        if out.get(key, 1) <= 0:
            raise PipelineError(f"{where}: {key} must be positive")
    if "type" in out and out["type"] not in COMPONENTS[section]:
        raise PipelineError(f"{where}: unknown type '{out['type']}', use one of: {', '.join(COMPONENTS[section])}")
    return out


def _cpp_bool(value: bool) -> str:
    return "true" if value else "false"


def _item_type(detections: str) -> str:
    return detections.removeprefix("Detections<").removesuffix(">")


def generate(graph: dict[str, list[dict]]) -> str:
    """The C++ source for a graph returned by load().

    Every variable is named <id>_<what it is>, so no id can clash with a C++ keyword or another variable.
    """

    threads: dict[str, list[str]] = {t["id"]: [] for t in graph["threads"]}  # -> its executors, as C++
    output: dict[str, str] = {c["id"]: FRAME for c in graph["cameras"]}  # id -> type it produces
    camera_of: dict[str, str] = {c["id"]: c["id"] for c in graph["cameras"]}
    reader_of: dict[str, str] = {c["id"]: f"{c['id']}_camera.make_reader()" for c in graph["cameras"]}
    readers: dict[str, int] = {c["id"]: 0 for c in graph["cameras"]}

    def connect(where: str, source: str, wanted: str) -> str:
        """Registers one more reader of `source`; returns the C++ that creates it."""
        if source not in output:
            raise PipelineError(f"{where}: source '{source}' doesn't exist or comes later in the pipeline")
        if wanted and output[source] != wanted:
            raise PipelineError(f"{where}: needs {wanted}, but '{source}' produces {output[source]}")
        readers[source] += 1
        return reader_of[source]

    def run_on(where: str, thread: str, executor: str) -> None:
        if thread not in threads:
            raise PipelineError(f"{where}: thread '{thread}' is not listed in 'threads'")
        threads[thread].append(executor)

    detectors, estimators, publishers = [], [], []
    for section, lines in (("detectors", detectors), ("estimators", estimators)):
        # Outputs become visible only after the whole section, so an entry can't read from its own stage.
        produced = {}
        for e in graph[section]:
            where, c = f"{section} '{e['id']}'", COMPONENTS[section][e["type"]]
            reader = connect(where, e["source"], c.input)
            camera = camera_of[e["source"]]
            setup = f"{camera}_setup, field_layout, " if section == "estimators" else ""
            method = "detect" if section == "detectors" else "estimate"
            variable = f"{e['id']}_{section.removesuffix('s')}"
            heading = ", std::bind_front(&network::HeadingReceiver::at, &heading_receiver)" if c.uses_heading else ""
            lines.append(
                f'{c.cpp_class} {variable}({setup}runtime.get<{c.cpp_config}>("{section}", "{e["id"]}"){heading});')
            run_on(where, e["thread"], f"pipeline::make_executor(std::bind_front(&{c.cpp_class}::{method}, &{variable}), "
                                       f"{e['id']}_channel, {reader})")
            produced[e["id"]] = c.output
            camera_of[e["id"]] = camera
            readers[e["id"]] = 0
            reader_of[e["id"]] = f"{e['id']}_channel.make_reader()"
        output.update(produced)

    for e in graph["publishers"]:
        where, c = f"publishers '{e['id']}'", COMPONENTS["publishers"][e["type"]]
        if not e["sources"] or len(set(map(str, e["sources"]))) != len(e["sources"]):
            raise PipelineError(f"{where}: 'sources' must list at least one id, each only once")
        variable = f"{e['id']}_publisher"
        client = "network_client, " if c.uses_network else ""
        publishers.append(f'{c.cpp_class} {variable}({client}runtime.get<{c.cpp_config}>("publishers", "{e["id"]}"));')
        for source in e["sources"]:
            reader = connect(where, source, "")
            if output[source] == FRAME:
                raise PipelineError(f"{where}: can't publish the images of camera '{source}'")
            run_on(where, e["thread"],
                   f'pipeline::make_sink({variable}.topic<{_item_type(output[source])}>("{source}"), {reader})')

    for name, executors in threads.items():
        if not executors:
            raise PipelineError(f"threads '{name}': nothing runs on this thread, remove it")
    for name, count in readers.items():
        if count == 0:
            raise PipelineError(f"nothing uses the output of '{name}', remove it or add a consumer")

    cameras = []
    for c in graph["cameras"]:
        cameras.append(
            f'capture::CameraCapture {c["id"]}_camera({{.device = {json.dumps(c["device"], ensure_ascii=False)}, '
            f'.width = {c["width"]}, .height = {c["height"]}, .fps = {c["fps"]}, .cpu = {c["cpu"]}, '
            f'.max_readers = {readers[c["id"]]}, .playback = {_cpp_bool(c["playback"])}, .require_at_start = false}});')
        if any(camera_of[e["id"]] == c["id"] for e in graph["estimators"]):
            cameras.append(f'const auto {c["id"]}_setup = '
                           f'runtime.get<config::CameraSetup>("cameras", "{c["id"]}");')

    channels = [
        f"channel::BroadcastChannel<{output[e['id']]}> {e['id']}_channel({readers[e['id']]}, {output[e['id']]}::make_slot);"
        for section in ("detectors", "estimators") for e in graph[section]]

    workers = []
    for t in graph["threads"]:
        executors = ",\n    ".join(threads[t["id"]])
        workers.append(f'pipeline::Worker {t["id"]}_worker(\n'
                       f'    {{.name = "{t["id"]}", .cpu = {t["cpu"]}}},\n    {executors});')

    starts = [f"{t['id']}_worker.start();" for t in reversed(graph["threads"])]
    starts += [f"{c['id']}_camera.start();" for c in graph["cameras"]]
    stops = [f"{c['id']}_camera.stop();" for c in graph["cameras"]]

    used = [COMPONENTS[s][e["type"]] for s in COMPONENTS for e in graph[s]]
    headers = {c.header for c in used}
    network = []
    if any(c.uses_network for c in used):
        headers.add("network/NetworkTablesClient.hpp")
        network.append("const network::NetworkTablesClient network_client("
                       'runtime.get_section<network::NetworkTablesConfig>("network"));')
    if any(c.uses_heading for c in used):
        headers.add("network/HeadingReceiver.hpp")
        network.append("network::HeadingReceiver heading_receiver("
                       'network_client, runtime.get_section<network::HeadingConfig>("heading"));')

    blocks = [
        ["const ShutdownSignal shutdown;  // before any thread exists",
         "const config::RuntimeConfig runtime(runtime_config_path);",
         *(["const auto field_layout = config::FieldLayout::load(runtime);"] if estimators else [])],
        ["// Network", *network] if network else [],
        ["// Cameras", *cameras],
        ["// Channels", *channels],
        ["// Detectors", *detectors],
        ["// Estimators", *estimators] if estimators else [],
        ["// Publishers", *publishers] if publishers else [],
        ["// Threads", *workers],
        ["// Consumers first, so nothing is missed", *starts],
        ['std::cout << "MosaicVision is running, press Ctrl+C to stop" << std::endl;', "shutdown.wait();",
         'std::cout << "Stopping" << std::endl;', *stops],
    ]
    body = "\n\n".join("\n".join(block) for block in blocks if block)
    body = "\n".join(" " * 8 + line if line else "" for line in body.split("\n"))
    includes = "\n".join(f'#include "{h}"' for h in sorted(headers.union(ALWAYS_INCLUDED)))
    return TEMPLATE.replace("@INCLUDES@", includes).replace("@BODY@", body)


TEMPLATE = """\
@INCLUDES@

#include <exception>
#include <functional>
#include <iostream>
#include <string>

using namespace mosaic;

namespace {
    void run(const std::string& runtime_config_path) {
@BODY@
    }  // the workers stop here, last stage first
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " <runtime.yaml>\\n";
        return 2;
    }
    try {
        run(argv[1]);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "MosaicVision: " << e.what() << "\\n";
        return 1;
    }
}
"""


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(f"usage: {argv[0]} <pipeline.yaml> <output.cpp>", file=sys.stderr)
        return 2
    source, target = Path(argv[1]), Path(argv[2])
    try:
        code = generate(load(source.read_text(encoding="utf-8")))
    except (PipelineError, OSError) as e:
        print(f"{source}: error: {e}", file=sys.stderr)
        return 1
    target.parent.mkdir(parents=True, exist_ok=True)
    banner = f"// Generated from {source.name} by tools/generate_main.py. Do not edit: changes are overwritten.\n\n"
    target.write_text(banner + code, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
