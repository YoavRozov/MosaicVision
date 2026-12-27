# MosaicVision
A custom FRC vision coprocessor system. Built from the ground up to be performace first, with no compromises

## Building (Debian 13 / Raspberry Pi OS, 64-bit)
```bash
sudo apt install g++ cmake ninja-build git libopencv-dev python3 python3-yaml
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
./build/mosaic_vision config/runtime.yaml
```
NetworkTables, Boost.PFR, GoogleTest and NAPA are downloaded automatically.

On Windows only the threading code and its tests (`infrastructure_tests`) are built. Use WSL for the rest.

## Configuration
- `config/pipeline.yaml`: which cameras, detectors, estimators and publishers run, and on which CPU. Compiled in, so rebuild after a change. Use another file with `-DMOSAIC_PIPELINE=<file>`.
- `config/runtime.yaml`: field map, camera calibration and position on the robot, tuning and network settings. Read at startup.
- `field_maps/`: AprilTag maps, in WPILib's own file format and frame.

`src/Main.cpp` is a handwritten example of what `tools/generate_main.py` generates. A test keeps the two identical.

## License and credits
MosaicVision is licensed under the [GNU General Public License v3.0](LICENSE).

The NAPA components (`NapaTagDetector`, `NapaRobotPoseEstimator`) use and port code from [NAPA](https://github.com/zwatx/NAPA), Copyright (c) 2026 Zachary Wilson, licensed under GPL-3.0-only (see [NOTICE](NOTICE)). To build without them, use `-DMOSAIC_WITH_NAPA=OFF` and a pipeline that doesn't use them.
