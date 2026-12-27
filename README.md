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
- `config/runtime.yaml`: field map, roboRIO connection, camera calibration and position on the robot, and tuning. Read at startup.
- `field_maps/`: AprilTag maps, in WPILib's own file format and frame.

`src/Main.cpp` is a handwritten example of what `tools/generate_main.py` generates. A test keeps the two identical.

## Using the robot's gyro
`NapaGyroRobotPoseEstimator` and `OpenCvGyroRobotPoseEstimator` also use the robot's heading, like Limelight's MegaTag2. They are much more accurate with a single tag or distant tags. The robot program has to send its heading on the field (0 = facing away from the blue alliance's wall, counter-clockwise positive, whichever alliance you are on):
```java
private final StructPublisher<Rotation2d> headingPublisher = NetworkTableInstance.getDefault()
    .getStructTopic("/Mosaic/heading", Rotation2d.struct)
    .publish(PubSubOption.keepDuplicates(true)); // or nothing is sent while the robot stands still

// In every loop:
headingPublisher.set(heading, RobotController.getFPGATime()); // when the gyro was read, in microseconds
NetworkTableInstance.getDefault().flush();
```
Without a heading they publish no pose, and print a message. Don't let vision change the heading you send: give `addVisionMeasurement` a very large std dev for the rotation, e.g. `9999999`.

## Using lookup tables
`LutRobotPoseEstimator` finds the pose in tables made by the [Pose-Estimation-LUT](https://github.com/YoavRozov/Pose-Estimation-LUT) project, and interpolates between the entries. It needs the robot's heading too.
1. Generate the tables there with the same map, calibration, mount and tag size as in `config/runtime.yaml`, one folder per camera.
2. Copy the folder to the Pi, for example to `lut/front`.
3. Add the estimator to `config/pipeline.yaml` and its `tables` folder to `config/runtime.yaml`, then rebuild.

The program doesn't start if the tables were made for other settings. It finds no pose for tags further away than the tables' `max_range`, and for some that are at the edge of the picture.

## License and credits
MosaicVision is licensed under the [GNU General Public License v3.0](LICENSE).

The NAPA components (`NapaTagDetector`, `NapaRobotPoseEstimator`, `NapaGyroRobotPoseEstimator`) use and port code from [NAPA](https://github.com/zwatx/NAPA), Copyright (c) 2026 Zachary Wilson, licensed under GPL-3.0-only (see [NOTICE](NOTICE)). To build without them, use `-DMOSAIC_WITH_NAPA=OFF` and a pipeline that doesn't use them.
