<!--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: Czech Technical University in Prague
-->

# person_detection

![ROS 2 compatible](https://img.shields.io/badge/ROS-2-blue)

ROS 2 package with a node that looks for people in a camera stream. It runs a YOLOX
network (COCO class `person`) on `sensor_msgs/Image` and publishes `vision_msgs/BoundingBox2DArray`; with 3D
estimation switched on it also turns every detection into a `vision_msgs/Detection2DArray` with a 3D position in
the camera frame, which is what e.g. the `g4s_mission` keep-out zone monitor consumes.

The package also contains a helper node that recomputes the pixel coordinates of detections found on a downscaled
image, see [Detections from a downscaled image](#detections-from-a-downscaled-image).

## Overview

The network is executed either by OpenCV DNN on an ONNX model (CPU) or by TensorRT on a compiled `.engine` (GPU).
The raw YOLOX output (`[dx, dy, log w, log h, objectness, 80 class scores]` on strides 8, 16 and 32) is decoded by
the node itself, so no external post-processing library is needed. Incoming images are rescaled and pasted to the
top-left corner of a gray square (the YOLOX letterboxing) and the decoded boxes are filtered by
`score_threshold` and by `cv::dnn::NMSBoxes`.

Detection runs on every received image and the node logs the number of found persons together with a per-stage
timing breakdown (`pre`, `infer`, `post`, `dbg`) so that it is easy to see where the processing time goes.

## Models

The weights are not stored in the repository (ONNX files are git-ignored), so drop the exported models into
`models/` before building - CMake installs everything from that directory into
`share/person_detection/models`. A bare file name passed in `model_path` is looked up in that directory, an
absolute path is used as given. The bundled configuration expects a 416x416 YOLOX-tiny or YOLOX-nano export
(`input_size` has to match the exported input size).

## Building

```
rosdep install -ri --from-paths src
colcon build --packages-select person_detection
```

The package is a plain `ament_cmake` package with composable nodes (`rclcpp_components`) and it can be built
without TensorRT - in that case only the ONNX models can be run.

## Running

```
ros2 launch person_detection person_detection.launch.xml image:=/your/camera/image
```

The image topic is passed by the `image` argument (`/odin1/image` by default) and subscribed with the given
`image_transport` (`compressed` by default). The launch file also exposes `estimate_3d`, `model_path` and `mask_path`,
and arguments for remapping the individual outputs (`detections`, `detections_3d`, `debug_image`, `debug_point`,
`label_info`). The node can also be started directly with `ros2 run person_detection person_detector`, which
leaves all the names private to the node, or loaded into a component container as
`person_detection::PersonDetection`. `launch/detection_rescaler.launch.xml` then starts the coordinate rescaling
helper node described in [Detections from a downscaled image](#detections-from-a-downscaled-image).

## Interface

| Topic | Type | Direction | Notes |
| --- | --- | --- | --- |
| `image` | `sensor_msgs/Image` | subscribes | remapped from the `image` argument, via `image_transport` |
| `camera_info` | `sensor_msgs/CameraInfo` | subscribes | only when `estimate_3d` is on, expected next to the image topic |
| `~/detections` | `vision_msgs/BoundingBox2DArray` | publishes | 2D boxes in image coordinates, in pixels |
| `~/detections_3d` | `vision_msgs/Detection2DArray` | publishes | 3D positions in the camera frame, class id `person` |
| `~/debug_point` | `geometry_msgs/PointStamped` | publishes | the 3D position of each detection |
| `~/debug_image` | `sensor_msgs/Image` | publishes | input image with the boxes drawn, via `image_transport` |
| `~/label_info` | `vision_msgs/LabelInfo` | publishes | transient-local mapping of class id 0 to `person` |

## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `model_path` | `yolox_tiny.onnx` (launch: `yolox_nano.onnx`) | `.onnx` runs on OpenCV DNN, `.engine` on TensorRT |
| `input_size` | `416` | side of the square the input is resized to |
| `score_threshold` | `0.4` | threshold on objectness times the person-class score |
| `nms_threshold` | `0.45` | IoU threshold of the non-maximum suppression |
| `person_height` | `1.8` | assumed real height of a person, in metres |
| `estimate_3d` | `False` (launch: `true`) | also compute and publish 3D positions |
| `image_transport` | `compressed` | transport used for the subscribed image and the debug image |
| `mask_path` | `""` (disabled) | JPEG or PNG with the parts of the image the detector may report in |
| `mask_min_valid_fraction` | `0.5` | how much of the detection box has to lie on a valid pixel of the mask |

The launch file starts the node with `config/person_detection.yaml`, which keeps these tuning values in one
place.

## Validity mask

Parts of the camera view where no person can be (the robot body itself, a blind spot behind a mast, ...) can be
excluded by `mask_path`, which accepts a JPEG or PNG image of the camera view. The image is binarised (pixels above
127 are valid, the rest is not), so it does not matter whether it is grayscale, color or softly feathered, and it does
not have to have the resolution of the incoming images - it is rescaled to match them. A bare file name is looked up
in `share/person_detection/masks` an absolute path is used as given, e.g.

```
ros2 launch person_detection person_detection.launch.xml \
  mask_path:=/path/to/masks/helhest-jr-jetson-camera.png
```

A detection is rejected when the fraction of its box area lying on valid pixels is lower than
`mask_min_valid_fraction`, so with the default `0.5` a detection is dropped only when the majority of its area is in
the masked-out part of the image. Use `1.0` to drop every box that touches a masked-out pixel even slightly. The part
of a box that sticks out of the image is not counted against it, and a box that is completely outside of the image is
kept (the mask has no opinion on it).

## Detections from a downscaled image

Running the network on a smaller picture is much cheaper, so the images are often downscaled before they reach the
detector (e.g. by `image_proc::Resize`). The reported boxes are then in the resolution of that smaller image, and
`person_detection::DetectionRescaler` (executable `detection_rescaler`, started by
`launch/detection_rescaler.launch.xml`) turns them back into coordinates of the full-scale camera image:

```
# the detector runs on images with half the resolution of the camera
ros2 run image_proc resize --ros-args -r image/image_raw:=/odin1/image \
  -r image/camera_info:=/odin1/camera_info -p scale_width:=0.5 -p scale_height:=0.5
# and reports the boxes in that smaller resolution
ros2 launch person_detection person_detection.launch.xml image:=/resize/image_raw \
  detections:=/small_detections detections_3d:=/small_detections_3d
# which is the resolution the rescaler expects, too
ros2 launch person_detection detection_rescaler.launch.xml image:=/odin1/image \
  detections:=/small_detections detections_3d:=/small_detections_3d scale_width:=0.5 scale_height:=0.5
```

| Topic | Type | Direction | Notes |
| --- | --- | --- | --- |
| `image` | `sensor_msgs/Image` | subscribes | the full-scale image, only to learn its resolution, via `image_transport` |
| `detections` | `vision_msgs/BoundingBox2DArray` | subscribes | the boxes in the resolution of the downscaled images |
| `detections_3d` | `vision_msgs/Detection2DArray` | subscribes | the same detections, with the 3D poses |
| `~/scaled_detections` | `vision_msgs/BoundingBox2DArray` | publishes | the same boxes in the full-scale resolution |
| `~/scaled_detections_3d` | `vision_msgs/Detection2DArray` | publishes | the same detections, boxes rescaled, poses untouched |

| Parameter | Default | Description |
| --- | --- | --- |
| `use_scale` | `true` | the resized image is given by the factors below, not by a fixed size |
| `scale_width` | `1.0` | the factor the full-scale image width is multiplied by when it is downscaled |
| `scale_height` | `1.0` | the factor the full-scale image height is multiplied by when it is downscaled |
| `width` | `-1` | the width of the downscaled image, used when `use_scale` is false |
| `height` | `-1` | the height of the downscaled image, used when `use_scale` is false |
| `image_transport` | `compressed` | transport used for the subscribed full-scale image |

These are the parameters of the `image_proc::Resize` node, so one parameter file can be given to both nodes and the
scaling cannot get out of sync. A dimension left at `-1` is not resized, so the coordinates in it are only multiplied
by 1.

The rescaler subscribes to the full-scale images to learn the resolution the detections should end up in (needed when
`use_scale` is false), and it follows a resolution change while running. Until the first image is received, the
detections it would have to drop are only warned about.

Only the pixel coordinates are recomputed - the box center and its size. The 3D positions in `detections_3d` are
published unchanged: the detector estimated them from a `CameraInfo` that `image_proc::Resize` scales the same way it
scales the images, so they are already valid for the full-scale camera.

## 3D position estimation

With `estimate_3d:=true` the node uses `image_geometry/PinholeCameraModel` to back-project the center of each box
and its top and bottom edges into rays, and scales the center ray such that the box spans `person_height` metres.
The resulting point (the person's mid-height position) is published on `~/detections_3d` in the frame of the
incoming image, i.e. the optical camera frame with `z` forward and `y` down, so downstream nodes are expected to
transform it by TF. The estimates are computed only when something subscribes to `~/detections_3d` or
`~/debug_point`, and their quality follows the quality of the bounding boxes and of the assumed person height.

## Running on a GPU

`src/trt_runner.cpp` is a minimal TensorRT runner. It does not link the CUDA runtime - `libcudart` is opened by
`dlopen()` at runtime and only the few functions it needs (`cudaMalloc`, `cudaFree`, `cudaMemcpyAsync` and the
stream functions) are resolved. The package therefore needs no CUDA toolkit at build or run time, only TensorRT itself
(`cmake/FindTENSORRT.cmake` looks for `NvInfer.h` and `libnvinfer`, pass `-DTENSORRT_DIR=/path/to/TensorRT` when it is
not in the system paths). Engines are not portable between GPUs and TensorRT versions, so build the engine on the
target machine and put it next to the ONNX models:

```
trtexec --onnx=models/yolox_nano.onnx --saveEngine=models/yolox_nano.engine --fp16
colcon build --packages-select person_detection
ros2 launch person_detection person_detection.launch.xml model_path:=yolox_nano.engine
```

## Tests

```
colcon test --packages-select person_detection && colcon test-result --verbose
```

The test sends a random image to the detector and checks it publishes something back. It runs once for every
`yolox_*.onnx`/`yolox_*.engine` model found in `models/` (the TensorRT ones only when the package was built with
TensorRT support) and is skipped when no model is installed. For the same models it also checks the validity mask: that
a fully white mask changes nothing and that a mask with the found detections blacked out rejects all of them. The mask
binarisation and the box scoring are covered by `test_mask_filter`, which needs no model.

`test_detection_rescaler` needs no model either - it hands the rescaler detections in a small resolution and checks
they come out in the full-scale one, with their 3D poses left as they were.
