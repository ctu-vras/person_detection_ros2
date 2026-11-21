// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Czech Technical University in Prague

/**
 * \file
 * \brief Tests that every available inference backend can process an image and publish the results.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <ament_index_cpp/get_package_share_path.hpp>
#include <cras_cpp_common/image_transport.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <person_detection/person_detection.hpp>
#include <rclcpp/executors/single_threaded_executor.hpp>
#include <rclcpp/node.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/bounding_box2_d_array.hpp>

using namespace std::chrono_literals;

namespace {

//! \brief Frame id of the test images, also used to recognize the results of this test.
constexpr char TEST_FRAME[] = "test_camera";

//! \brief Namespace the tested node (and this test) run in, so that they do not interfere with the system.
constexpr char TEST_NAMESPACE[] = "/person_detection_test";

//! \brief Path of the directory with the bundled models, or empty string when there is none.
std::string modelsDir() {
  std::vector<std::string> candidates;
#ifdef PERSON_DETECTION_SOURCE_MODELS_DIR
  // so that the test can be run even when the package is not installed
  candidates.push_back(PERSON_DETECTION_SOURCE_MODELS_DIR);
#endif
  try {
    candidates.push_back(ament_index_cpp::get_package_share_path("person_detection") / "models");
  } catch (const std::exception&) {
    // the package is not installed, only the models in its sources can be tested
  }
  for (const auto& candidate : candidates) {
    std::error_code error;
    if (std::filesystem::is_directory(candidate, error)) {
      return candidate;
    }
  }
  return {};
}

//! \brief All YOLOX models that can be run on this machine, with the extensions the backends understand.
std::vector<std::string> availableModels() {
  const std::string dir = modelsDir();
  if (dir.empty()) {
    return {};
  }
  std::vector<std::string> models;
  std::error_code error;
  for (const auto& entry : std::filesystem::directory_iterator(dir, error)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind("yolox_", 0) != 0) {
      continue;
    }
#ifdef HAS_TENSORRT
    if (name.size() > 7 && name.compare(name.size() - 7, 7, ".engine") == 0) {
      models.push_back(entry.path().string());
    }
#endif
    // The ONNX models are run by OpenCV DNN even when TensorRT is available.
    if (name.size() > 5 && name.compare(name.size() - 5, 5, ".onnx") == 0) {
      models.push_back(entry.path().string());
    }
  }
  std::sort(models.begin(), models.end());
  return models;
}

//! \brief Name of the namespace of the node, without the trailing slash.
std::string nodeNamespace(const rclcpp::Node& node) {
  std::string ns{node.get_namespace()};
  while (ns.size() > 1 && ns.back() == '/') {
    ns.pop_back();
  }
  return ns;
}

//! \brief Name of the node's private topic, as the node itself resolves it.
std::string privateTopic(const rclcpp::Node& node, const std::string& topic) {
  return nodeNamespace(node) + '/' + node.get_name() + '/' + topic;
}

//! \brief Node options that put the node to the namespace of this test.
rclcpp::NodeOptions testNamespaceOptions() {
  rclcpp::NodeOptions options;
  options.arguments({"--ros-args", "-r", std::string("__ns:=") + TEST_NAMESPACE});
  return options;
}

/**
 * \brief Create a detector with the given model, in the namespace of this test.
 * \param[in] model Path of the model to load.
 * \param[in] name Name of the node; use a different one whenever two detectors are alive at the same time.
 * \param[in] maskPath Path of the validity mask to use, or an empty string for no mask.
 * \return The detector, or \c nullptr (and a failed test) if the model cannot be loaded.
 */
person_detection::PersonDetection::SharedPtr createDetector(
    const std::string& model, const std::string& name = "person_detection", const std::string& maskPath = "") {
  rclcpp::NodeOptions options;
  options.arguments({
      "--ros-args", "-r", std::string("__ns:=") + TEST_NAMESPACE, "-r", std::string("__node:=") + name});
  options.append_parameter_override("model_path", model);
  // Set the threshold so low that the network output gets decoded (and non-empty boxes are produced) even for
  // a picture of noise. Which (if any) boxes are produced is not checked, see the test bodies.
  options.append_parameter_override("score_threshold", 0.0005);
  // the raw transport keeps the test independent on the compressed transport plugin
  options.append_parameter_override("image_transport", "raw");
  if (!maskPath.empty()) {
    options.append_parameter_override("mask_path", maskPath);
  }
  try {
    return std::make_shared<person_detection::PersonDetection>(options);
  } catch (const std::exception& e) {
    ADD_FAILURE() << "Could not load model " << model << ": " << e.what();
    return nullptr;
  }
}

/**
 * \brief Send the given image to the detector until it publishes detections for it.
 * \details Discovery takes some time and inference on CPU can be slow, so the image is sent repeatedly.
 * \return The received detections message, or \c nullptr if the detector did not answer in time.
 */
vision_msgs::msg::BoundingBox2DArray::ConstSharedPtr publishAndWait(
    const person_detection::PersonDetection::SharedPtr& detector, const rclcpp::Node::SharedPtr& testNode,
    const sensor_msgs::msg::Image::ConstSharedPtr& msg, const std::chrono::milliseconds& timeout) {
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(detector);
  executor.add_node(testNode);

  vision_msgs::msg::BoundingBox2DArray::ConstSharedPtr receivedDetections;
  auto detectionsSub = testNode->create_subscription<vision_msgs::msg::BoundingBox2DArray>(
    privateTopic(*detector, "detections"), rclcpp::QoS(10),
      [&](const vision_msgs::msg::BoundingBox2DArray::ConstSharedPtr& detections) {
        if (detections->header.frame_id == TEST_FRAME) {
          receivedDetections = detections;  // somebody else is probably running a detector as well
        }
    });
  auto imagePub = testNode->create_publisher<sensor_msgs::msg::Image>(
    nodeNamespace(*detector) + "/image", rclcpp::QoS(1));

  const auto stop = std::chrono::steady_clock::now() + timeout;
  auto lastSend = std::chrono::steady_clock::now() - 1s;
  while (std::chrono::steady_clock::now() < stop && !receivedDetections) {
    if (std::chrono::steady_clock::now() - lastSend > 200ms && imagePub->get_subscription_count() > 0) {
      imagePub->publish(*msg);
      lastSend = std::chrono::steady_clock::now();
    }
    executor.spin_some(10ms);
  }
  executor.remove_node(detector);
  executor.remove_node(testNode);
  return receivedDetections;
}

class PersonDetection : public ::testing::TestWithParam<std::string> {
protected:
  void SetUp() override {
    ASSERT_TRUE(rclcpp::ok()) << "rclcpp was not initialized";
    testNode_ = std::make_shared<rclcpp::Node>("person_detection_test_client", testNamespaceOptions());
  }

  /**
   * \brief Run one detector with the tested model and the given mask on the given image.
   * \param[in] name Name of the detector node; use a different one whenever two detectors could be alive at once.
   * \param[in] maskPath Path of the validity mask to use, empty for no mask.
   * \param[in] msg Image to send to the detector.
   * \return The published detections, or \c nullptr if the detector did not work as expected.
   */
  vision_msgs::msg::BoundingBox2DArray::ConstSharedPtr runDetector(const std::string& name,
      const std::string& maskPath, const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
    const auto detector = createDetector(GetParam(), name, maskPath);
    if (detector == nullptr) {
      return nullptr;
    }
    return publishAndWait(detector, testNode_, msg, 120s);
  }

  //! \brief Node that talks to the tested detectors.
  rclcpp::Node::SharedPtr testNode_;
};

// Send a random image to the detector and check that it returns something. The found boxes themselves are not
// checked - a picture of noise contains no person and the network output is not portable across OpenCV versions.
TEST_P(PersonDetection, RandomImage) {
  const std::string& model = GetParam();

  const auto detector = createDetector(model);
  ASSERT_NE(detector, nullptr);

  const auto testNode = testNode_;
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(detector);
  executor.add_node(testNode);

  vision_msgs::msg::BoundingBox2DArray lastDetections;
  size_t numDetections = 0;
  const auto detectionsCallback =
    [&](const vision_msgs::msg::BoundingBox2DArray::ConstSharedPtr& msg) {
      if (msg->header.frame_id != TEST_FRAME) {
        return;  // somebody else is probably running a detector as well
      }
      lastDetections = *msg;
      ++numDetections;
    };
  auto detectionsSub = testNode->create_subscription<vision_msgs::msg::BoundingBox2DArray>(
    privateTopic(*detector, "detections"), rclcpp::QoS(10), detectionsCallback);

  // The debug image is drawn and published by a worker thread, so let the test cover it as well.
  size_t numDebugImages = 0;
  cras::ImageTransport imageTransport(*testNode);
  const cras::ImageTransportHints hints(*testNode, "raw");
  auto debugSub = imageTransport.subscribe(
    privateTopic(*detector, "debug_image"), rclcpp::QoS(1),
      [&](const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
        if (msg->header.frame_id == TEST_FRAME) {
          ++numDebugImages;
        }
      }, nullptr, &hints);

  auto imagePub = testNode->create_publisher<sensor_msgs::msg::Image>(
    nodeNamespace(*detector) + "/image", rclcpp::QoS(1));

  cv::Mat image(240, 320, CV_8UC3);
  cv::randu(image, cv::Scalar::all(0), cv::Scalar::all(255));
  auto msg = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", image).toImageMsg();
  msg->header.frame_id = TEST_FRAME;

  // Discovery takes some time and inference on CPU can be slow, so keep sending the image till we get a
  // response (or till we give up).
  const auto stop = std::chrono::steady_clock::now() + 120s;
  auto lastSend = std::chrono::steady_clock::now() - 1s;
  while (std::chrono::steady_clock::now() < stop && (numDetections == 0 || numDebugImages == 0)) {
    if (std::chrono::steady_clock::now() - lastSend > 200ms && imagePub->get_subscription_count() > 0) {
      imagePub->publish(*msg);
      lastSend = std::chrono::steady_clock::now();
    }
    executor.spin_some(10ms);
  }

  EXPECT_GT(numDetections, 0u) << "The detector with model " << model << " did not publish any detections";
  EXPECT_GT(numDebugImages, 0u) << "The detector with model " << model << " did not publish a debug image";
  for (const auto& box : lastDetections.boxes) {
    EXPECT_GT(box.size_x, 0);
    EXPECT_GT(box.size_y, 0);
    EXPECT_TRUE(std::isfinite(box.center.position.x));
    EXPECT_TRUE(std::isfinite(box.center.position.y));
  }
}

// The mask rejects the detections whose major area lies in a masked-out part of the image. The test first finds what
// the detector reports on a picture of noise, then it checks that a fully valid mask changes nothing and that a mask
// with exactly the found places blacked out rejects all of them.
TEST_P(PersonDetection, MaskRejectsDetections) {
  const std::string& model = GetParam();

  cv::Mat image(240, 320, CV_8UC3);
  cv::randu(image, cv::Scalar::all(0), cv::Scalar::all(255));
  auto msg = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", image).toImageMsg();
  msg->header.frame_id = TEST_FRAME;

  const auto control = runDetector("person_detection", "", msg);
  ASSERT_NE(control, nullptr);
  if (control->boxes.empty()) {
    GTEST_SKIP() << "The model produced no boxes on the test image, so there is nothing to mask out";
  }

  // The masks are written in a different resolution than the processed images, so that their rescaling is covered.
  constexpr int SCALE = 2;
  const std::filesystem::path prefix = std::filesystem::temp_directory_path() /
                                       ("person_detection_test_mask_" + std::filesystem::path(model).stem().string());
  const std::string validMaskFile = (prefix.string() + "_valid.png");
  const std::string maskedMaskFile = (prefix.string() + "_masked.png");

  cv::Mat validMask(cv::Size(SCALE * image.cols, SCALE * image.rows), CV_8UC1, cv::Scalar(255));
  ASSERT_TRUE(cv::imwrite(validMaskFile, validMask)) << "Cannot write " << validMaskFile;
  const auto unmasked = runDetector("person_detection_valid_mask", validMaskFile, msg);
  ASSERT_NE(unmasked, nullptr);
  EXPECT_EQ(control->boxes.size(), unmasked->boxes.size())
    << "A mask without any invalid pixel should not reject anything";

  constexpr double MARGIN = 0.25;  // how much bigger than the box the blacked-out area around it is
  for (const auto& box : control->boxes) {
    // Black out the whole neighbourhood of the found box, so that it is rejected even if it shifts a bit.
    const cv::Rect blackOut(
        static_cast<int>(std::floor(SCALE * (box.center.position.x - box.size_x * (0.5 + MARGIN)))),
        static_cast<int>(std::floor(SCALE * (box.center.position.y - box.size_y * (0.5 + MARGIN)))),
        static_cast<int>(std::ceil(SCALE * box.size_x * (1.0 + 2.0 * MARGIN))),
        static_cast<int>(std::ceil(SCALE * box.size_y * (1.0 + 2.0 * MARGIN))));
    const cv::Rect insideImage = blackOut & cv::Rect(0, 0, validMask.cols, validMask.rows);
    ASSERT_GT(insideImage.area(), 0) << "The found box is not in the image, so the mask cannot cover it";
    validMask(insideImage) = cv::Scalar(0);
  }
  ASSERT_TRUE(cv::imwrite(maskedMaskFile, validMask)) << "Cannot write " << maskedMaskFile;

  const auto masked = runDetector("person_detection_masked", maskedMaskFile, msg);

  std::error_code error;
  std::filesystem::remove(validMaskFile, error);
  std::filesystem::remove(maskedMaskFile, error);

  ASSERT_NE(masked, nullptr);
  EXPECT_TRUE(masked->boxes.empty())
    << "All the boxes found without the mask were blacked out in the mask, but " << masked->boxes.size()
    << " of them were reported anyway";
}

INSTANTIATE_TEST_SUITE_P(BundledModels, PersonDetection, ::testing::ValuesIn(availableModels()));

}  // namespace

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
