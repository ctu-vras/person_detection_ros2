// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Czech Technical University in Prague

/**
 * \file
 * \brief Tests of the node that recomputes the pixel coordinates of detections found on a downscaled image.
 */

#include <chrono>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <cv_bridge/cv_bridge.hpp>
#include <person_detection/detection_rescaler.hpp>
#include <rclcpp/executors/single_threaded_executor.hpp>
#include <rclcpp/node.hpp>
#include <rclcpp/node_options.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>
#include <vision_msgs/msg/bounding_box2_d.hpp>
#include <vision_msgs/msg/bounding_box2_d_array.hpp>
#include <vision_msgs/msg/detection2_d.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <vision_msgs/msg/object_hypothesis_with_pose.hpp>

using namespace std::chrono_literals;

namespace {

using person_detection::ResizeParams;

//! \brief Frame id of the test messages, also used to recognize the results of this test.
constexpr char TEST_FRAME[] = "test_camera";

//! \brief Namespace the tested node (and this test) run in, so that they do not interfere with the system.
constexpr char TEST_NAMESPACE[] = "/person_detection_rescaler_test";

//! \brief Resolution of the images the test publishes to the rescaler.
constexpr int FULL_WIDTH = 320;
constexpr int FULL_HEIGHT = 240;

//! \brief Resolution of the images the test pretends the detector ran on.
constexpr int SMALL_WIDTH = 160;
constexpr int SMALL_HEIGHT = 120;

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

/**
 * \brief Node options that put the tested rescaler to the namespace of this test.
 * \param[in] name Name of the node; use a different one whenever two rescalers are alive at the same time.
 */
rclcpp::NodeOptions rescalerOptions(const std::string& name) {
  rclcpp::NodeOptions options;
  options.arguments({
      "--ros-args", "-r", std::string("__ns:=") + TEST_NAMESPACE, "-r", std::string("__node:=") + name});
  // the raw transport keeps the test independent on the compressed transport plugin
  options.append_parameter_override("image_transport", "raw");
  return options;
}

/**
 * \brief Node options that put the node talking to the tested rescalers to the namespace of this test.
 */
rclcpp::NodeOptions testNamespaceOptions() {
  rclcpp::NodeOptions options;
  options.arguments({"--ros-args", "-r", std::string("__ns:=") + TEST_NAMESPACE});
  return options;
}

//! \brief A detection box with the given center and size, so that the two are never mixed up by accident.
vision_msgs::msg::BoundingBox2D testBox(const double x, const double y, const double width, const double height) {
  vision_msgs::msg::BoundingBox2D box;
  box.center.position.x = x;
  box.center.position.y = y;
  box.size_x = width;
  box.size_y = height;
  return box;
}

class DetectionRescaler : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_TRUE(rclcpp::ok()) << "rclcpp was not initialized";
    testNode_ = std::make_shared<rclcpp::Node>(
      "detection_rescaler_test_client", testNamespaceOptions());
  }

  /**
   * \brief Publish the test messages until the rescaler answers them, or until the timeout runs out.
   * \details Discovery takes some time and the rescaler needs the image before the first detection, so the messages
   *   are sent repeatedly.
   * \param[in] rescaler The tested node.
   * \param[in] publish Called repeatedly until something is received.
   * \param[in] received Whether the answer has already been received.
   * \return \c true if the rescaler answered in time.
   */
  bool waitForAnswer(const std::shared_ptr<person_detection::DetectionRescaler>& rescaler,
      const std::function<void()>& publish, const std::function<bool()>& received) {
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(rescaler);
    executor.add_node(testNode_);

    const auto stop = std::chrono::steady_clock::now() + 60s;
    auto lastPublish = std::chrono::steady_clock::now() - 1s;
    while (std::chrono::steady_clock::now() < stop && !received()) {
      if (std::chrono::steady_clock::now() - lastPublish > 50ms) {
        publish();
        lastPublish = std::chrono::steady_clock::now();
      }
      executor.spin_some(10ms);
    }
    executor.remove_node(rescaler);
    executor.remove_node(testNode_);
    return received();
  }

  //! \brief Node that talks to the tested rescalers.
  rclcpp::Node::SharedPtr testNode_;
};

// The node takes the same parameters as image_proc::Resize and learns the resolution of the full-scale images from
// the images it subscribes to, so it knows how much the received coordinates differ from the full-scale ones.
TEST_F(DetectionRescaler, RescalesFixedSizedDetections) {
  auto options = rescalerOptions("fixed_size_rescaler");
  options.append_parameter_override("use_scale", false);
  options.append_parameter_override("width", SMALL_WIDTH);
  options.append_parameter_override("height", SMALL_HEIGHT);
  const auto rescaler = std::make_shared<person_detection::DetectionRescaler>(options);

  const double factorX = static_cast<double>(FULL_WIDTH) / static_cast<double>(SMALL_WIDTH);
  const double factorY = static_cast<double>(FULL_HEIGHT) / static_cast<double>(SMALL_HEIGHT);

  const cv::Mat image(FULL_HEIGHT, FULL_WIDTH, CV_8UC3, cv::Scalar(0));
  const auto imageMsg = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", image).toImageMsg();
  imageMsg->header.frame_id = TEST_FRAME;

  vision_msgs::msg::BoundingBox2DArray boxes;
  boxes.header.frame_id = TEST_FRAME;
  boxes.boxes.push_back(testBox(10.0, 20.0, 30.0, 40.0));

  vision_msgs::msg::Detection2DArray detections;
  detections.header.frame_id = TEST_FRAME;
  vision_msgs::msg::Detection2D detection;
  detection.header.frame_id = TEST_FRAME;
  detection.bbox = testBox(50.0, 60.0, 70.0, 80.0);
  vision_msgs::msg::ObjectHypothesisWithPose hypothesis;
  hypothesis.pose.pose.position.x = 1.5;
  hypothesis.pose.pose.position.y = -2.5;
  hypothesis.pose.pose.position.z = 3.5;
  hypothesis.hypothesis.class_id = "person";
  hypothesis.hypothesis.score = 0.75;
  detection.results.push_back(hypothesis);
  detections.detections.push_back(detection);

  vision_msgs::msg::BoundingBox2DArray::ConstSharedPtr scaledBoxes;
  vision_msgs::msg::Detection2DArray::ConstSharedPtr scaledDetections;
  auto boxesSub = testNode_->create_subscription<vision_msgs::msg::BoundingBox2DArray>(
    privateTopic(*rescaler, "scaled_detections"), rclcpp::QoS(10),
      [&](const vision_msgs::msg::BoundingBox2DArray::ConstSharedPtr& msg) {
        if (msg->header.frame_id == TEST_FRAME) {
          scaledBoxes = msg;
        }
    });
  auto detectionsSub = testNode_->create_subscription<vision_msgs::msg::Detection2DArray>(
    privateTopic(*rescaler, "scaled_detections_3d"), rclcpp::QoS(10),
      [&](const vision_msgs::msg::Detection2DArray::ConstSharedPtr& msg) {
        if (msg->header.frame_id == TEST_FRAME) {
          scaledDetections = msg;
        }
    });

  auto imagePub = testNode_->create_publisher<sensor_msgs::msg::Image>(
    nodeNamespace(*rescaler) + "/image", rclcpp::QoS(1));
  auto boxesPub = testNode_->create_publisher<vision_msgs::msg::BoundingBox2DArray>(
    nodeNamespace(*rescaler) + "/detections", rclcpp::QoS(10));
  auto detectionsPub = testNode_->create_publisher<vision_msgs::msg::Detection2DArray>(
    nodeNamespace(*rescaler) + "/detections_3d", rclcpp::QoS(10));

  const auto publish =
    [&]() {
      imagePub->publish(*imageMsg);
      boxesPub->publish(boxes);
      detectionsPub->publish(detections);
    };
  const auto received =
    [&]() {
      return scaledBoxes != nullptr && scaledDetections != nullptr;
    };

  ASSERT_TRUE(waitForAnswer(rescaler, publish, received))
    << "The rescaler did not publish anything to its scaled_detections topics";

  ASSERT_EQ(1u, scaledBoxes->boxes.size());
  EXPECT_DOUBLE_EQ(10.0 * factorX, scaledBoxes->boxes[0].center.position.x);
  EXPECT_DOUBLE_EQ(20.0 * factorY, scaledBoxes->boxes[0].center.position.y);
  EXPECT_DOUBLE_EQ(30.0 * factorX, scaledBoxes->boxes[0].size_x);
  EXPECT_DOUBLE_EQ(40.0 * factorY, scaledBoxes->boxes[0].size_y);

  ASSERT_EQ(1u, scaledDetections->detections.size());
  const auto& scaled = scaledDetections->detections[0];
  EXPECT_DOUBLE_EQ(50.0 * factorX, scaled.bbox.center.position.x);
  EXPECT_DOUBLE_EQ(60.0 * factorY, scaled.bbox.center.position.y);
  EXPECT_DOUBLE_EQ(70.0 * factorX, scaled.bbox.size_x);
  EXPECT_DOUBLE_EQ(80.0 * factorY, scaled.bbox.size_y);

  // The 3D position is computed from a camera info scaled the same way the images are, so it has to stay untouched.
  ASSERT_EQ(1u, scaled.results.size());
  EXPECT_DOUBLE_EQ(1.5, scaled.results[0].pose.pose.position.x);
  EXPECT_DOUBLE_EQ(-2.5, scaled.results[0].pose.pose.position.y);
  EXPECT_DOUBLE_EQ(3.5, scaled.results[0].pose.pose.position.z);
  EXPECT_EQ("person", scaled.results[0].hypothesis.class_id);
  EXPECT_FLOAT_EQ(0.75F, scaled.results[0].hypothesis.score);
  EXPECT_EQ(TEST_FRAME, scaled.header.frame_id);
  EXPECT_EQ(TEST_FRAME, scaledDetections->header.frame_id);
}

// When the scaling is given by the factors, the resolution of the full-scale images is not needed and the rescaler
// can start working before the first image arrives.
TEST_F(DetectionRescaler, RescalesScaledDetectionsWithoutImages) {
  auto options = rescalerOptions("scale_rescaler");
  options.append_parameter_override("scale_width", 0.5);
  options.append_parameter_override("scale_height", 0.25);
  const auto rescaler = std::make_shared<person_detection::DetectionRescaler>(options);

  vision_msgs::msg::BoundingBox2DArray boxes;
  boxes.header.frame_id = TEST_FRAME;
  boxes.boxes.push_back(testBox(10.0, 20.0, 30.0, 40.0));

  vision_msgs::msg::BoundingBox2DArray::ConstSharedPtr scaledBoxes;
  auto boxesSub = testNode_->create_subscription<vision_msgs::msg::BoundingBox2DArray>(
    privateTopic(*rescaler, "scaled_detections"), rclcpp::QoS(10),
      [&](const vision_msgs::msg::BoundingBox2DArray::ConstSharedPtr& msg) {
        if (msg->header.frame_id == TEST_FRAME) {
          scaledBoxes = msg;
        }
    });
  auto boxesPub = testNode_->create_publisher<vision_msgs::msg::BoundingBox2DArray>(
    nodeNamespace(*rescaler) + "/detections", rclcpp::QoS(10));

  const auto publish =
    [&]() {
      boxesPub->publish(boxes);
    };
  const auto received =
    [&]() {
      return scaledBoxes != nullptr;
    };

  ASSERT_TRUE(waitForAnswer(rescaler, publish, received)) << "The rescaler did not publish anything even though it "
    "does not need the images to compute the scaling when it is given by the scale factors";

  ASSERT_EQ(1u, scaledBoxes->boxes.size());
  EXPECT_DOUBLE_EQ(20.0, scaledBoxes->boxes[0].center.position.x);  // 10 / 0.5
  EXPECT_DOUBLE_EQ(80.0, scaledBoxes->boxes[0].center.position.y);  // 20 / 0.25
  EXPECT_DOUBLE_EQ(60.0, scaledBoxes->boxes[0].size_x);
  EXPECT_DOUBLE_EQ(160.0, scaledBoxes->boxes[0].size_y);
}

TEST_F(DetectionRescaler, RejectsNonsensicalScaling) {
  auto scaleOptions = rescalerOptions("invalid_scale_rescaler");
  scaleOptions.append_parameter_override("scale_height", 0.0);
  EXPECT_THROW(std::make_shared<person_detection::DetectionRescaler>(scaleOptions), std::invalid_argument);

  auto sizeOptions = rescalerOptions("invalid_size_rescaler");
  sizeOptions.append_parameter_override("use_scale", false);
  sizeOptions.append_parameter_override("width", 0);
  EXPECT_THROW(std::make_shared<person_detection::DetectionRescaler>(sizeOptions), std::invalid_argument);
}

TEST(InverseResizeFactors, ScaleModeIsTheInverseOfTheImageScaling) {
  ResizeParams params;
  params.use_scale = true;
  params.scale_width = 0.5;
  params.scale_height = 0.125;

  const auto factors = person_detection::inverseResizeFactors(params, person_detection::Size(FULL_WIDTH, FULL_HEIGHT));
  ASSERT_TRUE(factors.has_value());
  EXPECT_DOUBLE_EQ(2.0, factors->x);
  EXPECT_DOUBLE_EQ(8.0, factors->y);

  // The resolution of the images does not matter in this mode, the coordinates are scaled by a constant.
  const auto unknown = person_detection::inverseResizeFactors(params, person_detection::Size(0, 0));
  ASSERT_TRUE(unknown.has_value());
  EXPECT_DOUBLE_EQ(2.0, unknown->x);
  EXPECT_DOUBLE_EQ(8.0, unknown->y);

  params.scale_width = 0.0;
  EXPECT_FALSE(
    person_detection::inverseResizeFactors(params, person_detection::Size(FULL_WIDTH, FULL_HEIGHT)).has_value());
}

TEST(InverseResizeFactors, FixedSizeModeNeedsTheFullResolution) {
  ResizeParams params;
  params.use_scale = false;
  params.width = SMALL_WIDTH;
  params.height = SMALL_HEIGHT;

  const auto factors = person_detection::inverseResizeFactors(params, person_detection::Size(FULL_WIDTH, FULL_HEIGHT));
  ASSERT_TRUE(factors.has_value());
  EXPECT_DOUBLE_EQ(static_cast<double>(FULL_WIDTH) / SMALL_WIDTH, factors->x);
  EXPECT_DOUBLE_EQ(static_cast<double>(FULL_HEIGHT) / SMALL_HEIGHT, factors->y);

  // Without knowing the full resolution, the scaling of a fixed-size image cannot be determined.
  EXPECT_FALSE(person_detection::inverseResizeFactors(params, person_detection::Size(0, 0)).has_value());
}

TEST(InverseResizeFactors, DimensionsKeptAsIs) {
  ResizeParams params;
  params.use_scale = false;
  params.width = SMALL_WIDTH;
  params.height = -1;  // the height is not resized

  const auto factors = person_detection::inverseResizeFactors(params, person_detection::Size(FULL_WIDTH, FULL_HEIGHT));
  ASSERT_TRUE(factors.has_value());
  EXPECT_DOUBLE_EQ(static_cast<double>(FULL_WIDTH) / SMALL_WIDTH, factors->x);
  EXPECT_DOUBLE_EQ(1.0, factors->y);

  params.width = -1;
  const auto identity = person_detection::inverseResizeFactors(params, person_detection::Size(FULL_WIDTH, FULL_HEIGHT));
  ASSERT_TRUE(identity.has_value());
  EXPECT_DOUBLE_EQ(1.0, identity->x);
  EXPECT_DOUBLE_EQ(1.0, identity->y);
}

}  // namespace

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
