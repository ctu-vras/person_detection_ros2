// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Czech Technical University in Prague

/**
 * \file
 * \brief Implementation of a node that recomputes the pixel coordinates of detections found on a downscaled image.
 */

#include <functional>
#include <stdexcept>
#include <string>

#include <person_detection/detection_rescaler.hpp>
#include <rclcpp/qos.hpp>
#include <vision_msgs/msg/bounding_box2_d.hpp>

using sensor_msgs::msg::Image;
using vision_msgs::msg::BoundingBox2D;
using vision_msgs::msg::BoundingBox2DArray;
using vision_msgs::msg::Detection2DArray;

namespace person_detection {

Size::Size(const int width, const int height) : width(width), height(height) {}

bool Size::operator==(const Size& other) const {
  return width == other.width && height == other.height;
}

bool Size::operator!=(const Size& other) const {
  return width != other.width || height != other.height;
}

std::optional<ScaleFactors> inverseResizeFactors(const ResizeParams& params, const Size& full_size) {
  if (params.use_scale) {
    if (params.scale_width <= 0.0 || params.scale_height <= 0.0) {
      return std::nullopt;
    }
    return ScaleFactors {1.0 / params.scale_width, 1.0 / params.scale_height};
  }

  // A dimension left at -1 is not resized, so the coordinates in it already match the full-scale image.
  ScaleFactors factors {1.0, 1.0};
  if (params.width > 0) {
    if (full_size.width <= 0) {
      return std::nullopt;
    }
    factors.x = static_cast<double>(full_size.width) / static_cast<double>(params.width);
  }
  if (params.height > 0) {
    if (full_size.height <= 0) {
      return std::nullopt;
    }
    factors.y = static_cast<double>(full_size.height) / static_cast<double>(params.height);
  }
  return factors;
}

DetectionRescaler::DetectionRescaler(const rclcpp::NodeOptions& options)
    : rclcpp::Node("detection_rescaler", options), image_transport_(*this) {
  params_.use_scale = declare_parameter<bool>("use_scale", true);
  params_.scale_width = declare_parameter<double>("scale_width", 1.0);
  params_.scale_height = declare_parameter<double>("scale_height", 1.0);
  params_.width = static_cast<int>(declare_parameter<int>("width", -1));
  params_.height = static_cast<int>(declare_parameter<int>("height", -1));
  const auto image_transport = declare_parameter<std::string>("image_transport", "compressed");

  if (params_.use_scale && (params_.scale_width <= 0.0 || params_.scale_height <= 0.0)) {
    throw std::invalid_argument(
      "Parameters scale_width and scale_height have to be positive when use_scale is true, but they are " +
      std::to_string(params_.scale_width) + " and " + std::to_string(params_.scale_height));
  }
  if (!params_.use_scale && (params_.width == 0 || params_.height == 0)) {
    throw std::invalid_argument(
      "Parameters width and height have to be either -1 (the dimension is not resized) or positive, but they are " +
      std::to_string(params_.width) + " and " + std::to_string(params_.height));
  }

  scaled_detections_pub_ = create_publisher<BoundingBox2DArray>("~/scaled_detections", 10);
  scaled_detections_3d_pub_ = create_publisher<Detection2DArray>("~/scaled_detections_3d", 10);

  detections_sub_ = create_subscription<BoundingBox2DArray>(
    "detections", rclcpp::QoS(10),
      [this](const BoundingBox2DArray::ConstSharedPtr& detections) {
        detectionsCallback(detections);
      });
  detections_3d_sub_ = create_subscription<Detection2DArray>(
    "detections_3d", rclcpp::QoS(10),
      [this](const Detection2DArray::ConstSharedPtr& detections) {
        detections3dCallback(detections);
      });

  // The full-scale images are only needed to learn the resolution the detections should be scaled up to.
  const cras::ImageTransportHints hints(*this, image_transport);
  image_sub_ = image_transport_.subscribe(
    "image", rclcpp::QoS(1),
      [this](const Image::ConstSharedPtr& image) {
        imageCallback(image);
      }, nullptr, &hints);

  if (params_.use_scale) {
    RCLCPP_INFO(
      get_logger(), "Multiplying the detection coordinates by factor %.3g x %.3g, which is the inverse of the factor"
      " the images are resized by", 1.0 / params_.scale_width, 1.0 / params_.scale_height);
  } else if (params_.width > 0 && params_.height > 0) {
    RCLCPP_INFO(
      get_logger(), "The detections were found in images of %i x %i pixels, multiplying their coordinates by the "
      "ratio of the received full-scale images to that size", params_.width, params_.height);
  } else {
    RCLCPP_WARN(
      get_logger(), "Only one of the width and height parameters is set, the detection coordinates are rescaled"
        " in that dimension only");
  }
}

void DetectionRescaler::imageCallback(const Image::ConstSharedPtr& msg) {
  std::lock_guard<std::mutex> lock(image_mutex_);
  const Size size(msg->width, msg->height);
  if (size != image_size_) {
    RCLCPP_INFO(
      get_logger(), "Full-scale images have %i x %i pixels, rescaling the detection coordinates to this resolution",
      size.width, size.height);
    image_size_ = size;
  }
}

std::optional<ScaleFactors> DetectionRescaler::scaleFactors() const {
  std::lock_guard<std::mutex> lock(image_mutex_);
  return inverseResizeFactors(params_, image_size_);
}

void DetectionRescaler::scaleBox(BoundingBox2D& box, const ScaleFactors& factors) {
  box.center.position.x *= factors.x;
  box.center.position.y *= factors.y;
  box.size_x *= factors.x;
  box.size_y *= factors.y;
}

void DetectionRescaler::detectionsCallback(const BoundingBox2DArray::ConstSharedPtr& msg) {
  const auto factors = scaleFactors();
  if (!factors) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 10000, "The resolution of the full-scale images is not known yet (no image"
        " received on topic image), dropping the detections");
    return;
  }

  BoundingBox2DArray scaled = *msg;  // the header and everything but the pixel coordinates stays as it is
  for (auto& box : scaled.boxes) {
    scaleBox(box, *factors);
  }
  scaled_detections_pub_->publish(scaled);
}

void DetectionRescaler::detections3dCallback(const Detection2DArray::ConstSharedPtr& msg) {
  const auto factors = scaleFactors();
  if (!factors) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 10000, "The resolution of the full-scale images is not known yet (no image"
        " received on topic image), dropping the detections");
    return;
  }

  // The 3D poses are left as they are - the camera info the detector used was scaled the same way the images were,
  // so the estimated positions are already valid for the full-scale images.
  Detection2DArray scaled = *msg;
  for (auto& detection : scaled.detections) {
    scaleBox(detection.bbox, *factors);
  }
  scaled_detections_3d_pub_->publish(scaled);
}

}  // namespace person_detection

#include <rclcpp_components/register_node_macro.hpp>  // NOLINT
RCLCPP_COMPONENTS_REGISTER_NODE(person_detection::DetectionRescaler)
