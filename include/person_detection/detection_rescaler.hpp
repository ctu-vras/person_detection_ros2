// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Czech Technical University in Prague

/**
 * \file
 * \brief Node that recomputes the pixel coordinates of detections found on a downscaled image.
 */

#pragma once

#include <memory>
#include <mutex>
#include <optional>

#include <cras_cpp_common/image_transport.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/bounding_box2_d.hpp>
#include <vision_msgs/msg/bounding_box2_d_array.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

namespace person_detection {

//! \brief The parameters of the \c image_proc::Resize node that produced the downscaled images.
struct ResizeParams {
  //! \brief Whether the resized image is given by the factors below rather than by \ref width and \ref height.
  bool use_scale {true};
  //! \brief The factor the full-scale image width is multiplied by when it is downscaled.
  double scale_width {1.0};
  //! \brief The factor the full-scale image height is multiplied by when it is downscaled.
  double scale_height {1.0};
  //! \brief The width of the downscaled image, or \c -1 when the width is not changed.
  int width {-1};
  //! \brief The height of the downscaled image, or \c -1 when the height is not changed.
  int height {-1};
};

//! \brief How much the pixel coordinates in the two image resolutions differ.
struct ScaleFactors {
  //! \brief The factor for the horizontal coordinate (and for the widths).
  double x;
  //! \brief The factor for the vertical coordinate (and for the heights).
  double y;
};

struct Size {
  Size(int width, int height);
  bool operator==(const Size& other) const;
  bool operator!=(const Size& other) const;
  int width;
  int height;
};

//! \brief The factors mapping detection coordinates from a downscaled image back to the full-scale one.
//! \param[in] params Parameters of the Resize node that downscaled the image the detections were found in.
//! \param[in] full_size Resolution of the full-scale images, <tt>(0, 0)</tt> if it is not known.
//! \return The factors, or \c nullopt when they cannot be determined because \p params ask for a fixed image size
//! and the full-scale resolution is not known, or they ask for scaling by a non-positive factor.
std::optional<ScaleFactors> inverseResizeFactors(const ResizeParams& params, const Size& full_size);

//! \brief Recomputes the pixel coordinates of detections that were found on a downscaled image.
//!
//! Running the detector on a downscaled image saves a lot of compute, but the reported boxes are then in the
//! resolution of that smaller image. This node takes such detections and rescales them to the resolution of the
//! full-scale camera images, which it learns from the images it subscribes to. The scaling is specified by the same
//! parameters an \c image_proc::Resize node would use to create the downscaled images, so the two nodes can be
//! configured together from one parameter file.
//!
//! Only the pixel coordinates are touched. The 3D positions of the detections stay as they are - they were computed
//! from a camera info that was scaled the same way the images were (which is what \c image_proc::Resize does), so
//! they already describe the real-world position of the person.
class DetectionRescaler : public rclcpp::Node {
public:
  //! \brief Reads the resizing parameters and starts subscribing to the images and the detections.
  //! \param[in] options Node options (the node expects the cras_cpp_common image transport wrapper).
  //! \throw std::invalid_argument when the requested scaling makes no sense.
  explicit DetectionRescaler(const rclcpp::NodeOptions& options);

  DetectionRescaler(const DetectionRescaler&) = delete;
  DetectionRescaler& operator=(const DetectionRescaler&) = delete;

private:
  //! \brief Remember the resolution of the full-scale images.
  void imageCallback(const sensor_msgs::msg::Image::ConstSharedPtr& msg);

  //! \brief Rescale the received boxes to the full-scale resolution and publish them.
  void detectionsCallback(const vision_msgs::msg::BoundingBox2DArray::ConstSharedPtr& msg);

  //! \brief Rescale the boxes of the received detections, keep their 3D poses, and publish them.
  void detections3dCallback(const vision_msgs::msg::Detection2DArray::ConstSharedPtr& msg);

  //! \brief The factors the received coordinates have to be multiplied by, or \c nullopt when they are not known.
  std::optional<ScaleFactors> scaleFactors() const;

  //! \brief Rescale the pixel coordinates of one box, in place.
  static void scaleBox(vision_msgs::msg::BoundingBox2D& box, const ScaleFactors& factors);

  //! \brief The parameters of the Resize node that created the images the detector ran on.
  ResizeParams params_;

  //! \brief Guards \ref image_size_, which the image callback writes and the detection callbacks read.
  mutable std::mutex image_mutex_;
  //! \brief Resolution of the last received full-scale image, <tt>(0, 0)</tt> until one is received.
  Size image_size_ {0, 0};

  cras::ImageTransport image_transport_;
  image_transport::Subscriber image_sub_;
  rclcpp::Subscription<vision_msgs::msg::BoundingBox2DArray>::SharedPtr detections_sub_;
  rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr detections_3d_sub_;
  rclcpp::Publisher<vision_msgs::msg::BoundingBox2DArray>::SharedPtr scaled_detections_pub_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr scaled_detections_3d_pub_;
};

}  // namespace person_detection
