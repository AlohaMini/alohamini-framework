// Copyright 2026 AlohaMini contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <memory>
#include <vector>

#include <QApplication>
#include <QPointer>

#include "rclcpp/rclcpp.hpp"
#include "rviz_common/logging.hpp"
#include "rviz_common/properties/property.hpp"
#include "rviz_common/properties/property_tree_model.hpp"
#include "rviz_common/render_panel.hpp"
#include "rviz_common/ros_integration/ros_client_abstraction.hpp"
#include "rviz_common/view_manager.hpp"
#include "rviz_common/visualization_frame.hpp"
#include "rviz_common/visualization_manager.hpp"
#include "rviz_common/visualizer_app.hpp"

int main(int argc, char ** argv)
{
  auto arguments = rclcpp::remove_ros_arguments(argc, argv);
  if (qgetenv("XDG_SESSION_TYPE") == "wayland" && !qEnvironmentVariableIsSet("QT_QPA_PLATFORM") &&
    std::find(arguments.begin(), arguments.end(), "-platform") == arguments.end())
  {
    arguments.insert(arguments.end(), {"-platform", "xcb"});
  }
  std::vector<char *> qt_arguments;
  for (auto & argument : arguments) {
    qt_arguments.push_back(argument.data());
  }
  int qt_argc = static_cast<int>(qt_arguments.size());
  qt_arguments.push_back(nullptr);
  QApplication app(qt_argc, qt_arguments.data());
  const auto logger = rclcpp::get_logger("alohamini_rviz");
  rviz_common::set_logging_handlers(
    [logger](const std::string & msg, const std::string &, size_t) {
      RCLCPP_DEBUG(logger, "%s", msg.c_str());
    },
    [logger](const std::string & msg, const std::string &, size_t) {
      RCLCPP_INFO(logger, "%s", msg.c_str());
    },
    [logger](const std::string & msg, const std::string &, size_t) {
      RCLCPP_WARN(logger, "%s", msg.c_str());
    },
    [logger](const std::string & msg, const std::string &, size_t) {
      RCLCPP_ERROR(logger, "%s", msg.c_str());
    });
  rviz_common::VisualizerApp visualizer(
    std::make_unique<rviz_common::ros_integration::RosClientAbstraction>());
  visualizer.setApp(&app);
  if (!visualizer.init(argc, argv)) {
    return 1;
  }

  std::vector<QPointer<rviz_common::VisualizationManager>> managers;
  for (auto * widget : QApplication::topLevelWidgets()) {
    if (auto * frame = qobject_cast<rviz_common::VisualizationFrame *>(widget)) {
      auto * manager = frame->getManager();
      auto * views = manager->getViewManager();
      // RViz 14.1.23 leaves this allocation unowned. A Qt parent also works
      // with versions that explicitly delete it: QObject removes dead children.
      if (!views->parent()) {
        views->setParent(manager);
      }
      managers.emplace_back(manager);
    }
  }
  const int result = app.exec();
  for (const auto & manager : managers) {
    if (manager) {
      manager->stopUpdate();
      manager->getRenderPanel()->setViewController(nullptr);
      // Destroy cameras while their DisplayContext/Ogre scene is still alive.
      // This also releases each view's reset_time service and its NodeBase
      // references before RMW libraries unload. Qt later owns the empty manager.
      manager->getViewManager()->getPropertyModel()->getRoot()->removeChildren();
    }
  }
  return result;
}
