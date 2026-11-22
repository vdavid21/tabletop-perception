from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    config = PathJoinSubstitution(
        [FindPackageShare('tabletop_bringup'), 'config', 'tabletop.yaml'])
    viewer = LaunchConfiguration('viewer')
    overlay = LaunchConfiguration('overlay')

    return LaunchDescription([
        DeclareLaunchArgument(
            'viewer', default_value='false',
            description='Start the Foxglove bridge'),
        DeclareLaunchArgument(
            'overlay', default_value=viewer,
            description='Publish the compressed overlay (follows viewer unless set)'),

        Node(package='tabletop_camera', executable='camera_node',
             namespace='camera', parameters=[config], output='screen'),

        Node(package='tabletop_segmentation', executable='segmentation_node',
             namespace='segmentation',
             remappings=[('image', '/camera/image_raw')],
             parameters=[config,
                         {'publish_overlay': ParameterValue(overlay, value_type=bool)}],
             output='screen'),

        Node(package='foxglove_bridge', executable='foxglove_bridge',
             condition=IfCondition(viewer), output='screen'),
    ])
