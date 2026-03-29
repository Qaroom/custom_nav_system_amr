# launch/custom_nav_system_amr_launch.py
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='custom_nav_system_amr',
            executable='robot_haritalama',
            name='robot_haritalama',
            output='screen'
        ),
        Node(
            package='custom_nav_system_amr',
            executable='target_path_robot',
            name='target_path_robot',
            output='screen'
        ),
        Node(
            package='custom_nav_system_amr',
            executable='move_robot_automatically',
            name='move_robot_automatically',
            output='screen'
        ),
        Node(
            package='custom_nav_system_amr',
            executable='astar_path_planner',
            name='astar_path_planner',
            output='screen'
        ),
        Node(
            package='custom_nav_system_amr',
            executable='path_visualizer',
            name='path_visualizer',
            output='screen'
        ),
    ])
