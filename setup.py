from setuptools import find_packages, setup
from glob import glob

package_name = 'custom_nav_system_amr'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ros2',
    maintainer_email='ros2@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            "robot_haritalama=custom_nav_system_amr.robot_haritalama:main",
            "target_path_robot=custom_nav_system_amr.target_path_robot:main",
            "astar_path_planner=custom_nav_system_amr.astar_path_planner:main",
            "path_visualizer=custom_nav_system_amr.path_visualizer:main",
            "move_robot_automatically=custom_nav_system_amr.move_robot_automatically:main"
        ],
    },
)
