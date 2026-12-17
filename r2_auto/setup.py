from setuptools import setup

package_name = 'r2_auto'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name, 'YDLIDAR_SDM15_python'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'robot_node = r2_auto.robot_node:main',
        ],
    },
)
