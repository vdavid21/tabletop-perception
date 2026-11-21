from setuptools import find_packages, setup

package_name = 'tabletop_segmentation'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='vdavid21',
    maintainer_email='davidvincze21@gmail.com',
    description='ROS 2 node: subscribe to the camera, preprocess, run the FP16 engine, and publish the class mask for Foxglove',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'segmentation_node = tabletop_segmentation.segmentation_node:main',
        ],
    },
)
