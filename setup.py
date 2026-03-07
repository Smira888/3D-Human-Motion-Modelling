from setuptools import setup, find_packages

setup(
    name="motionplex",
    version="0.1.0",
    description="MotionPlex: 3D Human Motion Modeling with HiC Extensions",
    packages=find_packages(where=".", include=["src*", "api*"]),
    python_requires=">=3.9",
    install_requires=[],
)
