from setuptools import setup, find_packages

setup(
    name="mathlib",
    version="1.0.0",
    packages=find_packages(exclude=["tests", "examples", "docs"]),
    install_requires=[],
)
