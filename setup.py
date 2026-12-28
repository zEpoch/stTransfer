from pathlib import Path

from setuptools import find_packages, setup

setup(
    name="stTransfer",
    version="1.0.27",
    description="Transfer single-cell annotations to spatial transcriptomics data.",
    long_description=Path(__file__).with_name("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    author="zhoutao",
    author_email="zhotoa@foxmail.com",
    url="https://github.com/zEpoch/stTransfer",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[
        "anndata>=0.10,<0.13",
        "numpy>=1.23",
        "pandas>=1.5",
        "scanpy>=1.10",
        "scipy>=1.9",
        "scvi-tools>=1.2,<1.5",
        "torch>=2.1",
        "xgboost>=2.0",
    ],
    extras_require={"legacy": ["torch-geometric>=2.4", "torch-cluster>=1.6"]},
)
