from setuptools import setup, find_packages

setup(
    name="rag-toolkit",
    version="0.1.0",
    description="A modular toolkit for Retrieval-Augmented Generation research",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(),
    install_requires=[
        "torch>=1.9.0",
        "transformers>=4.20.0", 
        "sentence-transformers>=2.2.0",
        "faiss-cpu>=1.7.0",
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "datasets>=2.0.0",
        "jsonlines>=3.0.0",
        "pydantic>=1.9.0",
        "click>=8.0.0",
        "rich>=12.0.0",
        "PyYAML>=6.0",
    ],
    extras_require={
        "api": ["openai>=0.27.0", "anthropic>=0.3.0"],
        "search": ["rank-bm25>=0.2.2", "elasticsearch>=8.0.0"], 
        "web": ["streamlit>=1.20.0", "gradio>=3.20.0", "fastapi>=0.95.0"],
        "dev": ["pytest>=7.0.0", "black>=22.0.0", "isort>=5.10.0"],
        "all": [
            "openai>=0.27.0", "anthropic>=0.3.0",
            "rank-bm25>=0.2.2", "elasticsearch>=8.0.0",
            "streamlit>=1.20.0", "gradio>=3.20.0", "fastapi>=0.95.0",
            "pytest>=7.0.0", "black>=22.0.0", "isort>=5.10.0"
        ]
    },
    entry_points={
        "console_scripts": [
            "rag-toolkit=main:main",
        ],
    },
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
)