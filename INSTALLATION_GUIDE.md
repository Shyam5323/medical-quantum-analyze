# Qiskit Installation and Compatibility Guide

## Overview

This guide helps resolve Qiskit versioning errors and ensures proper setup for the quantum machine learning medical image analysis project.

## Prerequisites

- Python 3.8 or higher
- pip package manager

## Step 1: Clean Installation

First, remove any existing Qiskit installations to avoid conflicts:

```bash
pip uninstall qiskit qiskit-aer qiskit-machine-learning qiskit-algorithms -y
```

## Step 2: Install Compatible Versions

Install the specific versions that are known to work together:

```bash
pip install qiskit==2.0.0
pip install qiskit-aer==0.15.0
pip install qiskit-machine-learning==0.8.0
pip install qiskit-algorithms==0.3.0
```

## Step 3: Install Other Dependencies

```bash
pip install -r requirements.txt
```

## Step 4: Test Installation

Run the compatibility test:

```bash
python test_qiskit_compatibility.py
```

## Common Issues and Solutions

### Issue 1: Import Errors

**Error**: `ModuleNotFoundError: No module named 'qiskit'`
**Solution**: Ensure Qiskit is properly installed and you're using the correct Python environment.

### Issue 2: Version Conflicts

**Error**: `ImportError: cannot import name 'X' from 'qiskit.Y'`
**Solution**: This usually indicates version incompatibility. Use the exact versions specified above.

### Issue 3: Primitives API Issues

**Error**: `TypeError: __init__() got an unexpected keyword argument 'sampler'`
**Solution**: The code now includes fallbacks for different Qiskit versions.

### Issue 4: Aer Simulator Issues

**Error**: `AttributeError: 'AerSimulator' object has no attribute 'run'`
**Solution**: The code now properly handles both old and new Aer APIs.

## Alternative: Use Conda

If pip installation fails, try using conda:

```bash
conda install -c conda-forge qiskit=2.0.0
conda install -c conda-forge qiskit-aer=0.15.0
conda install -c conda-forge qiskit-machine-learning=0.8.0
conda install -c conda-forge qiskit-algorithms=0.3.0
```

## Version Compatibility Matrix

| Component               | Version | Notes                   |
| ----------------------- | ------- | ----------------------- |
| qiskit                  | 2.0.0   | Core framework          |
| qiskit-aer              | 0.15.0  | Simulator backend       |
| qiskit-machine-learning | 0.8.0   | ML algorithms           |
| qiskit-algorithms       | 0.3.0   | Optimization algorithms |

## Testing Your Setup

1. **Basic Test**: Run `python test_qiskit_compatibility.py`
2. **Full Test**: Run `python quantum_ml_medical_image_complete.py`

## Troubleshooting

### If tests still fail:

1. Check Python version: `python --version`
2. Check installed packages: `pip list | grep qiskit`
3. Verify environment: `which python` and `which pip`
4. Try virtual environment: `python -m venv qiskit_env`

### Environment Variables

Set these if needed:

```bash
export QISKIT_IN_PARALLEL=False
export QISKIT_PARALLEL=False
```

## Support

If issues persist:

1. Check Qiskit documentation: https://qiskit.org/documentation/
2. Review error logs from the test script
3. Ensure all dependencies are properly installed

## Notes

- The code includes extensive error handling and fallbacks
- Some quantum features may be limited based on your system
- Classical ML components will work regardless of Qiskit status
