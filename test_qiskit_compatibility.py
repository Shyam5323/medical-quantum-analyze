#!/usr/bin/env python3
"""
Simple test script to verify Qiskit compatibility fixes
"""

import sys
import traceback

def test_imports():
    """Test all Qiskit imports"""
    print("Testing Qiskit imports...")
    
    # Test core Qiskit
    try:
        from qiskit import QuantumCircuit
        print("✓ QuantumCircuit imported successfully")
    except Exception as e:
        print(f"❌ QuantumCircuit import failed: {e}")
        return False
    
    # Test circuit library
    try:
        from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
        print("✓ Circuit library imported successfully")
    except Exception as e:
        print(f"❌ Circuit library import failed: {e}")
        return False
    
    # Test quantum ML
    try:
        from qiskit_machine_learning.algorithms import VQC, QSVC
        print("✓ Quantum ML algorithms imported successfully")
    except Exception as e:
        print(f"❌ Quantum ML algorithms import failed: {e}")
        return False
    
    # Test kernels
    try:
        from qiskit_machine_learning.kernels import FidelityQuantumKernel
        print("✓ Quantum kernels imported successfully")
    except Exception as e:
        print(f"❌ Quantum kernels import failed: {e}")
        return False
    
    # Test primitives
    try:
        from qiskit.primitives import Sampler, Estimator
        print("✓ Primitives imported successfully")
    except Exception as e:
        print(f"❌ Primitives import failed: {e}")
        return False
    
    # Test optimizers
    try:
        from qiskit_algorithms.optimizers import COBYLA
        print("✓ Optimizers imported successfully")
    except Exception as e:
        print(f"❌ Optimizers import failed: {e}")
        return False
    
    return True

def test_basic_functionality():
    """Test basic Qiskit functionality"""
    print("\nTesting basic functionality...")
    
    try:
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import ZZFeatureMap
        from qiskit_aer import AerSimulator
        
        # Create a simple circuit
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()
        print("✓ Basic circuit creation successful")
        
        # Create feature map
        feature_map = ZZFeatureMap(2, reps=1)
        print("✓ Feature map creation successful")
        
        # Create quantum instance (Qiskit 1.x style)
        quantum_instance = AerSimulator()
        print("✓ Quantum instance creation successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        traceback.print_exc()
        return False

def test_quantum_kernel():
    """Test quantum kernel creation"""
    print("\nTesting quantum kernel...")
    
    try:
        from qiskit.circuit.library import ZZFeatureMap
        from qiskit_machine_learning.kernels import FidelityQuantumKernel
        from qiskit_aer import AerSimulator
        
        feature_map = ZZFeatureMap(2, reps=1)
        # Use AerSimulator for Qiskit 1.x compatibility
        quantum_instance = AerSimulator()
        
        # Use deprecated Sampler for compatibility with ComputeUncompute
        from qiskit.primitives import Sampler
        sampler = Sampler()
        from qiskit_algorithms.state_fidelities import ComputeUncompute
        fidelity = ComputeUncompute(sampler)
        kernel = FidelityQuantumKernel(feature_map=feature_map, fidelity=fidelity)
        print("✓ Quantum kernel creation successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Quantum kernel test failed: {e}")
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("QISKIT COMPATIBILITY TEST")
    print("=" * 60)
    
    # Test imports
    imports_ok = test_imports()
    
    if imports_ok:
        # Test basic functionality
        basic_ok = test_basic_functionality()
        
        # Test quantum kernel
        kernel_ok = test_quantum_kernel()
        
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print(f"Imports: {'✓ PASS' if imports_ok else '❌ FAIL'}")
        print(f"Basic functionality: {'✓ PASS' if basic_ok else '❌ FAIL'}")
        print(f"Quantum kernel: {'✓ PASS' if kernel_ok else '❌ FAIL'}")
        
        if imports_ok and basic_ok and kernel_ok:
            print("\n🎉 All tests passed! Qiskit is working correctly.")
        else:
            print("\n⚠ Some tests failed. Check the error messages above.")
    else:
        print("\n❌ Import tests failed. Cannot proceed with functionality tests.")

if __name__ == "__main__":
    main()
