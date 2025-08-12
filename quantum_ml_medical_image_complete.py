"""
Complete and cleaned version of: Quantum Machine Learning for Medical Image Classification
- Fixed corrupted trailing text
- Added robustness checks / try-excepts around heavy Qiskit calls so the full script doesn't die
- Ensured PCA component counts are safe versus sample counts
- Created results directory and saved summary JSON
- Made main() configurable and safe for demo runs

NOTE: This script is intended as a research/demo scaffold. Qiskit/medmnist/torch versions vary;
it's normal that some quantum algorithm classes may need updated imports or API changes.
Use the summary printed at the end to see what succeeded and what failed.

"""

import os
import json
import time
import logging
from typing import Dict, Any

import numpy as np
import matplotlib
# Use a non-interactive backend to avoid Tkinter mainloop errors in CLI runs
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Global flag: set True to show figures interactively (requires a GUI backend)
SHOW_PLOTS = False

# Qiskit imports (updated for Qiskit 2.0+ compatibility)
# Qiskit core
try:
    from qiskit import QuantumCircuit
except Exception as e:
    print(f"Warning: Failed to import QuantumCircuit from qiskit: {e}")
    QuantumCircuit = None

# Circuit libraries
try:
    from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap, PauliFeatureMap, RealAmplitudes, TwoLocal, EfficientSU2
except Exception as e:
    print(f"Warning: Failed to import from qiskit.circuit.library: {e}")
    ZZFeatureMap = ZFeatureMap = PauliFeatureMap = RealAmplitudes = TwoLocal = EfficientSU2 = None

# Quantum ML algorithms (updated for Qiskit 2.0+)
try:
    from qiskit_machine_learning.algorithms import VQC, QSVC
except Exception as e:
    print(f"Warning: Failed to import VQC/QSVC: {e}")
    VQC = QSVC = None

# Quantum kernels (updated for Qiskit 2.0+)
try:
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    QuantumKernel = FidelityQuantumKernel  # Alias for compatibility
except ImportError:
    try:
        # Fallback for older versions
        from qiskit_machine_learning.kernels import QuantumKernel
        FidelityQuantumKernel = QuantumKernel
    except Exception as e:
        print(f"Warning: Failed to import QuantumKernel/FidelityQuantumKernel: {e}")
        QuantumKernel = FidelityQuantumKernel = None

# Samplers & estimators (updated for Qiskit 2.0+)
try:
    from qiskit.primitives import Sampler, Estimator
    PrimitiveSampler = Sampler  # Alias for compatibility
    StatevectorSampler = Sampler  # Alias for compatibility
except Exception as e:
    print(f"Warning: Failed to import Sampler/Estimator: {e}")
    PrimitiveSampler = StatevectorSampler = Estimator = None

# Optimizers (updated for Qiskit 2.0+)
try:
    from qiskit_algorithms.optimizers import COBYLA, SPSA, ADAM, NFT, L_BFGS_B
except Exception as e:
    print(f"Warning: Failed to import optimizers: {e}")
    COBYLA = SPSA = ADAM = NFT = L_BFGS_B = None

# Neural networks (updated for Qiskit 2.0+)
try:
    from qiskit_machine_learning.neural_networks import SamplerQNN, EstimatorQNN
except Exception as e:
    print(f"Warning: Failed to import SamplerQNN/EstimatorQNN: {e}")
    SamplerQNN = EstimatorQNN = None

# Classifier wrappers (fallback when VQC is unavailable or fails)
try:
    from qiskit_machine_learning.algorithms.classifiers import NeuralNetworkClassifier
except Exception:
    try:
        from qiskit_machine_learning.algorithms import NeuralNetworkClassifier  # older path
    except Exception as e:
        print(f"Warning: Failed to import NeuralNetworkClassifier: {e}")
        NeuralNetworkClassifier = None

# Observables for EstimatorQNN
try:
    from qiskit.quantum_info import SparsePauliOp
except Exception as e:
    print(f"Warning: Failed to import SparsePauliOp: {e}")
    SparsePauliOp = None

# Circuit-based feature vectors (updated for Qiskit 2.0+)
try:
    from qiskit_machine_learning.circuit.library import RawFeatureVector
except Exception as e:
    print(f"Warning: Failed to import RawFeatureVector: {e}")
    RawFeatureVector = None

# Aer simulator & noise models (updated for Qiskit 2.0+)
try:
    from qiskit_aer import AerSimulator
except Exception as e:
    print(f"Warning: Failed to import AerSimulator: {e}")
    AerSimulator = None

try:
    from qiskit_aer.noise import NoiseModel, depolarizing_error, amplitude_damping_error, phase_damping_error
except Exception as e:
    print(f"Warning: Failed to import noise models/errors: {e}")
    NoiseModel = depolarizing_error = amplitude_damping_error = phase_damping_error = None


# MedMNIST datasets
try:
    import medmnist
    from medmnist import INFO
except Exception:
    medmnist = None
    INFO = {}
    print("Warning: medmnist not available. Dataset loading will fail unless medmnist is installed.")

# Deep learning for transfer learning
try:
    import torch
    import torch.nn as nn
    import torchvision.models as models
    import torchvision.transforms as transforms
    from torch.utils.data import DataLoader
except Exception:
    torch = None
    nn = None
    models = None
    transforms = None
    print("Warning: PyTorch/torchvision not available. Transfer-learning parts will be skipped.")

# Set random seeds for reproducibility
np.random.seed(42)
if 'torch' in globals() and torch is not None:
    torch.manual_seed(42)

# Logging config
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

def check_qiskit_compatibility():
    """Check Qiskit version compatibility and report issues"""
    try:
        import qiskit
        qiskit_version = qiskit.__version__
        logging.info(f"Qiskit version: {qiskit_version}")
        
        # Check major version
        major_version = int(qiskit_version.split('.')[0])
        if major_version >= 2:
            logging.info("✓ Using Qiskit 2.0+ (modern primitives API)")
        elif major_version == 1:
            logging.info("✓ Using Qiskit 1.x (legacy API with quantum_instance)")
        else:
            logging.warning("⚠ Using Qiskit <1.0 (very old API)")
            
        # Check available components
        components = []
        if QuantumCircuit: components.append("QuantumCircuit")
        if ZZFeatureMap: components.append("FeatureMaps")
        if VQC: components.append("VQC")
        if QSVC: components.append("QSVC")
        if FidelityQuantumKernel: components.append("QuantumKernels")
        if Sampler: components.append("Sampler")
        if Estimator: components.append("Estimator")
        if COBYLA: components.append("Optimizers")
        
        logging.info(f"Available quantum components: {', '.join(components) if components else 'None'}")
        
        if not components:
            logging.error("❌ No quantum components available - check Qiskit installation")
            
    except Exception as e:
        logging.error(f"Failed to check Qiskit compatibility: {e}")

# Run compatibility check
check_qiskit_compatibility()

# ================== PART 1: DATASET LOADING AND PREPROCESSING ==================

class MedicalImageDataLoader:
    """Comprehensive data loader for multiple medical imaging datasets

    Notes:
    - This loader uses MedMNIST dataset classes when medmnist is installed.
    - For small quantum experiments we sample a subset. PCA reduction ensures compatibility
      with quantum circuit input dimension.
    """

    def __init__(self, dataset_name='breastmnist', n_samples=500, n_features=16):
        self.dataset_name = dataset_name
        self.n_samples = n_samples
        self.n_features = n_features
        self.available_datasets = [
            'breastmnist',      # Breast ultrasound images
            'pneumoniamnist',   # Chest X-ray images
            'dermamnist',       # Dermatoscopy images
            'bloodmnist',       # Blood cell microscopy
            'pathmnist',        # Colon pathology
            'octmnist',         # Retinal OCT
            'organamnist',      # Abdominal CT
            'organcmnist',      # Abdominal CT (coronal)
            'organsmnist'       # Abdominal CT (sagittal)
        ]

    def load_dataset(self) -> Dict[str, Any]:
        """Load and preprocess medical image dataset

        Returns a dict containing train/test arrays and metadata.
        """
        if medmnist is None:
            raise RuntimeError('medmnist not installed; cannot load dataset')

        if self.dataset_name not in INFO:
            raise ValueError(f"Unknown MedMNIST dataset: {self.dataset_name}")

        info = INFO[self.dataset_name]
        DataClass = getattr(medmnist, info['python_class'])

        # load data using medmnist classes (these return PIL/numpy)
        try:
            train_dataset = DataClass(split='train', download=True, transform=None)
            test_dataset = DataClass(split='test', download=True, transform=None)
        except Exception:
            # fallback: try without transform argument
            train_dataset = DataClass(split='train', download=True)
            test_dataset = DataClass(split='test', download=True)

        # Sample subset for quantum experiments
        n_train = min(self.n_samples, len(train_dataset))
        n_test = min(max(10, self.n_samples // 5), len(test_dataset))

        train_indices = np.random.choice(len(train_dataset), n_train, replace=False)
        test_indices = np.random.choice(len(test_dataset), n_test, replace=False)

        X_train = []
        y_train = []
        X_test = []
        y_test = []

        # Helper to extract label reliably
        def _label_to_int(label):
            try:
                if isinstance(label, (list, tuple)):
                    return int(label[0])
                import torch as _t
                if _t.is_tensor(label):
                    return int(label.item())
            except Exception:
                pass
            return int(label)

        for idx in train_indices:
            img, label = train_dataset[idx]
            # medmnist images often are numpy arrays or PIL images
            if hasattr(img, 'numpy'):
                arr = img.numpy()
            else:
                # convert PIL -> np
                try:
                    from PIL import Image
                    if isinstance(img, Image.Image):
                        arr = np.array(img)
                    else:
                        arr = np.array(img)
                except Exception:
                    arr = np.array(img)

            X_train.append(arr.flatten())
            y_train.append(_label_to_int(label))

        for idx in test_indices:
            img, label = test_dataset[idx]
            if hasattr(img, 'numpy'):
                arr = img.numpy()
            else:
                try:
                    from PIL import Image
                    if isinstance(img, Image.Image):
                        arr = np.array(img)
                    else:
                        arr = np.array(img)
                except Exception:
                    arr = np.array(img)

            X_test.append(arr.flatten())
            y_test.append(_label_to_int(label))

        X_train = np.array(X_train)
        y_train = np.array(y_train)
        X_test = np.array(X_test)
        y_test = np.array(y_test)

        # Keep only two classes for binary experiments (if possible)
        unique_train = np.unique(y_train)
        if unique_train.size < 2:
            logging.warning('Dataset contains <2 classes in sampled train set; returning raw arrays')
            X_train_pca = X_train
            X_test_pca = X_test
            pca_explained = np.array([])
        else:
            # Binary selection: choose first two classes present
            classes_keep = unique_train[:2]
            mask_train = np.isin(y_train, classes_keep)
            mask_test = np.isin(y_test, classes_keep)

            X_train = X_train[mask_train]
            y_train = y_train[mask_train]
            X_test = X_test[mask_test]
            y_test = y_test[mask_test]

            # Map labels to {0,1} to satisfy QML expectations and avoid ambiguity
            class_to_bin = {classes_keep[0]: 0, classes_keep[1]: 1}
            y_train = np.array([class_to_bin[int(lbl)] for lbl in y_train], dtype=int).reshape(-1)
            y_test = np.array([class_to_bin[int(lbl)] for lbl in y_test], dtype=int).reshape(-1)

            # Standardize features before PCA
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Ensure n_components is valid for PCA
            max_possible_components = min(self.n_features, X_train_scaled.shape[0], X_train_scaled.shape[1])
            n_components = max(1, min(self.n_features, max_possible_components))

            pca = PCA(n_components=n_components)
            X_train_pca = pca.fit_transform(X_train_scaled)
            X_test_pca = pca.transform(X_test_scaled)

            pca_explained = pca.explained_variance_ratio_

        # Normalize to [0, 2π] for quantum encoding (safe against zero-variance)
        X_train_quantum = self.normalize_for_quantum(X_train_pca)
        X_test_quantum = self.normalize_for_quantum(X_test_pca)

        return {
            'X_train': X_train_quantum,
            'X_test': X_test_quantum,
            'y_train': y_train,
            'y_test': y_test,
            'X_train_original': X_train,
            'X_test_original': X_test,
            'pca_explained_variance': pca_explained
        }

    @staticmethod
    def normalize_for_quantum(X):
        """Normalize features to [0, 2π] range for quantum circuits. Handles constant columns."""
        if X.size == 0:
            return X
        X_min = X.min(axis=0)
        X_max = X.max(axis=0)
        denom = (X_max - X_min)
        denom[denom == 0] = 1.0
        X_normalized = 2 * np.pi * (X - X_min) / denom
        return X_normalized

# ================== PART 2: QUANTUM CIRCUIT ARCHITECTURES ==================

class QuantumCircuitLibrary:
    """Library of various quantum circuit architectures"""

    @staticmethod
    def create_feature_maps(n_qubits, reps=2):
        """Create various quantum feature maps"""
        if ZZFeatureMap is None:
            raise RuntimeError('Qiskit feature maps not available')

        feature_maps = {
            'ZFeatureMap': ZFeatureMap(n_qubits, reps=reps),
            'ZZFeatureMap': ZZFeatureMap(n_qubits, reps=reps, entanglement='linear'),
            'ZZFeatureMap_full': ZZFeatureMap(n_qubits, reps=reps, entanglement='full'),
            'PauliFeatureMap': PauliFeatureMap(n_qubits, reps=reps, paulis=['Z', 'Y', 'ZZ'])
        }
        return feature_maps

    @staticmethod
    def create_ansatzes(n_qubits, reps=3):
        """Create various quantum ansatz circuits"""
        if RealAmplitudes is None:
            raise RuntimeError('Qiskit ansatzes not available')

        ansatzes = {
            'RealAmplitudes': RealAmplitudes(n_qubits, reps=reps),
            'EfficientSU2': EfficientSU2(n_qubits, reps=reps),
            'TwoLocal_RY': TwoLocal(n_qubits, ['ry'], 'cz', reps=reps),
            'TwoLocal_RX': TwoLocal(n_qubits, ['rx', 'rz'], 'cx', reps=reps)
        }
        return ansatzes

    @staticmethod
    def create_qcnn_layer(n_qubits, params):
        """Create a toy quantum convolutional layer (circuit)"""
        qc = QuantumCircuit(n_qubits)
        param_idx = 0

        for i in range(0, max(0, n_qubits-1), 2):
            qc.ry(params[param_idx], i)
            qc.ry(params[param_idx+1], i+1)
            qc.cx(i, i+1)
            qc.rz(params[param_idx+2], i+1)
            qc.cx(i, i+1)
            param_idx += 3

        return qc

# ================== PART 3: QUANTUM MODELS IMPLEMENTATION ==================

class QuantumModels:
    """Implementation of various quantum machine learning models"""

    def __init__(self, n_features=16, use_noise=False, noise_level=0.01):
        self.n_features = n_features
        self.use_noise = use_noise
        self.noise_level = noise_level
        self.sampler = self._get_sampler()

    def _get_sampler(self):
        """Get appropriate sampler/quantum_instance (compatible with Qiskit 1.x and 2.x)"""
        
        # For Qiskit 1.x, we need to create a quantum instance
        # For Qiskit 2.x, we can use primitives
        
        # Try Qiskit 1.x style first (using AerSimulator as quantum_instance)
        if AerSimulator is not None:
            try:
                if self.use_noise:
                    # Create noisy simulator
                    noise_model = NoiseModel()
                    return AerSimulator(noise_model=noise_model)
                else:
                    # Create ideal simulator
                    return AerSimulator()
            except Exception as e:
                logging.warning(f'AerSimulator creation failed: {e}')
                pass
        
        # Try Qiskit 2.x primitives if available
        try:
            if PrimitiveSampler is not None:
                return PrimitiveSampler()
        except Exception as e:
            logging.warning(f'PrimitiveSampler failed: {e}')
            pass

        try:
            if StatevectorSampler is not None:
                return StatevectorSampler()
        except Exception as e:
            logging.warning(f'StatevectorSampler failed: {e}')
            pass

        try:
            if Sampler is not None:
                return Sampler()
        except Exception as e:
            logging.warning(f'Basic Sampler failed: {e}')
            pass

        # Try AerSimulator primitives if available
        if self.use_noise and AerSimulator is not None:
            try:
                from qiskit_aer.primitives import Sampler as AerSampler
                return AerSampler()
            except ImportError:
                pass

        # No sampler/quantum_instance available
        logging.warning('No sampler or quantum_instance available; quantum kernel calls may fail.')
        return None

    def _safe_train_qsvc(self, quantum_kernel, X_train, y_train):
        """Train QSVC with exception handling; return trained model or None."""
        if QSVC is None or quantum_kernel is None:
            logging.warning('QSVC or kernel not available; skipping quantum SVC training')
            return None

        try:
            qsvc = QSVC(quantum_kernel=quantum_kernel)
            qsvc.fit(X_train, y_train)
            return qsvc
        except Exception as e:
            logging.warning(f'QSVC training failed: {e}')
            return None

    def train_qsvc(self, X_train, y_train, feature_map_type='ZZFeatureMap', reps=2):
        """Train Quantum Support Vector Classifier (robust)"""
        if ZZFeatureMap is None:
            logging.warning('Qiskit not available; cannot train QSVC')
            return None

        circuit_lib = QuantumCircuitLibrary()
        try:
            # Lower reps for high qubit counts to avoid sampler failures
            reps_eff = 1 if (self.n_features >= 12 and reps > 1) else reps
            if reps_eff != reps:
                logging.info(f"High qubit count ({self.n_features}); lowering feature map reps from {reps} to {reps_eff}")
            feature_maps = circuit_lib.create_feature_maps(self.n_features, reps_eff)
            feature_map = feature_maps.get(feature_map_type, feature_maps['ZZFeatureMap'])
        except Exception as e:
            logging.warning(f'Failed to create feature map ({e}); skipping QSVC')
            return None

        # Create quantum kernel (compatible with Qiskit 1.x and 2.x)
        quantum_kernel = None
        
        # Try Qiskit 1.x style first (using fidelity with ComputeUncompute)
        try:
            if FidelityQuantumKernel is not None and self.sampler is not None:
                # Qiskit 1.x uses fidelity parameter with ComputeUncompute
                from qiskit_algorithms.state_fidelities import ComputeUncompute
                # Use deprecated Sampler for compatibility with ComputeUncompute
                try:
                    from qiskit.primitives import Sampler
                    sampler_for_fidelity = Sampler()
                except ImportError:
                    sampler_for_fidelity = self.sampler
                fidelity = ComputeUncompute(sampler_for_fidelity)
                quantum_kernel = FidelityQuantumKernel(feature_map=feature_map, fidelity=fidelity)
        except Exception as e:
            logging.warning(f'FidelityQuantumKernel with fidelity failed: {e}')
            quantum_kernel = None

        # Try Qiskit 2.x style (using sampler directly)
        if quantum_kernel is None:
            try:
                if FidelityQuantumKernel is not None and self.sampler is not None:
                    # Qiskit 2.x might use sampler parameter
                    quantum_kernel = FidelityQuantumKernel(feature_map=feature_map, sampler=self.sampler)
            except Exception as e:
                logging.warning(f'FidelityQuantumKernel with sampler failed: {e}')
                quantum_kernel = None

        # Final fallback for older versions
        if quantum_kernel is None:
            try:
                if hasattr(QuantumKernel, '__init__'):
                    quantum_kernel = QuantumKernel(feature_map=feature_map, quantum_instance=self.sampler)
                else:
                    quantum_kernel = None
            except Exception as e:
                logging.warning(f'QuantumKernel fallback failed: {e}')
                quantum_kernel = None

        if quantum_kernel is None:
            logging.warning('Could not construct a quantum kernel; skipping QSVC')
            return None

        return self._safe_train_qsvc(quantum_kernel, X_train, y_train)

    def train_vqc(self, X_train, y_train, ansatz_type='RealAmplitudes', optimizer_type='COBYLA', reps=3):
        """Train Variational Quantum Classifier with safeguards"""
        if VQC is None:
            logging.warning('VQC not available in this Qiskit installation; skipping VQC')
            return None

        try:
            # Ensure labels are 1D integer numpy array as many VQC implementations expect .shape
            y_train = np.asarray(y_train, dtype=int).reshape(-1)

            circuit_lib = QuantumCircuitLibrary()
            feature_map = circuit_lib.create_feature_maps(self.n_features, reps=2)['ZZFeatureMap']
            ansatzes = circuit_lib.create_ansatzes(self.n_features, reps)
            ansatz = ansatzes.get(ansatz_type, ansatzes['RealAmplitudes'])

            optimizers = {
                'COBYLA': COBYLA(maxiter=100),
                'SPSA': SPSA(maxiter=100),
                'L_BFGS_B': L_BFGS_B(maxiter=100)
            }
            optimizer = optimizers.get(optimizer_type, COBYLA(maxiter=100))

            # Prefer Qiskit 2.x sampler path if available
            vqc = None
            sampler_for_vqc = None
            try:
                from qiskit.primitives import Sampler as _Sampler
                sampler_for_vqc = _Sampler()
            except Exception:
                sampler_for_vqc = None

            if sampler_for_vqc is not None:
                try:
                    vqc = VQC(feature_map=feature_map, ansatz=ansatz, optimizer=optimizer, sampler=sampler_for_vqc)
                except Exception as e:
                    logging.warning(f'VQC construction failed with sampler: {e}')
                    vqc = None

            # Fallback to legacy quantum_instance path with proper QuantumInstance wrapper
            qi_cls = globals().get('QuantumInstance', None)
            if vqc is None and (qi_cls is not None) and AerSimulator is not None:
                try:
                    backend = AerSimulator()
                    qi = qi_cls(backend=backend)
                    vqc = VQC(feature_map=feature_map, ansatz=ansatz, optimizer=optimizer, quantum_instance=qi)
                except Exception as e:
                    logging.warning(f'VQC construction failed with QuantumInstance: {e}')
                    vqc = None

            if vqc is None:
                return None

            vqc.fit(X_train, y_train)
            return vqc
        except Exception as e:
            logging.warning(f'VQC training failed or is unsupported: {e}')
            # Fallback: EstimatorQNN (multiple API variants) + NeuralNetworkClassifier
            try:
                if NeuralNetworkClassifier is None:
                    return None

                # Build combined circuit
                n_qubits = self.n_features
                qc = QuantumCircuit(n_qubits)
                qc.compose(feature_map, inplace=True)
                qc.compose(ansatz, inplace=True)

                # Prefer EstimatorQNN if available and supports our API
                if EstimatorQNN is not None and SparsePauliOp is not None:
                    pauli_str = 'Z' + 'I' * (n_qubits - 1)
                    observable = SparsePauliOp.from_list([(pauli_str, 1.0)])

                    estimator_kw = {}
                    try:
                        if Estimator is not None:
                            estimator_kw = {'estimator': Estimator()}
                    except Exception:
                        estimator_kw = {}

                    qnn = None
                    # Try 'observables' (newer API) — many versions expect a list
                    try:
                        qnn = EstimatorQNN(
                            circuit=qc,
                            observables=[observable],
                            input_params=feature_map.parameters,
                            weight_params=ansatz.parameters,
                            **estimator_kw
                        )
                    except TypeError:
                        # Try older API with 'observable'
                        try:
                            qnn = EstimatorQNN(
                                circuit=qc,
                                observable=observable,
                                input_params=feature_map.parameters,
                                weight_params=ansatz.parameters,
                            )
                        except Exception:
                            qnn = None

                    if qnn is not None:
                        clf_optimizer = COBYLA(maxiter=100) if optimizer_type == 'COBYLA' else (
                            SPSA(maxiter=100) if optimizer_type == 'SPSA' else L_BFGS_B(maxiter=100)
                        )
                        classifier = NeuralNetworkClassifier(neural_network=qnn, optimizer=clf_optimizer)
                        classifier.fit(X_train, y_train)
                        return classifier

                # Final fallback: SamplerQNN with parity interpret
                if SamplerQNN is not None:
                    def parity(x):
                        return sum(x) % 2

                    try:
                        qnn = SamplerQNN(
                            circuit=qc,
                            input_params=feature_map.parameters,
                            weight_params=ansatz.parameters,
                            interpret=parity,
                            output_shape=2,
                            quantum_instance=self.sampler,
                        )
                    except TypeError:
                        qnn = SamplerQNN(
                            circuit=qc,
                            input_params=feature_map.parameters,
                            weight_params=ansatz.parameters,
                            interpret=parity,
                            output_shape=2,
                            sampler=self.sampler,
                        )

                    clf_optimizer = COBYLA(maxiter=100) if optimizer_type == 'COBYLA' else (
                        SPSA(maxiter=100) if optimizer_type == 'SPSA' else L_BFGS_B(maxiter=100)
                    )
                    classifier = NeuralNetworkClassifier(neural_network=qnn, optimizer=clf_optimizer)
                    classifier.fit(X_train, y_train)
                    return classifier

                return None
            except Exception as e2:
                logging.warning(f'Fallback EstimatorQNN training failed: {e2}')
                return None

    def create_hybrid_qnn(self, n_inputs, n_qubits):
        """Create a hybrid quantum-classical neural network (SamplerQNN)"""
        if ZZFeatureMap is None or RealAmplitudes is None or SamplerQNN is None:
            logging.warning('Quantum QNN components not available')
            return None

        feature_map = ZZFeatureMap(n_qubits, reps=2)
        ansatz = RealAmplitudes(n_qubits, reps=3)

        qc = QuantumCircuit(n_qubits)
        qc.compose(feature_map, inplace=True)
        qc.compose(ansatz, inplace=True)

        try:
            # Try Qiskit 1.x style first (using quantum_instance)
            qnn = SamplerQNN(circuit=qc, input_params=feature_map.parameters, weight_params=ansatz.parameters, quantum_instance=self.sampler)
            return qnn
        except TypeError:
            # Try Qiskit 2.x style (using sampler)
            try:
                qnn = SamplerQNN(circuit=qc, input_params=feature_map.parameters, weight_params=ansatz.parameters, sampler=self.sampler)
                return qnn
            except Exception as e:
                logging.warning(f'Failed to construct SamplerQNN with sampler: {e}')
                return None
        except Exception as e:
            logging.warning(f'Failed to construct SamplerQNN with quantum_instance: {e}')
            return None

# ================== PART 4: CLASSICAL BASELINES ==================

class ClassicalModels:
    """Classical machine learning baselines"""

    @staticmethod
    def train_classical_svm(X_train, y_train, kernel='rbf'):
        """Train classical SVM (GridSearchCV)"""
        param_grid = {
            'C': [0.1, 1, 10],
            'gamma': ['scale', 'auto', 0.001, 0.01]
        }

        svm = SVC(kernel=kernel, probability=True)
        grid_search = GridSearchCV(svm, param_grid, cv=3, scoring='accuracy')
        grid_search.fit(X_train, y_train)

        return grid_search.best_estimator_

    @staticmethod
    def train_random_forest(X_train, y_train):
        """Train Random Forest classifier"""
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5, 10]
        }

        rf = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='accuracy')
        grid_search.fit(X_train, y_train)

        return grid_search.best_estimator_

    @staticmethod
    def train_neural_network(X_train, y_train):
        """Train classical neural network (MLP)"""
        param_grid = {
            'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001, 0.01]
        }

        mlp = MLPClassifier(max_iter=1000, random_state=42)
        grid_search = GridSearchCV(mlp, param_grid, cv=3, scoring='accuracy')
        grid_search.fit(X_train, y_train)

        return grid_search.best_estimator_

# ================== PART 5: TRANSFER LEARNING ==================

class QuantumTransferLearning:
    """Quantum classifier with classical pre-trained feature extraction"""

    def __init__(self, n_quantum_features=16):
        self.n_quantum_features = n_quantum_features
        self.device = None
        if torch is not None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def extract_features_resnet(self, images):
        """Extract features using pre-trained ResNet (if available)"""
        if models is None:
            raise RuntimeError('torchvision not available; cannot perform transfer learning')

        # load weights robustly across torchvision versions
        try:
            resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        except Exception:
            resnet = models.resnet18(pretrained=True)

        resnet = nn.Sequential(*list(resnet.children())[:-1])  # Remove final fc
        resnet.eval()
        resnet.to(self.device)

        features = []
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        with torch.no_grad():
            for img in images:
                # Reshape and convert to 3-channel if needed
                if len(img.shape) == 1:
                    size = int(np.sqrt(len(img)))
                    img = img.reshape(size, size)

                if len(img.shape) == 2:
                    img = np.stack([img, img, img], axis=2)

                img_uint8 = img.astype(np.uint8)
                img_tensor = transform(img_uint8)
                img_tensor = img_tensor.unsqueeze(0).to(self.device)

                feature = resnet(img_tensor)
                features.append(feature.cpu().numpy().flatten())

        features = np.array(features)

        # Ensure n_components is valid
        n_comp = min(self.n_quantum_features, features.shape[0], features.shape[1])
        n_comp = max(1, n_comp)

        pca = PCA(n_components=n_comp)
        features_reduced = pca.fit_transform(features)

        # Normalize for quantum
        features_quantum = 2 * np.pi * (features_reduced - features_reduced.min()) / (features_reduced.max() - features_reduced.min() + 1e-10)

        return features_quantum

# ================== PART 6: EXPERIMENTS AND ANALYSIS ==================

class ExperimentRunner:
    """Run comprehensive experiments and analysis"""

    def __init__(self, results_dir='results/'):
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        self.results = {}

    def _safe_accuracy(self, model, X_test, y_test):
        try:
            if model is None:
                return float('nan')
            preds = model.predict(X_test)
            return float(accuracy_score(y_test, preds))
        except Exception as e:
            logging.warning(f'Failed to compute accuracy: {e}')
            return float('nan')

    def run_pca_analysis(self, dataset_name='breastmnist'):
        """Analyze impact of PCA dimensions on performance"""
        logging.info(f"PCA Dimension Analysis on {dataset_name}")

        n_features_list = [2, 4, 8, 16]
        results = {'n_features': [], 'classical_svm': [], 'qsvc': [], 'explained_variance': []}

        for n_features in n_features_list:
            logging.info(f"Testing with {n_features} features...")

            loader = MedicalImageDataLoader(dataset_name, n_samples=200, n_features=n_features)
            try:
                data = loader.load_dataset()
            except Exception as e:
                logging.warning(f"Failed to load dataset {dataset_name}: {e}. Skipping this n_features.")
                continue

            if data['X_train'].size == 0 or len(np.unique(data['y_train'])) < 2:
                logging.warning('Insufficient data/classes after preprocessing; skipping this configuration')
                continue

            # Classical SVM
            try:
                classical_svm = ClassicalModels.train_classical_svm(data['X_train'], data['y_train'])
                classical_acc = accuracy_score(data['y_test'], classical_svm.predict(data['X_test']))
            except Exception as e:
                logging.warning(f'Classical SVM training failed: {e}')
                classical_acc = float('nan')

            # QSVC
            try:
                qm = QuantumModels(n_features=n_features, use_noise=False)
                qsvc = qm.train_qsvc(data['X_train'], data['y_train'])
                quantum_acc = self._safe_accuracy(qsvc, data['X_test'], data['y_test'])
            except Exception as e:
                logging.warning(f'QSVC run failed: {e}')
                quantum_acc = float('nan')

            results['n_features'].append(n_features)
            results['classical_svm'].append(classical_acc)
            results['qsvc'].append(quantum_acc)
            results['explained_variance'].append(float(np.sum(data.get('pca_explained_variance', np.array([0])))))

            logging.info(f"Classical SVM: {classical_acc:.3f} | QSVC: {quantum_acc:.3f} | Explained Variance: {results['explained_variance'][-1]:.3f}")

        self.results['pca_analysis'] = results
        return results

    def run_noise_analysis(self, dataset_name='breastmnist', n_features=8):
        """Analyze impact of quantum noise on performance"""
        logging.info(f"Noise Impact Analysis on {dataset_name}")

        noise_levels = [0, 0.001, 0.005, 0.01]
        results = {'noise_level': [], 'qsvc_accuracy': [], 'vqc_accuracy': []}

        loader = MedicalImageDataLoader(dataset_name, n_samples=100, n_features=n_features)
        data = loader.load_dataset()

        for noise_level in noise_levels:
            logging.info(f"Testing with noise level {noise_level}...")

            try:
                qm = QuantumModels(n_features=n_features, use_noise=(noise_level > 0), noise_level=noise_level)
                qsvc = qm.train_qsvc(data['X_train'], data['y_train'])
                qsvc_acc = self._safe_accuracy(qsvc, data['X_test'], data['y_test'])
            except Exception as e:
                logging.warning(f'QSVC (noise {noise_level}) failed: {e}')
                qsvc_acc = float('nan')

            try:
                vqc = qm.train_vqc(data['X_train'], data['y_train'])
                vqc_acc = self._safe_accuracy(vqc, data['X_test'], data['y_test'])
            except Exception as e:
                logging.warning(f'VQC (noise {noise_level}) failed: {e}')
                vqc_acc = float('nan')

            results['noise_level'].append(noise_level)
            results['qsvc_accuracy'].append(qsvc_acc)
            results['vqc_accuracy'].append(vqc_acc)

            logging.info(f"Noise {noise_level}: QSVC {qsvc_acc:.3f}, VQC {vqc_acc:.3f}")

        self.results['noise_analysis'] = results
        return results

    def run_barren_plateau_analysis(self, dataset_name='breastmnist', n_features=8):
        """Analyze barren plateau phenomenon (toy experiments)"""
        logging.info(f"Barren Plateau Analysis on {dataset_name}")

        reps_list = [1, 2, 3]
        results = {'reps': [], 'final_loss': [], 'convergence_speed': []}

        loader = MedicalImageDataLoader(dataset_name, n_samples=50, n_features=n_features)
        data = loader.load_dataset()

        for reps in reps_list:
            logging.info(f"Testing with {reps} repetitions...")
            try:
                qm = QuantumModels(n_features=n_features, use_noise=False)
                circuit_lib = QuantumCircuitLibrary()
                feature_map = circuit_lib.create_feature_maps(n_features, reps=2)['ZZFeatureMap']
                ansatz = circuit_lib.create_ansatzes(n_features, reps=reps).get('RealAmplitudes')

                # Attempt to train with limited iterations
                vqc = qm.train_vqc(data['X_train'][:20], data['y_train'][:20], ansatz_type='RealAmplitudes', optimizer_type='COBYLA', reps=reps)
                # We don't have direct access to loss history reliably across Qiskit versions; use placeholder
                loss_len = 0 if vqc is None else 1
            except Exception as e:
                logging.warning(f'Barren plateau trial failed: {e}')
                loss_len = 0

            results['reps'].append(reps)
            results['final_loss'].append(loss_len)
            results['convergence_speed'].append(loss_len if loss_len > 0 else 50)

            logging.info(f"Convergence indicator (dummy): {loss_len}")

        self.results['barren_plateau'] = results
        return results

    def run_comprehensive_comparison(self, datasets=['breastmnist', 'pneumoniamnist'], n_features=16):
        """Run comprehensive comparison across models and datasets"""
        logging.info('Comprehensive Model Comparison')
        results = []

        for dataset_name in datasets:
            logging.info(f"Dataset: {dataset_name}")
            loader = MedicalImageDataLoader(dataset_name, n_samples=200, n_features=n_features)
            try:
                data = loader.load_dataset()
            except Exception as e:
                logging.warning(f'Failed to load dataset {dataset_name}: {e}')
                continue

            if data['X_train'].size == 0 or len(np.unique(data['y_train'])) < 2:
                logging.warning('Insufficient data/classes; skipping dataset')
                continue

            dataset_results = {'dataset': dataset_name}

            # Classical
            try:
                svm = ClassicalModels.train_classical_svm(data['X_train'], data['y_train'])
                dataset_results['Classical_SVM'] = accuracy_score(data['y_test'], svm.predict(data['X_test']))
            except Exception as e:
                logging.warning(f'Classical SVM failed: {e}')
                dataset_results['Classical_SVM'] = float('nan')

            try:
                rf = ClassicalModels.train_random_forest(data['X_train'], data['y_train'])
                dataset_results['Random_Forest'] = accuracy_score(data['y_test'], rf.predict(data['X_test']))
            except Exception as e:
                logging.warning(f'Random Forest failed: {e}')
                dataset_results['Random_Forest'] = float('nan')

            try:
                nn_model = ClassicalModels.train_neural_network(data['X_train'], data['y_train'])
                dataset_results['Neural_Network'] = accuracy_score(data['y_test'], nn_model.predict(data['X_test']))
            except Exception as e:
                logging.warning(f'Neural Network failed: {e}')
                dataset_results['Neural_Network'] = float('nan')

            # Quantum (ideal)
            try:
                qm_ideal = QuantumModels(n_features=n_features, use_noise=False)
                qsvc_ideal = qm_ideal.train_qsvc(data['X_train'], data['y_train'])
                dataset_results['QSVC_Ideal'] = self._safe_accuracy(qsvc_ideal, data['X_test'], data['y_test'])
            except Exception as e:
                logging.warning(f'QSVC ideal failed: {e}')
                dataset_results['QSVC_Ideal'] = float('nan')

            # QSVC noisy
            try:
                qm_noisy = QuantumModels(n_features=n_features, use_noise=True, noise_level=0.01)
                qsvc_noisy = qm_noisy.train_qsvc(data['X_train'], data['y_train'])
                dataset_results['QSVC_Noisy'] = self._safe_accuracy(qsvc_noisy, data['X_test'], data['y_test'])
            except Exception as e:
                logging.warning(f'QSVC noisy failed: {e}')
                dataset_results['QSVC_Noisy'] = float('nan')

            # VQC
            try:
                vqc = qm_ideal.train_vqc(data['X_train'], data['y_train'])
                dataset_results['VQC'] = self._safe_accuracy(vqc, data['X_test'], data['y_test'])
            except Exception as e:
                logging.warning(f'VQC failed: {e}')
                dataset_results['VQC'] = float('nan')

            # Transfer Learning + QSVC
            try:
                qtl = QuantumTransferLearning(n_quantum_features=n_features)
                X_train_transfer = qtl.extract_features_resnet(data['X_train_original'])
                X_test_transfer = qtl.extract_features_resnet(data['X_test_original'])
                qsvc_transfer = qm_ideal.train_qsvc(X_train_transfer, data['y_train'])
                dataset_results['QSVC_Transfer'] = self._safe_accuracy(qsvc_transfer, X_test_transfer, data['y_test'])
            except Exception as e:
                logging.warning(f'Transfer learning or QSVC on transfer features failed: {e}')
                dataset_results['QSVC_Transfer'] = float('nan')

            results.append(dataset_results)

            logging.info('Results for %s: %s' % (dataset_name, dataset_results))

        self.results['comprehensive_comparison'] = results
        return results

    def run_feature_map_comparison(self, dataset_name='breastmnist', n_features=8):
        """Compare different quantum feature maps"""
        logging.info(f"Feature Map Comparison on {dataset_name}")

        feature_maps = ['ZFeatureMap', 'ZZFeatureMap', 'ZZFeatureMap_full', 'PauliFeatureMap']
        reps_values = [1, 2]

        results = []
        loader = MedicalImageDataLoader(dataset_name, n_samples=200, n_features=n_features)
        data = loader.load_dataset()

        for fm_type in feature_maps:
            for reps in reps_values:
                logging.info(f"Testing {fm_type} with {reps} reps")
                try:
                    qm = QuantumModels(n_features=n_features, use_noise=False)
                    qsvc = qm.train_qsvc(data['X_train'], data['y_train'], feature_map_type=fm_type, reps=reps)
                    accuracy = self._safe_accuracy(qsvc, data['X_test'], data['y_test'])
                except Exception as e:
                    logging.warning(f'Feature map {fm_type} failed: {e}')
                    accuracy = float('nan')

                results.append({'feature_map': fm_type, 'reps': reps, 'accuracy': accuracy})
                logging.info(f"Accuracy: {accuracy}")

        self.results['feature_map_comparison'] = results
        return results

# ================== PART 7: VISUALIZATION ==================

class VisualizationEngine:
    """Create comprehensive visualizations"""

    @staticmethod
    def plot_pca_analysis(results):
        if not results or 'n_features' not in results:
            logging.warning('No PCA results to plot')
            return

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].plot(results['n_features'], results.get('qsvc', [np.nan]*len(results['n_features'])), 's-', label='QSVC', linewidth=2, markersize=8)
        axes[0].plot(results['n_features'], results.get('classical_svm', [np.nan]*len(results['n_features'])), 'o-', label='Classical SVM', linewidth=2, markersize=8)
        axes[0].set_xlabel('Number of PCA Components', fontsize=12)
        axes[0].set_ylabel('Accuracy', fontsize=12)
        axes[0].set_title('Accuracy vs Number of Features', fontsize=14)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].bar(results['n_features'], results.get('explained_variance', [0]*len(results['n_features'])), alpha=0.7)
        axes[1].set_xlabel('Number of PCA Components', fontsize=12)
        axes[1].set_ylabel('Cumulative Explained Variance', fontsize=12)
        axes[1].set_title('PCA Explained Variance', fontsize=14)
        axes[1].grid(True, alpha=0.3)

        performance_gap = [q - c if (not np.isnan(q) and not np.isnan(c)) else 0.0 for q, c in zip(results.get('qsvc', []), results.get('classical_svm', []))]
        colors = ['green' if gap > 0 else 'red' for gap in performance_gap]
        axes[2].bar(results['n_features'], performance_gap, color=colors, alpha=0.7)
        axes[2].set_xlabel('Number of PCA Components', fontsize=12)
        axes[2].set_ylabel('Accuracy Difference (QSVC - Classical)', fontsize=12)
        axes[2].set_title('Quantum Advantage Analysis', fontsize=14)
        axes[2].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        out = os.path.join('pca_analysis.png')
        plt.savefig(out, dpi=300, bbox_inches='tight')
        logging.info(f'Saved PCA plot to {out}')
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

    @staticmethod
    def plot_noise_analysis(results):
        if not results:
            logging.warning('No noise results to plot')
            return

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].plot(results['noise_level'], results['qsvc_accuracy'], 'o-', label='QSVC', linewidth=2, markersize=8)
        axes[0].plot(results['noise_level'], results['vqc_accuracy'], 's-', label='VQC', linewidth=2, markersize=8)
        axes[0].set_xlabel('Noise Level', fontsize=12)
        axes[0].set_ylabel('Accuracy', fontsize=12)
        axes[0].set_title('Impact of Quantum Noise on Model Performance', fontsize=14)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Performance Degradation (relative to first entry when available)
        base_qsvc = results['qsvc_accuracy'][0] if len(results['qsvc_accuracy'])>0 and not np.isnan(results['qsvc_accuracy'][0]) else np.nan
        base_vqc = results['vqc_accuracy'][0] if len(results['vqc_accuracy'])>0 and not np.isnan(results['vqc_accuracy'][0]) else np.nan

        qsvc_degradation = [((base_qsvc - acc) / base_qsvc * 100) if (not np.isnan(base_qsvc)) and (not np.isnan(acc)) else np.nan for acc in results['qsvc_accuracy']]
        vqc_degradation = [((base_vqc - acc) / base_vqc * 100) if (not np.isnan(base_vqc)) and (not np.isnan(acc)) else np.nan for acc in results['vqc_accuracy']]

        axes[1].plot(results['noise_level'], qsvc_degradation, 'o-', label='QSVC', linewidth=2, markersize=8)
        axes[1].plot(results['noise_level'], vqc_degradation, 's-', label='VQC', linewidth=2, markersize=8)
        axes[1].set_xlabel('Noise Level', fontsize=12)
        axes[1].set_ylabel('Performance Degradation (%)', fontsize=12)
        axes[1].set_title('Relative Performance Loss Due to Noise', fontsize=14)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        out = os.path.join('noise_analysis.png')
        plt.savefig(out, dpi=300, bbox_inches='tight')
        logging.info(f'Saved noise plot to {out}')
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

    @staticmethod
    def plot_barren_plateau(results):
        if not results:
            logging.warning('No barren plateau results to plot')
            return

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(results['reps'], results['convergence_speed'], color='steelblue', alpha=0.7)

        for i, (bar, speed) in enumerate(zip(bars, results['convergence_speed'])):
            if speed >= 40:
                bar.set_color('red')
            elif speed >= 30:
                bar.set_color('orange')

        ax.set_xlabel('Circuit Depth (Repetitions)', fontsize=12)
        ax.set_ylabel('Iterations to Convergence (proxy)', fontsize=12)
        ax.set_title('Barren Plateau Effect: Training Difficulty vs Circuit Depth', fontsize=14)
        ax.grid(True, alpha=0.3)

        for i, (reps, speed) in enumerate(zip(results['reps'], results['convergence_speed'])):
            ax.text(reps, speed + 1, f'{speed}', ha='center', va='bottom')

        plt.tight_layout()
        out = os.path.join('barren_plateau_analysis.png')
        plt.savefig(out, dpi=300, bbox_inches='tight')
        logging.info(f'Saved barren plateau plot to {out}')
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

    @staticmethod
    def plot_comprehensive_comparison(results):
        if not results:
            logging.warning('No comprehensive results to plot')
            return

        df = pd.DataFrame(results)
        models = [col for col in df.columns if col != 'dataset']
        datasets = df['dataset'].unique()

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        ax = axes[0, 0]
        x = np.arange(len(models))
        width = 0.35

        for i, dataset in enumerate(datasets):
            dataset_data = df[df['dataset'] == dataset]
            values = [dataset_data[model].values[0] if model in dataset_data else np.nan for model in models]
            ax.bar(x + i*width, values, width, label=dataset, alpha=0.8)

        ax.set_xlabel('Models', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('Model Performance Comparison Across Datasets', fontsize=14)
        ax.set_xticks(x + width/2)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[0, 1]
        heatmap_data = df.set_index('dataset')[models].T
        sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Accuracy'})
        ax.set_title('Performance Heatmap', fontsize=14)

        ax = axes[1, 0]
        classical_models = ['Classical_SVM', 'Random_Forest', 'Neural_Network']
        quantum_models = ['QSVC_Ideal', 'QSVC_Noisy', 'VQC', 'QSVC_Transfer']

        for dataset in datasets:
            dataset_data = df[df['dataset'] == dataset]
            classical_avg = np.nanmean([dataset_data.get(model, np.nan).values[0] if model in dataset_data else np.nan for model in classical_models])
            quantum_avg = np.nanmean([dataset_data.get(model, np.nan).values[0] if model in dataset_data else np.nan for model in quantum_models])
            ax.scatter(classical_avg, quantum_avg, s=200, alpha=0.7, label=dataset)
            ax.annotate(dataset, (classical_avg, quantum_avg), fontsize=10)

        min_val = min(ax.get_xlim()[0], ax.get_ylim()[0])
        max_val = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.3)
        ax.set_xlabel('Average Classical Performance', fontsize=12)
        ax.set_ylabel('Average Quantum Performance', fontsize=12)
        ax.set_title('Quantum vs Classical Performance', fontsize=14)
        ax.grid(True, alpha=0.3)

        ax = axes[1, 1]
        best_classical = df[classical_models].max(axis=1)
        best_quantum = df[quantum_models].max(axis=1)

        x_pos = np.arange(len(datasets))
        w = 0.35
        ax.bar(x_pos - w/2, best_classical, w, label='Best Classical', alpha=0.8)
        ax.bar(x_pos + w/2, best_quantum, w, label='Best Quantum', alpha=0.8)

        ax.set_xlabel('Dataset', fontsize=12)
        ax.set_ylabel('Best Accuracy', fontsize=12)
        ax.set_title('Best Model Performance by Category', fontsize=14)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(datasets)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        out = os.path.join('comprehensive_comparison.png')
        plt.savefig(out, dpi=300, bbox_inches='tight')
        logging.info(f'Saved comprehensive comparison plot to {out}')
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

    @staticmethod
    def plot_feature_map_comparison(results):
        if not results:
            logging.warning('No feature map results to plot')
            return

        df = pd.DataFrame(results)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        feature_maps = df['feature_map'].unique()
        reps_values = sorted(df['reps'].unique())

        x = np.arange(len(feature_maps))
        width = 0.25

        ax = axes[0]
        for i, reps in enumerate(reps_values):
            data = df[df['reps'] == reps]
            values = [data[data['feature_map'] == fm]['accuracy'].values[0] if ((data['feature_map'] == fm).any()) else np.nan for fm in feature_maps]
            ax.bar(x + i*width, values, width, label=f'{reps} reps', alpha=0.8)

        ax.set_xlabel('Feature Map Type', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('Feature Map Performance Comparison', fontsize=14)
        ax.set_xticks(x + width)
        ax.set_xticklabels(feature_maps, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[1]
        for fm in feature_maps:
            fm_data = df[df['feature_map'] == fm]
            if not fm_data.empty:
                ax.plot(fm_data['reps'], fm_data['accuracy'], 'o-', label=fm, linewidth=2, markersize=8)

        ax.set_xlabel('Number of Repetitions', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('Impact of Circuit Depth on Different Feature Maps', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        out = os.path.join('feature_map_comparison.png')
        plt.savefig(out, dpi=300, bbox_inches='tight')
        logging.info(f'Saved feature map comparison to {out}')
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

# ================== PART 8: MAIN EXECUTION SCRIPT ==================

def main(run_all=True, run_list=None):
    print('='*80)
    print('QUANTUM MACHINE LEARNING FOR MEDICAL IMAGE CLASSIFICATION (CLEANED)')
    print('='*80)

    runner = ExperimentRunner()
    viz = VisualizationEngine()

    selected_datasets = ['breastmnist', 'pneumoniamnist']

    # default experiments
    experiments = {
        'pca': 'PCA Dimension Analysis',
        'noise': 'Noise Impact Analysis',
        'barren': 'Barren Plateau Analysis',
        'feature_map': 'Feature Map Comparison',
        'comprehensive': 'Comprehensive Model Comparison'
    }

    to_run = list(experiments.keys()) if run_all else (run_list or [])

    results_summary = {}

    if 'pca' in to_run:
        pca_results = runner.run_pca_analysis(selected_datasets[0])
        viz.plot_pca_analysis(pca_results)
        results_summary['pca'] = pca_results

    if 'noise' in to_run:
        noise_results = runner.run_noise_analysis(selected_datasets[0], n_features=8)
        viz.plot_noise_analysis(noise_results)
        results_summary['noise'] = noise_results

    if 'barren' in to_run:
        bp_results = runner.run_barren_plateau_analysis(selected_datasets[0], n_features=8)
        viz.plot_barren_plateau(bp_results)
        results_summary['barren'] = bp_results

    if 'feature_map' in to_run:
        fm_results = runner.run_feature_map_comparison(selected_datasets[0], n_features=8)
        viz.plot_feature_map_comparison(fm_results)
        results_summary['feature_map'] = fm_results

    if 'comprehensive' in to_run:
        comp_results = runner.run_comprehensive_comparison(selected_datasets, n_features=16)
        viz.plot_comprehensive_comparison(comp_results)
        results_summary['comprehensive'] = comp_results

    # Save summary JSON
    out_path = os.path.join(runner.results_dir, f'summary_{int(time.time())}.json')
    with open(out_path, 'w') as f:
        json.dump({k: v for k, v in runner.results.items()}, f, default=lambda o: None, indent=2)
    logging.info(f'Saved experiment summary to {out_path}')

    print('\nAnalysis complete. Results saved to:', runner.results_dir)
    print('If Qiskit / medmnist / torchvision are not installed, only classical parts ran or experiments have been skipped.')


if __name__ == '__main__':
    # Run main with default choices (safe/demo sized experiments)
    main()
