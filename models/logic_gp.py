import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic, ExpSineSquared, DotProduct, WhiteKernel, ConstantKernel as C
from models.base_model import BaseModel

class KernelFactory:
    @staticmethod
    def create_kernel(kernel_type, params):
        """
        Creates a kernel based on type and params.
        params dictionary keys should line up with what optimization expects.
        """
        try:
            # Common components
            noise_level = params.get('noise_level', 0.1)
            white_noise = WhiteKernel(noise_level=noise_level, noise_level_bounds=(1e-5, 10.0))
            
            # Amplitude for the main kernel
            amplitude = params.get('amplitude', 1.0)
            constant = C(amplitude, (1e-3, 1e3))
            
            main_kernel = None
            
            if kernel_type == 'RBF':
                length_scale = params.get('length_scale', 1.0)
                main_kernel = RBF(length_scale=length_scale, length_scale_bounds=(1e-2, 1e2))
                
            elif kernel_type == 'Matern':
                length_scale = params.get('length_scale', 1.0)
                nu = params.get('nu', 1.5) # Categorical often: 0.5, 1.5, 2.5
                main_kernel = Matern(length_scale=length_scale, length_scale_bounds=(1e-2, 1e2), nu=nu)
                
            elif kernel_type == 'RationalQuadratic':
                length_scale = params.get('length_scale', 1.0)
                alpha = params.get('alpha', 1.0)
                main_kernel = RationalQuadratic(length_scale=length_scale, alpha=alpha, 
                                                length_scale_bounds=(1e-2, 1e2), alpha_bounds=(1e-2, 1e2))
                
            elif kernel_type == 'ExpSineSquared':
                length_scale = params.get('length_scale', 1.0)
                periodicity = params.get('periodicity', 1.0)
                main_kernel = ExpSineSquared(length_scale=length_scale, periodicity=periodicity,
                                             length_scale_bounds=(1e-2, 1e2), periodicity_bounds=(1e-1, 10.0))
                                             
            elif kernel_type == 'DotProduct':
                sigma_0 = params.get('sigma_0', 1.0)
                main_kernel = DotProduct(sigma_0=sigma_0, sigma_0_bounds=(1e-2, 100.0))
                
            elif kernel_type == 'RBF_Periodic': # Composite
                # Product of RBF and Periodic (Locally Periodic)
                ls_rbf = params.get('ls_rbf', 1.0)
                ls_p = params.get('ls_p', 1.0)
                p = params.get('p', 1.0)
                
                k1 = RBF(length_scale=ls_rbf, length_scale_bounds=(1e-2, 1e2))
                k2 = ExpSineSquared(length_scale=ls_p, periodicity=p, 
                                    length_scale_bounds=(1e-2, 1e2), periodicity_bounds=(1e-1, 10.0))
                main_kernel = k1 * k2
                
            else:
                # Default to RBF
                main_kernel = RBF(length_scale=1.0)

            # Combine: Amplitude * Main + Noise
            return constant * main_kernel + white_noise

        except Exception as e:
            print(f"Kernel Factory Error: {e}. Falling back to RBF.")
            return C(1.0) * RBF(1.0) + WhiteKernel(0.1)


class LogicGP(BaseModel):
    def __init__(self, kernel_type='RBF', kernel_params=None):
        self.kernel_type = kernel_type
        self.kernel_params = kernel_params if kernel_params else {}
        self.models = {} # One per range 0-5
        self.ranges = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 59)]

    def _get_range_index(self, num):
        for i, (start, end) in enumerate(self.ranges):
            if start <= num <= end:
                return i
            
        # Handle Bonus Ball (often 60+ or just handled separately, but assuming standard ranges for now)
        return -1

    def train(self, history: pd.DataFrame):
        """
        Fits 6 GPR models.
        Input X: Time index (normalized or integer).
        Target y: 1 if ANY number in that draw fell into the range, 0 otherwise.
        """
        try:
            # Prepare data
            range_hits = []
            cols = [c for c in ['N1','N2','N3','N4','N5','N6'] if c in history.columns]
            
            for _, row in history.iterrows():
                mask = [0] * 6
                numbers = [row[c] for c in cols if pd.notna(row[c])]
                for n in numbers:
                    idx = self._get_range_index(int(n))
                    if idx != -1:
                        mask[idx] = 1 # Binary hit
                range_hits.append(mask)
                
            Y = np.array(range_hits) # Shape (n_samples, 6)
            X = np.arange(len(history)).reshape(-1, 1)
            
            # Normalize X for better GP convergence (0 to 1 scaling roughly?) 
            # Actually standard GPs handle scale if length_scale is adjusted, but keeping it simple.
            # Let's keep X as integers but maybe scale length_scale to match history length.
            
            for r in range(6):
                y_r = Y[:, r]
                
                # Build Kernel
                kernel = KernelFactory.create_kernel(self.kernel_type, self.kernel_params)
                
                # Define GPR
                # n_restarts_optimizer=0 because we are fixing hyperparameters via Optuna externally!
                # If we wanted internal sklearn optimization, we'd set this > 0.
                # Project requirement: "Optimize its specific internal knobs... using Optuna"
                # So we pass FIXED hyperparameters to the kernel and set optimizer=None to prevent sklearn from changing them.
                
                gp = GaussianProcessRegressor(
                    kernel=kernel,
                    alpha=0.0, # We handle noise in the kernel via WhiteKernel
                    optimizer=None, # Disable internal optimization, trust Optuna's params
                    normalize_y=True
                )
                
                gp.fit(X, y_r)
                self.models[r] = gp
                
        except Exception as e:
            print(f"LogicGP Training Error: {e}")

    def predict(self, history: pd.DataFrame) -> list[int]:
        """
        Returns binary mask prediction for the NEXT draw.
        """
        try:
            self.train(history) # Quick retrain or check if trained
            
            next_t = np.array([[len(history)]])
            
            predictions = []
            for r in range(6):
                if r in self.models:
                    gp = self.models[r]
                    mu, sigma = gp.predict(next_t, return_std=True)
                    # Heuristic: If predicted mean > 0.5, predict hit.
                    # Or we could use probability interpretation.
                    pred_val = mu[0]
                    predictions.append(1 if pred_val > 0.4 else 0) # 0.4 threshold slightly generous
                else:
                    predictions.append(0)
            
            return predictions
            
        except Exception as e:
            print(f"LogicGP Predict Error: {e}")
            return [0]*6 # Fail safe
            
    def predict_detailed_proba(self, history: pd.DataFrame):
        """
        Returns predicted means (probabilities/intensities) for the next draw.
        Used for RMSE calculation.
        """
        try:
            self.train(history)
            next_t = np.array([[len(history)]])
            
            means = []
            for r in range(6):
                if r in self.models:
                    mu = self.models[r].predict(next_t)
                    means.append(float(mu[0]))
                else:
                    means.append(0.0)
            return means
        except Exception as e:
            print(f"LogicGP Detailed Error: {e}")
            return [0.0]*6
