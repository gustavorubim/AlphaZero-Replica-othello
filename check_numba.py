
try:
    import numba
    print("Numba is installed! Version:", numba.__version__)
    
    from numba import njit
    import numpy as np
    
    @njit
    def test(x):
        return x * 2
        
    print("Numba compilation test:", test(np.array([1, 2])))
except ImportError:
    print("Numba is NOT installed.")
except Exception as e:
    print(f"Numba is installed but failed: {e}")
