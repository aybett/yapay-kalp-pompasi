import numpy as np

class WindkesselModel:
    """
    Three-element Windkessel model: R1-C-R2
    
    R1: Characteristic aortic impedance (proximal resistance)
    C: Arterial compliance
    R2: Peripheral resistance
    P_out: Venous pressure (typically ~0-5 mmHg)
    
    ODE: C * dP/dt = Q_in(t) - P/R2 - (P - P_out)/R1
    
    Simplified (when P_out ≈ 0):
    C * dP/dt = Q_in(t) - P/R_eq
    where R_eq = 1/(1/R1 + 1/R2)
    """
    
    def __init__(self, R1=0.04, C=1.5, R2=1.0, P_out=0.0, L=None):
        """
        R1: mmHg·s/mL (characteristic impedance, ~0.03-0.05)
        C: mL/mmHg (arterial compliance, ~1.0-2.0)
        R2: mmHg·s/mL (peripheral resistance, ~0.8-1.2)
        P_out: mmHg (venous pressure)
        """
        self.R1 = float(R1)
        self.C = float(C)
        self.R2 = float(R2)
        self.P_out = float(P_out)
        # Optional inertial term (aortic root inertance) in mmHg·s^2/mL
        # If provided, the model becomes second-order with flow state Q.
        # Typical values are small (e.g., 1e-4 - 1e-2) and may require tuning.
        self.L = None if L is None else float(L)
        
        # Equivalent resistance for simplified equation
        self.R_eq = 1.0 / (1.0/self.R1 + 1.0/self.R2)
    
    def derivatives(self, t, state, q_in):
        """
        Compute dP/dt for the Windkessel model
        
        state: [P] where P is arterial pressure (mmHg)
        q_in: instantaneous inflow (mL/s)
        
        Returns: [dP/dt]
        """
        # If inertance L is not set, use simple reservoir (C) model.
        if self.L is None:
            P = state[0]
            dP_dt = (1.0 / self.C) * (
                q_in - (P - self.P_out) / self.R2
            )
            return np.array([dP_dt])

        # Otherwise, state = [P, Q]; q_in is interpreted as ventricular pressure P_lv
        P = state[0]
        Q = state[1]
        P_lv = q_in

        # L dQ/dt = P_lv - P - R1 * Q
        dQ_dt = (P_lv - P - self.R1 * Q) / self.L

        # C dP/dt = Q - (P - P_out)/R2
        dP_dt = (Q - (P - self.P_out) / self.R2) / self.C

        return np.array([dP_dt, dQ_dt])