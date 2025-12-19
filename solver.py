import numpy as np

class Solver:
    def __init__(self, model, pump, vad_pump=None):
        self.model = model
        self.pump = pump
        self.vad_pump = vad_pump

    def euler(self, state0, t):
        dt = t[1] - t[0]
        states = np.zeros((len(t), len(state0)))
        states[0] = state0
        for i in range(1, len(t)):
            # If pump provides ventricular pressure driver and model uses inertance (L),
            # interpret pump.ventricular_pressure as P_lv and let model compute Q dynamics.
            if getattr(self.pump, 'use_pressure', False) and self.model.L is not None:
                P_lv = self.pump.ventricular_pressure(t[i-1])
                q_vad = (self.vad_pump.flow(t[i-1]) if self.vad_pump is not None else 0.0)
                deriv = self.model.derivatives(t[i-1], states[i-1], P_lv)
                # Add VAD contribution into dP/dt term by adjusting the net flow into the arterial compartment
                # For the second-order model, we add q_vad to dP_dt component only (states[0] derivative).
                deriv[0] += q_vad / self.model.C
            else:
                q_total = self.pump.flow(t[i-1]) + (self.vad_pump.flow(t[i-1]) if self.vad_pump is not None else 0.0)
                deriv = self.model.derivatives(t[i-1], states[i-1], q_total)
            states[i] = states[i-1] + dt * deriv
        return states

    def rk4(self, state0, t):
        dt = t[1] - t[0]
        states = np.zeros((len(t), len(state0)))
        states[0] = state0
        for i in range(1, len(t)):
            ti = t[i-1]
            y = states[i-1]
            if getattr(self.pump, 'use_pressure', False) and self.model.L is not None:
                # Use ventricular pressure driver
                P_lv1 = self.pump.ventricular_pressure(ti)
                k1 = self.model.derivatives(ti, y, P_lv1)

                P_lv2 = self.pump.ventricular_pressure(ti + dt/2)
                k2 = self.model.derivatives(ti + dt/2, y + dt/2 * k1, P_lv2)

                P_lv3 = self.pump.ventricular_pressure(ti + dt/2)
                k3 = self.model.derivatives(ti + dt/2, y + dt/2 * k2, P_lv3)

                P_lv4 = self.pump.ventricular_pressure(ti + dt)
                k4 = self.model.derivatives(ti + dt, y + dt * k3, P_lv4)

                # Add VAD contribution into dP/dt by adding q_vad/C at each stage
                q_vad1 = (self.vad_pump.flow(ti) if self.vad_pump is not None else 0.0)
                q_vad2 = (self.vad_pump.flow(ti + dt/2) if self.vad_pump is not None else 0.0)
                q_vad3 = (self.vad_pump.flow(ti + dt/2) if self.vad_pump is not None else 0.0)
                q_vad4 = (self.vad_pump.flow(ti + dt) if self.vad_pump is not None else 0.0)

                k1[0] += q_vad1 / self.model.C
                k2[0] += q_vad2 / self.model.C
                k3[0] += q_vad3 / self.model.C
                k4[0] += q_vad4 / self.model.C
            else:
                q1 = self.pump.flow(ti) + (self.vad_pump.flow(ti) if self.vad_pump is not None else 0.0)
                k1 = self.model.derivatives(ti, y, q1)
                q2 = self.pump.flow(ti + dt/2) + (self.vad_pump.flow(ti + dt/2) if self.vad_pump is not None else 0.0)
                k2 = self.model.derivatives(ti + dt/2, y + dt/2 * k1, q2)
                q3 = self.pump.flow(ti + dt/2) + (self.vad_pump.flow(ti + dt/2) if self.vad_pump is not None else 0.0)
                k3 = self.model.derivatives(ti + dt/2, y + dt/2 * k2, q3)
                q4 = self.pump.flow(ti + dt) + (self.vad_pump.flow(ti + dt) if self.vad_pump is not None else 0.0)
                k4 = self.model.derivatives(ti + dt, y + dt * k3, q4)
            states[i] = y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        return states

    # utility metrics
    @staticmethod
    def compute_MAP(time, P):
        # Mean arterial pressure approximated by time-average over full series
        return np.trapz(P, time) / (time[-1] - time[0])

    @staticmethod
    def rmse(a, b):
        return np.sqrt(((a - b)**2).mean())

    @staticmethod
    def compute_systolic(P):
        return float(np.max(P))

    @staticmethod
    def compute_diastolic(P):
        return float(np.min(P))

    @staticmethod
    def compute_pulse_pressure(P):
        return float(np.max(P) - np.min(P))

    @staticmethod
    def max_error(a, b):
        return float(np.max(np.abs(a - b)))