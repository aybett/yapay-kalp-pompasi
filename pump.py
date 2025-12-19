import numpy as np

class Pump:
    """
    Cardiac pump model generating physiological pulsatile flow waveform.
    
    Models left ventricular ejection with systolic pulse and diastolic rest.
    Flow waveform is normalized to ensure stroke volume per beat.
    """
    
    def __init__(self, stroke_volume=70.0, HR=60.0, shape=6.0):
        """
        stroke_volume: mL per beat (normal: 60-90 mL)
        HR: beats per minute (normal: 60-100 bpm)
        shape: sharpness parameter (4-8, higher = sharper systole)
        """
        self.SV = float(stroke_volume)
        self.HR = float(HR)
        self.T = 60.0 / self.HR  # period in seconds
        self.shape = float(shape)
        # If True, pump provides ventricular pressure driver P_lv(t) instead of direct flow
        self.use_pressure = False
        # Amplitude of ventricular pressure pulse (mmHg), peak above baseline
        self.P_lv_amp = 120.0
        
        # Pre-compute normalization factor
        self._compute_normalization()
    
    def _compute_normalization(self):
        """
        Compute normalization factor so that integral over one period = SV
        """
        tt = np.linspace(0, self.T, 2000)
        phases = (tt % self.T) / self.T
        
        # Systole approximately in first 1/3 of cycle
        pulses = np.where(phases <= 0.35, 
                         np.sin(np.pi * phases / 0.35) ** self.shape, 
                         0.0)
        
        integral = np.trapz(pulses, tt)
        
        if integral < 1e-9:
            self.norm_factor = 1.0
        else:
            # Scale so integral equals SV
            self.norm_factor = self.SV / integral
    
    def flow(self, t):
        """
        Return instantaneous cardiac flow in mL/s
        
        Returns bell-shaped systolic pulse with diastolic rest period
        """
        phase = (t % self.T) / self.T  # 0 to 1 in each beat
        
        # Systolic ejection in first ~35% of cycle
        if phase <= 0.35:
            pulse = np.sin(np.pi * phase / 0.35) ** self.shape
        else:
            pulse = 0.0
        
        # Scale to get correct stroke volume: norm_factor already has units mL/s
        # (SV [mL] divided by integral [s]). Multiply by pulse (unitless)
        # to get instantaneous flow in mL/s.
        q = self.norm_factor * pulse
        
        return q

    def ventricular_pressure(self, t, baseline=8.0):
        """Return a LV pressure pulse (mmHg) for use with inertial Windkessel.

        baseline: baseline ventricular pressure (typical LV diastolic ~8 mmHg)
        """
        phase = (t % self.T) / self.T
        if phase <= 0.35:
            # Asymmetric pulse: rapid upstroke, faster decay
            if phase <= 0.20:
                # fast upstroke
                pulse = (phase / 0.20) ** 0.5
            else:
                # faster decay after peak
                pulse = max(0.0, (1.0 - (phase - 0.20) / 0.15) ** 2)
        else:
            pulse = 0.0
        # Scale pulse to amplitude
        return baseline + self.P_lv_amp * pulse

class VADPump:
    """
    Ventricular Assist Device pump model
    Can be constant or pulsatile
    """
    
    def __init__(self, pump_flow=0.0, pulsatile=False, HR=60.0):
        """
        pump_flow: mL/s average flow (e.g., 50-100 mL/s for VAD support)
        pulsatile: if True, adds pulsatile component
        HR: beats per minute (for pulsatile mode)
        """
        self.Q_avg = float(pump_flow)
        self.pulsatile = pulsatile
        self.HR = float(HR)
        self.T = 60.0 / self.HR
        # Duty cycle for systolic-limited assist (0-1). If <1 and pulsatile==False,
        # VAD provides continuous flow only during the duty portion of the cardiac cycle.
        self.duty = 0.35
    
    def flow(self, t):
        """
        Return VAD flow in mL/s
        """
        if self.pulsatile:
            # Add 20% pulsatile variation
            phase = 2 * np.pi * (t % self.T) / self.T
            return self.Q_avg * (1.0 + 0.2 * np.sin(phase))
        else:
            # If duty < 1.0, assume the device assists primarily during systole
            phase = (t % self.T) / self.T
            if self.duty < 1.0:
                return self.Q_avg if phase <= self.duty else 0.0
            return self.Q_avg