# input_manager.py
import pygame
import torch
from config import PIN_X_BASE, PIN_Y_BASE, DEVICE

class UnifiedInputManager:
    """
    Unified Bipolar Input Mapper.
    Exposes Keyboard/Mouse, Gamepad, and FreeEEG16 inputs as a single, identical
    16x16x100 signed ciPLV coherence spectrum tensor on GPU.
    All unipolar inputs (buttons/triggers) are subtracted in pairs to create [-1.0, 0.0, +1.0] axes.
    """
    def __init__(self, width, height):
        self.WIDTH = width
        self.HEIGHT = height
        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)
        self.compression_axis = 0.0
        
        # Precompute 16-electrode spatial difference matrices dX, dY, dTQ on GPU
        cx = torch.tensor(PIN_X_BASE, dtype=torch.float32, device=DEVICE)
        cy = torch.tensor(PIN_Y_BASE, dtype=torch.float32, device=DEVICE)
        
        self.dX = cx.unsqueeze(0) - cx.unsqueeze(1) # [16, 16]
        self.dY = cy.unsqueeze(0) - cy.unsqueeze(1) # [16, 16]
        dTQ_raw = cx.unsqueeze(0) * cy.unsqueeze(1) - cy.unsqueeze(0) * cx.unsqueeze(1)
        self.dTQ = dTQ_raw / (torch.max(torch.abs(dTQ_raw)) + 1e-8) # [16, 16]

        self.freqs_100 = torch.linspace(1.0, 100.0, 100, device=DEVICE)

        self.raw_axes = []
        self.raw_buttons = []

    def toggle_mouse_lock(self):
        is_grabbed = pygame.event.get_grab()
        pygame.event.set_grab(not is_grabbed)
        pygame.mouse.set_visible(is_grabbed)

    def process_analog_axes(self, joysticks, dt):
        keys = pygame.key.get_pressed()
        mouse_buttons = pygame.mouse.get_pressed()
        
        # === KEYBOARD BIPOLAR PAIRS (Right-Left, Down-Up, Q-E, SPACE-LSHIFT, C-Z) ===
        ctrl_vx = float(keys[pygame.K_RIGHT] or keys[pygame.K_d]) - float(keys[pygame.K_LEFT] or keys[pygame.K_a])
        ctrl_vy = float(keys[pygame.K_DOWN] or keys[pygame.K_s]) - float(keys[pygame.K_UP] or keys[pygame.K_w])
        ctrl_tq = float(keys[pygame.K_q]) - float(keys[pygame.K_e])
        ctrl_comp = float(keys[pygame.K_SPACE]) - float(keys[pygame.K_LSHIFT])

        ctrl_alch_freq = float(keys[pygame.K_c]) - float(keys[pygame.K_z])

        ctrl_comp += float(mouse_buttons[0]) - float(mouse_buttons[2])
        if pygame.event.get_grab():
            mouse_dx, _ = pygame.mouse.get_rel()
            ctrl_tq += max(-1.0, min(1.0, mouse_dx * 0.05))

        self.raw_axes = []
        self.raw_buttons = []

        # === GAMEPAD BIPOLAR PAIRS ===
        if len(joysticks) > 0:
            joystick = joysticks[0]
            num_axes = joystick.get_numaxes()
            num_buttons = joystick.get_numbuttons()
            
            self.raw_axes = [float(joystick.get_axis(i)) for i in range(num_axes)]
            self.raw_buttons = [int(joystick.get_button(i)) for i in range(num_buttons)]
            
            # Left Analog Stick (Movement translation X & Y)
            if num_axes >= 2:
                jx = joystick.get_axis(0)
                jy = joystick.get_axis(1)
                ctrl_vx += jx if abs(jx) > 0.15 else 0.0
                ctrl_vy += jy if abs(jy) > 0.15 else 0.0
            
            # Right Analog Stick (Torque / Rotation strictly on Horizontal Axis 3)
            if num_axes >= 4:
                jtq = joystick.get_axis(3)
                ctrl_tq += jtq if abs(jtq) > 0.15 else 0.0
            
            # Triggers L2/R2 (Softbody Compression / Expansion)
            if num_axes >= 6:
                r2_trig = (joystick.get_axis(5) + 1.0) / 2.0 if joystick.get_axis(5) > -0.9 else 0.0
                l2_trig = (joystick.get_axis(2) + 1.0) / 2.0 if joystick.get_axis(2) > -0.9 else 0.0
                ctrl_comp += (r2_trig - l2_trig)

            # Face Buttons
            if num_buttons >= 4:
                ctrl_alch_freq += float(joystick.get_button(1)) - float(joystick.get_button(2))
                ctrl_comp += float(joystick.get_button(0)) 

            try:
                if joystick.get_numhats() > 0:
                    hx, hy = joystick.get_hat(0)
                    ctrl_vx += float(hx)
                    ctrl_vy -= float(hy)
            except pygame.error:
                pass

        # Strictly enforce continuous bipolar [-1.0, 0.0, +1.0] boundaries
        vx = max(-1.0, min(1.0, ctrl_vx))
        vy = max(-1.0, min(1.0, ctrl_vy))
        tq = max(-1.0, min(1.0, ctrl_tq))
        alch_freq = max(-1.0, min(1.0, ctrl_alch_freq))
        
        if abs(ctrl_comp) > 0.05:
            self.compression_axis = max(-1.0, min(1.0, self.compression_axis + ctrl_comp * dt * 4.0))
        else:
            if self.compression_axis > 0.05: 
                self.compression_axis = max(0.0, self.compression_axis - dt * 3.0)
            elif self.compression_axis < -0.05: 
                self.compression_axis = min(0.0, self.compression_axis + dt * 3.0)
            else: 
                self.compression_axis = 0.0

        return vx, vy, tq, alch_freq

    def extract_18_36hz_axes(self, c0_spec, freqs):
        """
        Filters the raw ciPLV spectrum to the 18-36 Hz (Beta / SMR) band
        and projects spatial phase coherence onto dX, dY, dTQ matrices
        matching the exact scaling from the FreeEEG16 neurogamepad firmware.
        """
        w_beta = torch.exp(-((freqs - 27.0)**2) / 81.0).view(1, 1, -1) # [1, 1, F]
        beta_spec = c0_spec * w_beta # [16, 16, F]
        
        c0_beta = torch.mean(beta_spec, dim=2) # [16, 16]
        
        # Scale factors derived directly from neurogamepad firmware (28.0 / 120.0 / 15.0)
        # Prevents saturation and provides smooth continuous float analog stick axes
        raw_vx = torch.sum(c0_beta * self.dX).item() * (28.0 / 120.0 / 15.0)
        raw_vy = -torch.sum(c0_beta * self.dY).item() * (28.0 / 120.0 / 15.0)
        raw_tq = torch.sum(c0_beta * self.dTQ).item() * (28.0 / 120.0 / 2.0)
        
        vx = max(-1.0, min(1.0, raw_vx))
        vy = max(-1.0, min(1.0, raw_vy))
        tq = max(-1.0, min(1.0, raw_tq))
        
        return vx, vy, tq

    def generate_spectrum_from_axes(self, vx, vy, tq, alch_freq=0.0):
        """
        Synthesizes a full 16x16x100 signed ciPLV coherence spectrum tensor
        directly from explicit continuous axes (vx, vy, tq).
        """
        vx = max(-1.0, min(1.0, float(vx)))
        vy = max(-1.0, min(1.0, float(vy)))
        tq = max(-1.0, min(1.0, float(tq)))

        c0_spatial = (vx * self.dX + vy * self.dY + tq * self.dTQ) * 0.35
        c0_spatial = torch.clamp(c0_spatial, -1.0, 1.0)

        attack_intent = max(0.0, self.compression_axis) + max(0.0, alch_freq)
        peak_freq = 27.0 + min(1.0, attack_intent) * 48.0
        peak_freq = max(2.0, min(95.0, peak_freq))
        
        w_freq = torch.exp(-((self.freqs_100 - peak_freq)**2) / 36.0) # [100]
        eeg_c0_spectrum = c0_spatial.unsqueeze(2) * w_freq.view(1, 1, 100)
        
        return eeg_c0_spectrum, self.freqs_100

    def generate_synthetic_spectrum(self, joysticks, dt):
        """
        Synthesizes a full 16x16x100 signed ciPLV coherence spectrum tensor from Gamepad/Keyboard axes.
        """
        vx, vy, tq, alch_freq = self.process_analog_axes(joysticks, dt)
        return self.generate_spectrum_from_axes(vx, vy, tq, alch_freq)
