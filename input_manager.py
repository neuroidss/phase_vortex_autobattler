# input_manager.py
import pygame
import torch
import math
from config import PIN_X_BASE, PIN_Y_BASE, DEVICE

class UnifiedInputManager:
    """
    Unified Bipolar Input Mapper.
    Synthesizes full-spectrum multi-band EEG dynamics (Delta momentum, Theta ERN,
    Alpha RewP, SMR focus, Beta kinetic vector, High Gamma micro-bursts) from analog controls.
    """
    def __init__(self, width, height):
        self.WIDTH = width
        self.HEIGHT = height
        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)
        self.compression_axis = 0.0
        self.auto_confirm_mode = True 
        
        cx = torch.tensor(PIN_X_BASE, dtype=torch.float32, device=DEVICE)
        cy = torch.tensor(PIN_Y_BASE, dtype=torch.float32, device=DEVICE)
        
        self.dX = cx.unsqueeze(0) - cx.unsqueeze(1) 
        self.dY = cy.unsqueeze(0) - cy.unsqueeze(1) 
        
        self.freqs_100 = torch.linspace(1.0, 100.0, 100, device=DEVICE)

        self.IS_INNER = torch.tensor([False, False, True, False, False, True, False, False, False, False, True, False, False, True, False, False], device=DEVICE)
        self.is_cross_mat = self.IS_INNER.unsqueeze(0) != self.IS_INNER.unsqueeze(1)

        self.raw_axes = [0.0, 0.0, 0.0]
        self.raw_buttons = []

    def toggle_mouse_lock(self):
        is_grabbed = pygame.event.get_grab()
        pygame.event.set_grab(not is_grabbed)
        pygame.mouse.set_visible(is_grabbed)

    def process_analog_axes(self, joysticks, dt):
        keys = pygame.key.get_pressed()
        mouse_buttons = pygame.mouse.get_pressed()
        
        ctrl_vx = float(keys[pygame.K_RIGHT] or keys[pygame.K_d]) - float(keys[pygame.K_LEFT] or keys[pygame.K_a])
        ctrl_vy = float(keys[pygame.K_DOWN] or keys[pygame.K_s]) - float(keys[pygame.K_UP] or keys[pygame.K_w])
        
        ctrl_comp = float(keys[pygame.K_SPACE]) - float(keys[pygame.K_LSHIFT])
        ctrl_alch_freq = float(keys[pygame.K_c]) - float(keys[pygame.K_z])

        ctrl_comp += float(mouse_buttons[0]) - float(mouse_buttons[2])

        self.raw_axes = []
        self.raw_buttons = []

        if len(joysticks) > 0:
            for joystick in joysticks:
                try:
                    num_axes = joystick.get_numaxes()
                    num_buttons = joystick.get_numbuttons()
                    
                    self.raw_axes = [float(joystick.get_axis(i)) for i in range(num_axes)]
                    self.raw_buttons = [int(joystick.get_button(i)) for i in range(num_buttons)]
                    
                    if num_axes >= 2:
                        jx = joystick.get_axis(0)
                        jy = joystick.get_axis(1)
                        if abs(jx) > 0.12: ctrl_vx += jx
                        if abs(jy) > 0.12: ctrl_vy += jy

                    if num_axes >= 6:
                        r2_trig = (joystick.get_axis(5) + 1.0) / 2.0 if joystick.get_axis(5) > -0.9 else 0.0
                        l2_trig = (joystick.get_axis(2) + 1.0) / 2.0 if joystick.get_axis(2) > -0.9 else 0.0
                        ctrl_comp += (r2_trig - l2_trig)

                    if num_buttons >= 4:
                        ctrl_alch_freq += float(joystick.get_button(1)) - float(joystick.get_button(2))
                        ctrl_comp += float(joystick.get_button(0)) 

                    if joystick.get_numhats() > 0:
                        hx, hy = joystick.get_hat(0)
                        ctrl_vx += float(hx)
                        ctrl_vy -= float(hy)
                except Exception:
                    pass

        vx = max(-1.0, min(1.0, ctrl_vx))
        vy = max(-1.0, min(1.0, ctrl_vy))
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

        return vx, vy, alch_freq

    def generate_spectrum_from_axes(self, vx, vy, alch_freq=0.0):
        vx = max(-1.0, min(1.0, float(vx)))
        vy = max(-1.0, min(1.0, float(vy)))

        stick_magnitude = math.hypot(vx, vy)
        trigger_pressed = abs(self.compression_axis) > 0.3
        
        has_confirmation = False
        if self.auto_confirm_mode:
            if stick_magnitude > 0.7:  
                has_confirmation = True
        else:
            if trigger_pressed:  
                has_confirmation = True
                
        is_veto_intent = (stick_magnitude > 0.1) and not has_confirmation

        c0_spatial = (vx * self.dX + vy * self.dY) * 0.35
        c0_spatial = torch.clamp(c0_spatial, -1.0, 1.0)

        attack_intent = max(0.0, self.compression_axis) + max(0.0, alch_freq)
        peak_freq = 27.0 + min(1.0, attack_intent) * 48.0
        peak_freq = max(2.0, min(95.0, peak_freq))
        
        w_freq = torch.exp(-((self.freqs_100 - peak_freq)**2) / 36.0) 
        eeg_c0_spectrum = c0_spatial.unsqueeze(2) * w_freq.view(1, 1, 100)
        
        # Inject Multi-Band Spectral Features
        if is_veto_intent:
            # Inject 4-8Hz Theta ERN Error to Cross Pairs (dACC Veto)
            theta_indices = torch.where((self.freqs_100 >= 4.0) & (self.freqs_100 <= 8.0))[0]
            for t_idx in theta_indices:
                eeg_c0_spectrum[:, :, t_idx] += torch.where(self.is_cross_mat, 5.0, 0.0)

        if has_confirmation:
            # Inject 8-12Hz Alpha RewP Confirmation to Cross Pairs (RewP Success)
            alpha_indices = torch.where((self.freqs_100 >= 8.0) & (self.freqs_100 <= 12.0))[0]
            for a_idx in alpha_indices:
                eeg_c0_spectrum[:, :, a_idx] += torch.where(self.is_cross_mat, 6.0, 0.0)
                
            # Inject 60-90Hz High Gamma Micro-Bursts for Motor Thrust
            hgam_indices = torch.where((self.freqs_100 >= 60.0) & (self.freqs_100 <= 90.0))[0]
            for g_idx in hgam_indices:
                eeg_c0_spectrum[:, :, g_idx] += c0_spatial * 3.0
        
        return eeg_c0_spectrum, self.freqs_100

    def generate_synthetic_spectrum(self, joysticks, dt):
        vx, vy, alch_freq = self.process_analog_axes(joysticks, dt)
        return self.generate_spectrum_from_axes(vx, vy, alch_freq)
