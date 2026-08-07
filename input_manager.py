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
    Seamless continuous [-1.0 ... +1.0] mapping without deadzones or zero-thresholding.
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
        
        # dTQ represents spatial rotational torque (cross product of coordinates)
        self.dTQ = cx.unsqueeze(0) * cy.unsqueeze(1) - cy.unsqueeze(0) * cx.unsqueeze(1)
        self.dTQ /= (torch.max(torch.abs(self.dTQ)) + 1e-8)
        
        self.freqs_100 = torch.linspace(1.0, 100.0, 100, device=DEVICE)

        self.IS_INNER = torch.tensor([False, False, True, False, False, True, False, False, False, False, True, False, False, True, False, False], device=DEVICE)
        self.is_cross_mat = self.IS_INNER.unsqueeze(0) != self.IS_INNER.unsqueeze(1)

        self.raw_axes = []
        self.raw_buttons = []
        self.cached_right_stick_axis = None

    def toggle_mouse_lock(self):
        is_grabbed = pygame.event.get_grab()
        pygame.event.set_grab(not is_grabbed)
        pygame.mouse.set_visible(is_grabbed)

    def _find_right_stick_axis(self, joystick):
        """ Dynamically autodetects the Right Stick X axis index across OS drivers. """
        num_axes = joystick.get_numaxes()
        if num_axes <= 2:
            return None
            
        if self.cached_right_stick_axis is not None and self.cached_right_stick_axis < num_axes:
            return self.cached_right_stick_axis

        # Inspect candidate axes 2, 3, 4 to filter out L2/R2 triggers resting at extreme limits (-1.0)
        for ax in range(2, min(num_axes, 6)):
            val = joystick.get_axis(ax)
            if abs(val) < 0.85:
                self.cached_right_stick_axis = ax
                return ax
                
        return 2 if num_axes > 2 else None

    def process_analog_axes(self, joysticks, dt):
        keys = pygame.key.get_pressed()
        mouse_buttons = pygame.mouse.get_pressed()
        
        # Keyboard base inputs
        ctrl_vx = float(keys[pygame.K_RIGHT] or keys[pygame.K_d]) - float(keys[pygame.K_LEFT] or keys[pygame.K_a])
        ctrl_vy = float(keys[pygame.K_DOWN] or keys[pygame.K_s]) - float(keys[pygame.K_UP] or keys[pygame.K_w])
        ctrl_tq = float(keys[pygame.K_e]) - float(keys[pygame.K_q])
        
        # Mouse X delta movement passes raw values seamlessly
        mouse_dx, mouse_dy = pygame.mouse.get_rel()
        ctrl_tq += mouse_dx * 0.002
        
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
                        # Filter hardware potentiometer jitter (< 0.03) to eliminate idle drift
                        ctrl_vx += jx if abs(jx) >= 0.03 else 0.0
                        ctrl_vy += jy if abs(jy) >= 0.03 else 0.0

                    # Autodetected Right Stick X axis with full [-1.0 ... +1.0] pass-through
                    right_ax = self._find_right_stick_axis(joystick)
                    if right_ax is not None:
                        rx = joystick.get_axis(right_ax)
                        ctrl_tq += rx if abs(rx) >= 0.03 else 0.0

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

    def generate_spectrum_from_axes(self, vx, vy, tq, alch_freq=0.0):
        vx = max(-1.0, min(1.0, float(vx)))
        vy = max(-1.0, min(1.0, float(vy)))
        tq = max(-1.0, min(1.0, float(tq)))

        stick_magnitude = math.hypot(vx, vy)
        trigger_pressed = abs(self.compression_axis) > 0.3
        
        has_confirmation = False
        if self.auto_confirm_mode:
            if stick_magnitude > 0.7:  
                has_confirmation = True
        else:
            if trigger_pressed:  
                has_confirmation = True
                
        is_veto_intent = (stick_magnitude > 0.0) and not has_confirmation

        # Inject spatial linear gradients (dX, dY) AND rotational gradient (dTQ)
        c0_spatial = (vx * self.dX + vy * self.dY + tq * self.dTQ * 1.5) * 0.35
        c0_spatial = torch.clamp(c0_spatial, -1.0, 1.0)

        attack_intent = max(0.0, self.compression_axis) + max(0.0, alch_freq)
        peak_freq = 27.0 + min(1.0, attack_intent) * 48.0
        peak_freq = max(2.0, min(95.0, peak_freq))
        
        w_freq = torch.exp(-((self.freqs_100 - peak_freq)**2) / 36.0) 
        eeg_c0_spectrum = c0_spatial.unsqueeze(2) * w_freq.view(1, 1, 100)
        
        # Inject Multi-Band Spectral Features
        if is_veto_intent:
            theta_indices = torch.where((self.freqs_100 >= 4.0) & (self.freqs_100 <= 8.0))[0]
            for t_idx in theta_indices:
                eeg_c0_spectrum[:, :, t_idx] += torch.where(self.is_cross_mat, 5.0, 0.0)

        if has_confirmation:
            alpha_indices = torch.where((self.freqs_100 >= 8.0) & (self.freqs_100 <= 12.0))[0]
            for a_idx in alpha_indices:
                eeg_c0_spectrum[:, :, a_idx] += torch.where(self.is_cross_mat, 6.0, 0.0)
                
            hgam_indices = torch.where((self.freqs_100 >= 60.0) & (self.freqs_100 <= 90.0))[0]
            for g_idx in hgam_indices:
                eeg_c0_spectrum[:, :, g_idx] += c0_spatial * 3.0
        
        return eeg_c0_spectrum, self.freqs_100

    def generate_synthetic_spectrum(self, joysticks, dt):
        vx, vy, tq, alch_freq = self.process_analog_axes(joysticks, dt)
        return self.generate_spectrum_from_axes(vx, vy, tq, alch_freq)
