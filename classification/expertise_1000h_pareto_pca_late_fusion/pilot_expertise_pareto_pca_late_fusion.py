#!/usr/bin/env python3
"""Auditable modality-wise PCA, nested calibration, and Pareto late fusion.

One-file runtime. Real training is exclusively the explicit `train` command.
`check` never fits a model; `self-test` uses generated data, never the workbook.
"""
from __future__ import annotations

import os
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_env] = "1"

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
import time
import warnings
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import openpyxl
import optuna
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

VERSION = "1.1.0"
ROOT = Path(__file__).resolve().parent
SOURCE_SHA256 = "e229c4e9e25339f116bdc5913daa95bd8529fa96564eaa7c899e63e16fd6df48"
FAMILIES = ("xgboost", "random_forest", "rbf_svm")
PCA_SETTINGS = (0.70, 0.80, 0.90, 0.95, None)
METHODS = ("early_no_pca", "late_no_pca_equal", "late_pca95_equal", "pca_only",
           "weight_only", "joint_nsga2", "joint_random", "majority")
META = ("Subject", "run", "level", "flight_hours", "performance")

# Exact ordered schema and reference memberships are inserted here at build time.
FEATURE_MODALITIES = {'HRV_MeanNN': 'ECG/HRV', 'HRV_SDNN': 'ECG/HRV', 'HRV_SDANN1': 'ECG/HRV', 'HRV_SDNNI1': 'ECG/HRV', 'HRV_SDANN2': 'ECG/HRV', 'HRV_SDNNI2': 'ECG/HRV', 'HRV_RMSSD': 'ECG/HRV', 'HRV_SDSD': 'ECG/HRV', 'HRV_CVNN': 'ECG/HRV', 'HRV_CVSD': 'ECG/HRV', 'HRV_MedianNN': 'ECG/HRV', 'HRV_MadNN': 'ECG/HRV', 'HRV_MCVNN': 'ECG/HRV', 'HRV_IQRNN': 'ECG/HRV', 'HRV_Prc20NN': 'ECG/HRV', 'HRV_Prc80NN': 'ECG/HRV', 'HRV_pNN50': 'ECG/HRV', 'HRV_pNN20': 'ECG/HRV', 'HRV_MinNN': 'ECG/HRV', 'HRV_MaxNN': 'ECG/HRV', 'HRV_HTI': 'ECG/HRV', 'HRV_TINN': 'ECG/HRV', 'HRV_VLF': 'ECG/HRV', 'HRV_LF': 'ECG/HRV', 'HRV_HF': 'ECG/HRV', 'HRV_VHF': 'ECG/HRV', 'HRV_LFHF': 'ECG/HRV', 'HRV_LFn': 'ECG/HRV', 'HRV_HFn': 'ECG/HRV', 'HRV_LnHF': 'ECG/HRV', 'HRV_SD1': 'ECG/HRV', 'HRV_SD2': 'ECG/HRV', 'HRV_SD1SD2': 'ECG/HRV', 'HRV_S': 'ECG/HRV', 'HRV_CSI': 'ECG/HRV', 'HRV_CVI': 'ECG/HRV', 'HRV_CSI_Modified': 'ECG/HRV', 'HRV_PIP': 'ECG/HRV', 'HRV_IALS': 'ECG/HRV', 'HRV_PSS': 'ECG/HRV', 'HRV_PAS': 'ECG/HRV', 'HRV_GI': 'ECG/HRV', 'HRV_SI': 'ECG/HRV', 'HRV_AI': 'ECG/HRV', 'HRV_PI': 'ECG/HRV', 'HRV_C1d': 'ECG/HRV', 'HRV_C1a': 'ECG/HRV', 'HRV_SD1d': 'ECG/HRV', 'HRV_SD1a': 'ECG/HRV', 'HRV_C2d': 'ECG/HRV', 'HRV_C2a': 'ECG/HRV', 'HRV_SD2d': 'ECG/HRV', 'HRV_SD2a': 'ECG/HRV', 'HRV_Cd': 'ECG/HRV', 'HRV_Ca': 'ECG/HRV', 'HRV_SDNNd': 'ECG/HRV', 'HRV_SDNNa': 'ECG/HRV', 'HRV_DFA_alpha1': 'ECG/HRV', 'HRV_MFDFA_alpha1_Width': 'ECG/HRV', 'HRV_MFDFA_alpha1_Peak': 'ECG/HRV', 'HRV_MFDFA_alpha1_Mean': 'ECG/HRV', 'HRV_MFDFA_alpha1_Max': 'ECG/HRV', 'HRV_MFDFA_alpha1_Delta': 'ECG/HRV', 'HRV_MFDFA_alpha1_Asymmetry': 'ECG/HRV', 'HRV_MFDFA_alpha1_Fluctuation': 'ECG/HRV', 'HRV_MFDFA_alpha1_Increment': 'ECG/HRV', 'HRV_DFA_alpha2': 'ECG/HRV', 'HRV_MFDFA_alpha2_Width': 'ECG/HRV', 'HRV_MFDFA_alpha2_Peak': 'ECG/HRV', 'HRV_MFDFA_alpha2_Mean': 'ECG/HRV', 'HRV_MFDFA_alpha2_Max': 'ECG/HRV', 'HRV_MFDFA_alpha2_Delta': 'ECG/HRV', 'HRV_MFDFA_alpha2_Asymmetry': 'ECG/HRV', 'HRV_MFDFA_alpha2_Fluctuation': 'ECG/HRV', 'HRV_MFDFA_alpha2_Increment': 'ECG/HRV', 'HRV_ApEn': 'ECG/HRV', 'HRV_SampEn': 'ECG/HRV', 'HRV_ShanEn': 'ECG/HRV', 'HRV_FuzzyEn': 'ECG/HRV', 'HRV_MSEn': 'ECG/HRV', 'HRV_CMSEn': 'ECG/HRV', 'HRV_RCMSEn': 'ECG/HRV', 'HRV_CD': 'ECG/HRV', 'HRV_HFD': 'ECG/HRV', 'HRV_KFD': 'ECG/HRV', 'HRV_LZC': 'ECG/HRV', 'scr_number_of_peaks': 'EDA', 'scr_mean_amplitude': 'EDA', 'scr_mean_rise_time': 'EDA', 'scr_mean_recovery_time': 'EDA', 'scl_mean': 'EDA', 'scl_std': 'EDA', 'scl_min': 'EDA', 'scl_max': 'EDA', 'phasic_mean': 'EDA', 'phasic_std': 'EDA', 'phasic_min': 'EDA', 'phasic_max': 'EDA', 'ppg_heart_rate_mean': 'PPG', 'ppg_hrv_rmssd': 'PPG', 'ppg_amplitude_mean': 'PPG', 'ppg_amplitude_std': 'PPG', 'ppg_peak_count': 'PPG', 'ppg_peak_amplitude_mean': 'PPG', 'ppg_peak_interval_mean': 'PPG', 'flexor_mean_amplitude': 'EMG', 'flexor_rms': 'EMG', 'flexor_std_deviation': 'EMG', 'flexor_median_amplitude': 'EMG', 'flexor_mad': 'EMG', 'flexor_waveform_length': 'EMG', 'flexor_zero_crossings': 'EMG', 'flexor_slope_sign_changes': 'EMG', 'flexor_total_power': 'EMG', 'flexor_mean_frequency': 'EMG', 'flexor_median_frequency': 'EMG', 'flexor_spectral_entropy': 'EMG', 'flexor_spectral_edge_frequency': 'EMG', 'extensor_mean_amplitude': 'EMG', 'extensor_rms': 'EMG', 'extensor_std_deviation': 'EMG', 'extensor_median_amplitude': 'EMG', 'extensor_mad': 'EMG', 'extensor_waveform_length': 'EMG', 'extensor_zero_crossings': 'EMG', 'extensor_slope_sign_changes': 'EMG', 'extensor_total_power': 'EMG', 'extensor_mean_frequency': 'EMG', 'extensor_median_frequency': 'EMG', 'extensor_spectral_entropy': 'EMG', 'extensor_spectral_edge_frequency': 'EMG', 'overall_gaze_entropy_LX': 'Eye Tracking', 'psd_max_LX': 'Eye Tracking', 'psd_freq_of_max_LX': 'Eye Tracking', 'overall_gaze_entropy_LY': 'Eye Tracking', 'psd_max_LY': 'Eye Tracking', 'psd_freq_of_max_LY': 'Eye Tracking', 'overall_gaze_entropy_LZ': 'Eye Tracking', 'psd_max_LZ': 'Eye Tracking', 'psd_freq_of_max_LZ': 'Eye Tracking', 'overall_gaze_entropy_RX': 'Eye Tracking', 'psd_max_RX': 'Eye Tracking', 'psd_freq_of_max_RX': 'Eye Tracking', 'overall_gaze_entropy_RY': 'Eye Tracking', 'psd_max_RY': 'Eye Tracking', 'psd_freq_of_max_RY': 'Eye Tracking', 'overall_gaze_entropy_RZ': 'Eye Tracking', 'psd_max_RZ': 'Eye Tracking', 'psd_freq_of_max_RZ': 'Eye Tracking', 'eyes_closed_fraction_L': 'Eye Tracking', 'eyes_closed_fraction_R': 'Eye Tracking', 'pupil_diam_mean_L': 'Eye Tracking', 'pupil_diam_stdev_L': 'Eye Tracking', 'pupil_diam_skew_L': 'Eye Tracking', 'pupil_diam_kurt_L': 'Eye Tracking', 'pupil_diam_mean_R': 'Eye Tracking', 'pupil_diam_stdev_R': 'Eye Tracking', 'pupil_diam_skew_R': 'Eye Tracking', 'pupil_diam_kurt_R': 'Eye Tracking', 'fix_dur_mean': 'Eye Tracking', 'fix_dur_stdev': 'Eye Tracking', 'fix_dur_skew': 'Eye Tracking', 'fix_dur_kurt': 'Eye Tracking', 'fix_density_mean': 'Eye Tracking', 'fix_density_stdev': 'Eye Tracking', 'fix_density_skew': 'Eye Tracking', 'fix_density_kurt': 'Eye Tracking', 'sac_main_seq_mean': 'Eye Tracking', 'sac_main_seq_stdev': 'Eye Tracking', 'sac_peak_vel_mean': 'Eye Tracking', 'sac_peak_vel_stdev': 'Eye Tracking', 'accelerometry_forearm_r_x_mps2_mean': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_median': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_std': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_max': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_min': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_range': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_skewness': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_kurtosis': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_rms': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_sma': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_spectral_entropy': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_spectral_flux': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_spectral_centroid': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_low_freq_energy': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_mid_freq_energy': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_high_freq_energy': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_wavelet_energy_level_1': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_wavelet_entropy_level_1': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_wavelet_energy_level_2': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_wavelet_entropy_level_2': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_wavelet_energy_level_3': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_wavelet_entropy_level_3': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_wavelet_energy_level_4': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_wavelet_entropy_level_4': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_wavelet_energy_level_5': 'Forearm Accel.', 'accelerometry_forearm_r_x_mps2_wavelet_entropy_level_5': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_mean': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_median': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_std': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_max': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_min': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_range': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_skewness': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_kurtosis': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_rms': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_sma': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_spectral_entropy': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_spectral_flux': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_spectral_centroid': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_spectral_rolloff': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_low_freq_energy': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_mid_freq_energy': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_high_freq_energy': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_wavelet_energy_level_1': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_wavelet_entropy_level_1': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_wavelet_energy_level_2': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_wavelet_entropy_level_2': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_wavelet_energy_level_3': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_wavelet_entropy_level_3': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_wavelet_energy_level_4': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_wavelet_entropy_level_4': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_wavelet_energy_level_5': 'Forearm Accel.', 'accelerometry_forearm_r_y_mps2_wavelet_entropy_level_5': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_mean': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_median': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_std': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_max': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_min': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_range': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_skewness': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_kurtosis': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_rms': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_sma': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_spectral_entropy': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_spectral_flux': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_spectral_centroid': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_spectral_rolloff': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_low_freq_energy': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_mid_freq_energy': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_high_freq_energy': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_wavelet_energy_level_1': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_wavelet_entropy_level_1': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_wavelet_energy_level_2': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_wavelet_entropy_level_2': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_wavelet_energy_level_3': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_wavelet_entropy_level_3': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_wavelet_energy_level_4': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_wavelet_entropy_level_4': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_wavelet_energy_level_5': 'Forearm Accel.', 'accelerometry_forearm_r_z_mps2_wavelet_entropy_level_5': 'Forearm Accel.', 'forearm_magnitude_mean_x': 'Forearm Accel.', 'forearm_magnitude_std_x': 'Forearm Accel.', 'forearm_magnitude_max_x': 'Forearm Accel.', 'forearm_magnitude_min_x': 'Forearm Accel.', 'forearm_magnitude_range_x': 'Forearm Accel.', 'forearm_magnitude_skewness_x': 'Forearm Accel.', 'forearm_magnitude_kurtosis_x': 'Forearm Accel.', 'forearm_magnitude_rms_x': 'Forearm Accel.', 'forearm_magnitude_sma_x': 'Forearm Accel.', 'forearm_magnitude_spectral_entropy_x': 'Forearm Accel.', 'forearm_magnitude_spectral_flux_x': 'Forearm Accel.', 'forearm_magnitude_spectral_centroid_x': 'Forearm Accel.', 'forearm_magnitude_low_freq_energy_x': 'Forearm Accel.', 'forearm_magnitude_mid_freq_energy_x': 'Forearm Accel.', 'forearm_magnitude_high_freq_energy_x': 'Forearm Accel.', 'forearm_magnitude_wavelet_energy_level_1_x': 'Forearm Accel.', 'forearm_magnitude_wavelet_entropy_level_1_x': 'Forearm Accel.', 'forearm_magnitude_wavelet_energy_level_2_x': 'Forearm Accel.', 'forearm_magnitude_wavelet_entropy_level_2_x': 'Forearm Accel.', 'forearm_magnitude_wavelet_energy_level_3_x': 'Forearm Accel.', 'forearm_magnitude_wavelet_entropy_level_3_x': 'Forearm Accel.', 'forearm_magnitude_wavelet_energy_level_4_x': 'Forearm Accel.', 'forearm_magnitude_wavelet_entropy_level_4_x': 'Forearm Accel.', 'forearm_magnitude_wavelet_energy_level_5_x': 'Forearm Accel.', 'forearm_magnitude_wavelet_entropy_level_5_x': 'Forearm Accel.', 'respiration_rate_x': 'Respiration', 'respiration_rate_variability_x': 'Respiration', 'average_peak_interval': 'Respiration', 'rms_respiration_x': 'Respiration', 'total_power_x': 'Respiration', 'total_wavelet_energy_x': 'Respiration', 'signal_entropy_x': 'Respiration', 'spectral_entropy_x': 'Respiration', 'spectral_centroid_x': 'Respiration', 'peak_frequency_x': 'Respiration', 'respiration_rate_y': 'Respiration', 'respiration_rate_variability_y': 'Respiration', 'inhalation_duration': 'Respiration', 'exhalation_duration': 'Respiration', 'average_tidal_volume': 'Respiration', 'minute_ventilation': 'Respiration', 'duty_cycle': 'Respiration', 'peak_amplitude': 'Respiration', 'rms_respiration_y': 'Respiration', 'total_power_y': 'Respiration', 'total_wavelet_energy_y': 'Respiration', 'signal_entropy_y': 'Respiration', 'spectral_entropy_y': 'Respiration', 'spectral_centroid_y': 'Respiration', 'peak_frequency_y': 'Respiration', 'rmssd': 'Respiration', 'iqr_bbi': 'Respiration', 'resp_skewness': 'Respiration', 'resp_kurtosis': 'Respiration', 'accelerometry_torso_x_mps2_mean': 'Torso Accel.', 'accelerometry_torso_x_mps2_median': 'Torso Accel.', 'accelerometry_torso_x_mps2_std': 'Torso Accel.', 'accelerometry_torso_x_mps2_max': 'Torso Accel.', 'accelerometry_torso_x_mps2_min': 'Torso Accel.', 'accelerometry_torso_x_mps2_range': 'Torso Accel.', 'accelerometry_torso_x_mps2_skewness': 'Torso Accel.', 'accelerometry_torso_x_mps2_kurtosis': 'Torso Accel.', 'accelerometry_torso_x_mps2_rms': 'Torso Accel.', 'accelerometry_torso_x_mps2_sma': 'Torso Accel.', 'accelerometry_torso_x_mps2_spectral_entropy': 'Torso Accel.', 'accelerometry_torso_x_mps2_spectral_flux': 'Torso Accel.', 'accelerometry_torso_x_mps2_spectral_centroid': 'Torso Accel.', 'accelerometry_torso_x_mps2_low_freq_energy': 'Torso Accel.', 'accelerometry_torso_x_mps2_mid_freq_energy': 'Torso Accel.', 'accelerometry_torso_x_mps2_high_freq_energy': 'Torso Accel.', 'accelerometry_torso_x_mps2_wavelet_energy_level_1': 'Torso Accel.', 'accelerometry_torso_x_mps2_wavelet_entropy_level_1': 'Torso Accel.', 'accelerometry_torso_x_mps2_wavelet_energy_level_2': 'Torso Accel.', 'accelerometry_torso_x_mps2_wavelet_entropy_level_2': 'Torso Accel.', 'accelerometry_torso_x_mps2_wavelet_energy_level_3': 'Torso Accel.', 'accelerometry_torso_x_mps2_wavelet_entropy_level_3': 'Torso Accel.', 'accelerometry_torso_x_mps2_wavelet_energy_level_4': 'Torso Accel.', 'accelerometry_torso_x_mps2_wavelet_entropy_level_4': 'Torso Accel.', 'accelerometry_torso_x_mps2_wavelet_energy_level_5': 'Torso Accel.', 'accelerometry_torso_x_mps2_wavelet_entropy_level_5': 'Torso Accel.', 'accelerometry_torso_y_mps2_mean': 'Torso Accel.', 'accelerometry_torso_y_mps2_median': 'Torso Accel.', 'accelerometry_torso_y_mps2_std': 'Torso Accel.', 'accelerometry_torso_y_mps2_max': 'Torso Accel.', 'accelerometry_torso_y_mps2_min': 'Torso Accel.', 'accelerometry_torso_y_mps2_range': 'Torso Accel.', 'accelerometry_torso_y_mps2_skewness': 'Torso Accel.', 'accelerometry_torso_y_mps2_kurtosis': 'Torso Accel.', 'accelerometry_torso_y_mps2_rms': 'Torso Accel.', 'accelerometry_torso_y_mps2_sma': 'Torso Accel.', 'accelerometry_torso_y_mps2_spectral_entropy': 'Torso Accel.', 'accelerometry_torso_y_mps2_spectral_flux': 'Torso Accel.', 'accelerometry_torso_y_mps2_spectral_centroid': 'Torso Accel.', 'accelerometry_torso_y_mps2_low_freq_energy': 'Torso Accel.', 'accelerometry_torso_y_mps2_mid_freq_energy': 'Torso Accel.', 'accelerometry_torso_y_mps2_high_freq_energy': 'Torso Accel.', 'accelerometry_torso_y_mps2_wavelet_energy_level_1': 'Torso Accel.', 'accelerometry_torso_y_mps2_wavelet_entropy_level_1': 'Torso Accel.', 'accelerometry_torso_y_mps2_wavelet_energy_level_2': 'Torso Accel.', 'accelerometry_torso_y_mps2_wavelet_entropy_level_2': 'Torso Accel.', 'accelerometry_torso_y_mps2_wavelet_energy_level_3': 'Torso Accel.', 'accelerometry_torso_y_mps2_wavelet_entropy_level_3': 'Torso Accel.', 'accelerometry_torso_y_mps2_wavelet_energy_level_4': 'Torso Accel.', 'accelerometry_torso_y_mps2_wavelet_entropy_level_4': 'Torso Accel.', 'accelerometry_torso_y_mps2_wavelet_energy_level_5': 'Torso Accel.', 'accelerometry_torso_y_mps2_wavelet_entropy_level_5': 'Torso Accel.', 'accelerometry_torso_z_mps2_mean': 'Torso Accel.', 'accelerometry_torso_z_mps2_median': 'Torso Accel.', 'accelerometry_torso_z_mps2_std': 'Torso Accel.', 'accelerometry_torso_z_mps2_max': 'Torso Accel.', 'accelerometry_torso_z_mps2_min': 'Torso Accel.', 'accelerometry_torso_z_mps2_range': 'Torso Accel.', 'accelerometry_torso_z_mps2_skewness': 'Torso Accel.', 'accelerometry_torso_z_mps2_kurtosis': 'Torso Accel.', 'accelerometry_torso_z_mps2_rms': 'Torso Accel.', 'accelerometry_torso_z_mps2_sma': 'Torso Accel.', 'accelerometry_torso_z_mps2_spectral_entropy': 'Torso Accel.', 'accelerometry_torso_z_mps2_spectral_flux': 'Torso Accel.', 'accelerometry_torso_z_mps2_spectral_centroid': 'Torso Accel.', 'accelerometry_torso_z_mps2_low_freq_energy': 'Torso Accel.', 'accelerometry_torso_z_mps2_mid_freq_energy': 'Torso Accel.', 'accelerometry_torso_z_mps2_high_freq_energy': 'Torso Accel.', 'accelerometry_torso_z_mps2_wavelet_energy_level_1': 'Torso Accel.', 'accelerometry_torso_z_mps2_wavelet_entropy_level_1': 'Torso Accel.', 'accelerometry_torso_z_mps2_wavelet_energy_level_2': 'Torso Accel.', 'accelerometry_torso_z_mps2_wavelet_entropy_level_2': 'Torso Accel.', 'accelerometry_torso_z_mps2_wavelet_energy_level_3': 'Torso Accel.', 'accelerometry_torso_z_mps2_wavelet_entropy_level_3': 'Torso Accel.', 'accelerometry_torso_z_mps2_wavelet_energy_level_4': 'Torso Accel.', 'accelerometry_torso_z_mps2_wavelet_entropy_level_4': 'Torso Accel.', 'accelerometry_torso_z_mps2_wavelet_energy_level_5': 'Torso Accel.', 'accelerometry_torso_z_mps2_wavelet_entropy_level_5': 'Torso Accel.', 'torso_magnitude_mean_y': 'Torso Accel.', 'torso_magnitude_std_y': 'Torso Accel.', 'torso_magnitude_max_y': 'Torso Accel.', 'torso_magnitude_min_y': 'Torso Accel.', 'torso_magnitude_range_y': 'Torso Accel.', 'torso_magnitude_skewness_y': 'Torso Accel.', 'torso_magnitude_kurtosis_y': 'Torso Accel.', 'torso_magnitude_rms_y': 'Torso Accel.', 'torso_magnitude_sma_y': 'Torso Accel.', 'torso_magnitude_spectral_entropy_y': 'Torso Accel.', 'torso_magnitude_spectral_flux_y': 'Torso Accel.', 'torso_magnitude_spectral_centroid_y': 'Torso Accel.', 'torso_magnitude_low_freq_energy_y': 'Torso Accel.', 'torso_magnitude_mid_freq_energy_y': 'Torso Accel.', 'torso_magnitude_high_freq_energy_y': 'Torso Accel.', 'torso_magnitude_wavelet_energy_level_1_y': 'Torso Accel.', 'torso_magnitude_wavelet_entropy_level_1_y': 'Torso Accel.', 'torso_magnitude_wavelet_energy_level_2_y': 'Torso Accel.', 'torso_magnitude_wavelet_entropy_level_2_y': 'Torso Accel.', 'torso_magnitude_wavelet_energy_level_3_y': 'Torso Accel.', 'torso_magnitude_wavelet_entropy_level_3_y': 'Torso Accel.', 'torso_magnitude_wavelet_energy_level_4_y': 'Torso Accel.', 'torso_magnitude_wavelet_entropy_level_4_y': 'Torso Accel.', 'torso_magnitude_wavelet_energy_level_5_y': 'Torso Accel.', 'torso_magnitude_wavelet_entropy_level_5_y': 'Torso Accel.', 'ang_vel_mean': 'Head Movement', 'ang_vel_std': 'Head Movement', 'ang_vel_max': 'Head Movement', 'ang_acc_mean': 'Head Movement', 'ang_acc_std': 'Head Movement', 'ang_jerk_mean': 'Head Movement', 'motion_smoothness': 'Head Movement', 'angular_speed_mean': 'Head Movement', 'angular_speed_std': 'Head Movement', 'fixation_duration_total': 'Eye Tracking', 'fixation_mean': 'Eye Tracking', 'fixation_std': 'Eye Tracking', 'scan_frequency': 'Eye Tracking', 'scan_amplitude': 'Eye Tracking', 'scan_entropy': 'Eye Tracking', 'dwell_cluster_variance': 'Eye Tracking', 'yaw_skewness': 'Head Movement', 'yaw_kurtosis': 'Head Movement', 'pitch_variance': 'Head Movement', 'roll_variance': 'Head Movement', 'head_stability_index': 'Head Movement', 'dominant_frequency': 'Head Movement', 'spectral_entropy': 'Head Movement', 'spectral_centroid': 'Head Movement', 'spectral_spread': 'Head Movement', 'band_power_low': 'Head Movement', 'band_power_mid': 'Head Movement', 'band_power_high': 'Head Movement', 'trajectory_speed_mean': 'Head Movement', 'trajectory_speed_std': 'Head Movement', 'trajectory_curvature_mean': 'Head Movement', 'trajectory_tortuosity': 'Head Movement', 'head_displacement_magnitude': 'Head Movement', 'vertical_scan_amplitude': 'Eye Tracking', 'lateral_scan_amplitude': 'Eye Tracking', 'forward_scan_amplitude': 'Eye Tracking', 'scanpath_entropy': 'Eye Tracking'}
REFERENCE_FOLD_DIGESTS = ('54de4d6021b3c945c60aaa3b601ec4f272d09dce5b24d4eab8c124a2dfff583c', '6c977259f7428046bb74c7fe76853e149f537231c949c4538927ea6e94b3c063', 'b3cf9a1ad62eaaee4d6d225d68e5186df8b76a91956ff6a67cb13ba0354b96e3', '5de306d64767a1340c834dff85ce14dc42f4ac981d4b935de68b3fcc5d50f36b', '2df8078880e14079929f4cf91d5a7fcae7f828d69566abf7a3d0e858b603d25d')
REFERENCE_ROW_KEYS_SHA256 = '8e0bafed96d765aa51a793b3b895cd5f0255cb993211c79bf335ebb22f998edb'
REFERENCE_PROVENANCE = {"split_validation": "SHA-256 of canonical per-fold assignments"}

MODALITIES = ("ECG/HRV", "EDA", "PPG", "EMG", "Respiration", "Eye Tracking",
              "Forearm Accel.", "Torso Accel.", "Head Movement")
FEATURES = tuple(FEATURE_MODALITIES)
SENSOR_COLUMNS = {m: [i for i, f in enumerate(FEATURES) if FEATURE_MODALITIES[f] == m]
                  for m in MODALITIES}
EXPECTED_COUNTS = (86, 12, 7, 26, 29, 51, 105, 103, 26)
assert tuple(map(len, SENSOR_COLUMNS.values())) == EXPECTED_COUNTS
assert len(FEATURES) == 445 and not (set(FEATURES) & set(META))


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def digest(value):
    return hashlib.sha256(json.dumps(clean_json(value), sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(clean_json(value), f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def atomic_csv(path, records):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    frame.to_csv(temp, index=False, float_format="%.17g")
    os.replace(temp, path)


def versions():
    names = ["numpy", "scipy", "pandas", "scikit-learn", "xgboost", "optuna",
             "matplotlib", "openpyxl", "threadpoolctl", "joblib", "tabulate"]
    return {"python": platform.python_version(), **{n: importlib.metadata.version(n) for n in names}}


def seed_for(*parts):
    return int(digest(parts)[:8], 16) % (2**31 - 1)


@contextmanager
def run_lock(folder):
    """Kernel lock survives no process: crashes release it automatically."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f = (folder / ".run.lock").open("a+b")
    f.seek(0, 2)
    if f.tell() == 0:
        f.write(b"0")
        f.flush()
    f.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, BlockingIOError) as exc:
        f.close()
        raise RuntimeError("Output is locked by another process.") from exc
    try:
        yield
    finally:
        f.seek(0)
        if os.name == "nt":
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()


class StageStore:
    """Only load trusted, locally generated checkpoints after hash verification."""
    def __init__(self, folder, identity):
        self.folder = Path(folder) / "stages"
        self.folder.mkdir(exist_ok=True)
        self.identity = identity
        self.reused = 0
        self.created = 0

    def get(self, kind, key, compute):
        token = digest({"identity": self.identity, "kind": kind, "key": key})
        path = self.folder / (kind + "_" + token[:24] + ".joblib")
        receipt = path.with_suffix(".json")
        if receipt.exists():
            meta = json.loads(receipt.read_text(encoding="utf-8"))
            if meta["token"] != token or not path.exists() or sha256(path) != meta["sha256"]:
                raise RuntimeError(f"Corrupt completed stage: {path.name}; refusing reuse.")
            self.reused += 1
            return joblib.load(path)
        result = compute()
        temp = path.with_suffix(".tmp")
        joblib.dump(result, temp, compress=3)
        with temp.open("r+b") as f:
            os.fsync(f.fileno())
        os.replace(temp, path)
        atomic_json(receipt, {"token": token, "sha256": sha256(path), "kind": kind, "key": key})
        self.created += 1
        return result


def configuration(synthetic=False):
    return dict(version=VERSION, seed=20261012, outer_folds=2 if synthetic else 5,
                inner_folds=2 if synthetic else 4, calibration_folds=2 if synthetic else 3,
                tuning_folds=2 if synthetic else 3,
                tpe_trials={f: 1 if synthetic else 8 for f in FAMILIES},
                tpe_startup_trials=3, population=4 if synthetic else 32,
                generations=2 if synthetic else 20, tolerance=0.01, specificity_floor=0.70,
                pca_settings=PCA_SETTINGS, families=FAMILIES, methods=METHODS,
                synthetic=synthetic, threads=1, split_unit="individual_run",
                calibration="unweighted cross-fitted Platt sigmoid; separately tuned folds; one refit",
                tuning_objective="mean local validation balanced accuracy, raw classifier threshold",
                majority_score="0.0 if training novice majority, else 1.0; ties novice",
                svm_gamma="gamma_multiplier / fitted_dimension; multiplier 0.01..10 log",
                numerical_rank="SVD singular value > max(n,p)*float64_epsilon*largest",
                no_pca="retain all input columns including constant/imputed-zero columns",
                class_balancing="sample_weight=N/(2*n_class) once; no class/scale_pos weights",
                optimizer="embedded NSGA-II with categorical and real-variable operators",
                selection="within .01 of best inner BA, min dimensions, min logloss, key",
                search_space=search_space_description(synthetic),
                generation_convention="initial population counts as generation 1; duplicates cached",
                calibration_smoothing="Platt targets (n1+1)/(n1+2) and 1/(n0+2)",
                preprocessing="train medians; all-missing zero; standardized before all families",
                protocol_scope="held-out runs from familiar pilots; no participant independence")


def search_space_description(synthetic=False):
    return {"xgboost": {"n_estimators": [8, 8] if synthetic else [100, 400, 100],
                         "max_depth": [1, 3], "learning_rate_log": [0.015, 0.15],
                         "min_child_weight_log": [2, 32], "subsample": [0.7, 1.0],
                         "gamma": [0, 5], "reg_alpha_log": [1e-5, 10], "reg_lambda_log": [1, 100]},
            "random_forest": {"n_estimators": [8, 8] if synthetic else [200, 600, 100],
                                          "max_depth": [2, 8], "min_samples_leaf": [0.02, 0.15],
                                          "max_features": ["sqrt", 0.25, 0.5, 1.0]},
            "rbf_svm": {"C_log": [0.001, 10], "gamma_multiplier_log": [0.01, 10]}}


def read_recorded(source, sheet="data"):
    source = Path(source)
    if sha256(source) != SOURCE_SHA256:
        raise ValueError("Workbook SHA256 differs from the frozen recorded source.")
    book = openpyxl.load_workbook(source, read_only=True, data_only=True)
    try:
        header = list(next(book[sheet].iter_rows(values_only=True)))
    finally:
        book.close()
    if len(header) != len(set(header)) or any(x is None or x == "" for x in header):
        raise ValueError("Duplicate/blank source headers.")
    frame = pd.read_excel(source, sheet_name=sheet)
    for c in ("Subject", "run", "flight_hours", "level"):
        frame[c] = pd.to_numeric(frame[c], errors="raise")
        if not np.isfinite(frame[c]).all():
            raise ValueError(f"Nonfinite metadata: {c}")
    for c in ("Subject", "run"):
        if not np.equal(frame[c], np.floor(frame[c])).all():
            raise ValueError(f"Nonintegral identifiers: {c}")
        frame[c] = frame[c].astype(np.int64)
    if not frame.level.isin([1, 2, 3, 4]).all():
        raise ValueError("Invalid level metadata (never a predictor).")
    if frame.duplicated(["Subject", "run"]).any():
        raise ValueError("Duplicate Subject/run keys.")
    if (frame.flight_hours < 0).any() or not frame.groupby("Subject").flight_hours.nunique().eq(1).all():
        raise ValueError("Flight hours must be nonnegative and constant within pilot.")
    frame = frame.copy()
    frame["source_row"] = np.arange(len(frame))
    frame = frame.sort_values(["Subject", "run"], kind="stable").reset_index(drop=True)
    frame["row_id"] = np.arange(len(frame))
    missing = set(FEATURES) - set(frame)
    if missing:
        raise ValueError(f"Missing sensor features: {sorted(missing)}")
    X = frame[list(FEATURES)].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    y = frame.flight_hours.ge(1000).to_numpy(dtype=int)
    counts = frame.groupby("Subject").size()
    pilot_labels = frame.groupby("Subject").flight_hours.first().ge(1000)
    if (len(frame), len(counts), int(y.sum()), int(pilot_labels.sum())) != (419, 35, 132, 11):
        raise ValueError("Recorded cohort size or labels differ from the reference cohort.")
    if sorted(counts.tolist()) != [11] + [12] * 34:
        raise ValueError("Recorded runs per pilot differ from source specification.")
    if digest(frame[["Subject", "run"]].values.tolist()) != REFERENCE_ROW_KEYS_SHA256:
        raise ValueError("Canonical identifier ordering differs from the reference.")
    audit = dict(rows=len(frame), pilots=len(counts), novice_runs=int((y == 0).sum()),
                 expert_runs=int(y.sum()), novice_pilots=int((~pilot_labels).sum()),
                 expert_pilots=int(pilot_labels.sum()), sensor_features=445,
                 modalities=dict(zip(MODALITIES, EXPECTED_COUNTS)),
                 nonfinite_cells=int((~np.isfinite(X)).sum()),
                 all_missing=[FEATURES[i] for i in np.flatnonzero((~np.isfinite(X)).all(axis=0))],
                 ignored_columns=[c for c in frame if c not in FEATURES])
    return frame, X, y, SENSOR_COLUMNS, audit


def stratified_indices(y, folds, seed):
    if np.bincount(y, minlength=2).min() < folds:
        raise ValueError(f"Insufficient class counts for {folds} stratified folds; no silent fold reduction.")
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    if not np.array_equal(np.sort(np.concatenate([b for a, b in splits])), np.arange(len(y))):
        raise AssertionError("Validation membership is not a partition.")
    return splits


def make_plan(frame, y, cfg):
    result = []
    for fold, (train, test) in enumerate(stratified_indices(y, cfg["outer_folds"], cfg["seed"]), 1):
        inner = [{"train": train[a].tolist(), "validation": train[b].tolist()}
                 for a, b in stratified_indices(y[train], cfg["inner_folds"], cfg["seed"] + fold * 1000)]
        item = dict(fold=fold, train=train.tolist(), test=test.tolist(), inner=inner)
        if not cfg["synthetic"] and digest(item) != REFERENCE_FOLD_DIGESTS[fold - 1]:
            raise ValueError(f"Exact reference outer/inner membership mismatch in fold {fold}.")
        for inn in inner:
            # Check class feasibility all the way down without fitting.
            for a, b in stratified_indices(y[inn["train"]], cfg["calibration_folds"], 0):
                stratified_indices(y[np.asarray(inn["train"])[a]], cfg["tuning_folds"], 0)
        result.append(item)
    return result


def synthetic_data():
    rng = np.random.default_rng(20261014)
    subjects = np.repeat(np.arange(16), 6)
    y = (subjects >= 11).astype(int)
    latent = rng.normal(size=(96, 9)) + y[:, None] * 0.6
    X = np.column_stack([latent[:, [i]] + rng.normal(scale=.5, size=(96, 3)) for i in range(9)])
    X[rng.random(X.shape) < .015] = np.nan
    X[:, 1] = 2.0
    X[:, 2] = np.nan
    X[0, 8] = np.inf
    frame = pd.DataFrame(dict(row_id=np.arange(96), source_row=np.arange(96), Subject=subjects,
                              run=np.tile(np.arange(1, 7), 16), flight_hours=np.where(y, 1500, 500)))
    cols = {m: list(range(i * 3, i * 3 + 3)) for i, m in enumerate(MODALITIES)}
    return frame, X, y, cols, dict(rows=96, pilots=16, sensor_features=27,
                                  synthetic=True, note="SIMULATION ONLY; never study findings")


def fit_preprocessor(X, setting):
    values = np.where(np.isfinite(X), X, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        medians = np.nanmedian(values, axis=0)
    missing = ~np.isfinite(medians)
    medians[missing] = 0.0
    filled = np.where(np.isfinite(X), X, medians)
    mean = filled.mean(axis=0)
    constant = np.ptp(filled, axis=0) == 0
    scale = filled.std(axis=0)
    scale[constant | (scale == 0)] = 1.0
    Z = (filled - mean) / scale
    if not np.isfinite(Z).all():
        raise ValueError("Overflow/nonfinite values in standardization.")
    state = dict(medians=medians, mean=mean, scale=scale, setting=setting,
                 all_missing=np.flatnonzero(missing).tolist(), constant=np.flatnonzero(constant).tolist(),
                 original_features=X.shape[1], active_features=int((~constant).sum()),
                 numerical_rank=None, components=X.shape[1], achieved_variance=float((~constant).any()),
                 loadings=None)
    if setting is not None:
        # Full SVD: deterministic signs; center standardized values again for numerical stability.
        center = Z.mean(axis=0)
        _, singular, vt = np.linalg.svd(Z - center, full_matrices=False)
        cutoff = max(Z.shape) * np.finfo(float).eps * (singular[0] if len(singular) else 0)
        rank = int(np.sum(singular > cutoff))
        state["numerical_rank"] = rank
        total = np.sum(singular ** 2)
        if rank == 0:
            k, variance = 0, 0.0
        else:
            cumulative = np.cumsum(singular ** 2) / total
            k = min(int(np.searchsorted(cumulative, setting) + 1), rank)
            variance = float(min(1.0, cumulative[k - 1]))
        loadings = vt[:k].copy()
        for row in loadings:
            if row[np.argmax(np.abs(row))] < 0:
                row *= -1
        state.update(components=k, achieved_variance=variance, loadings=loadings, pca_center=center)
    return state


def apply_preprocessor(X, state):
    Z = (np.where(np.isfinite(X), X, state["medians"]) - state["mean"]) / state["scale"]
    if state["loadings"] is not None:
        Z = (Z - state["pca_center"]) @ state["loadings"].T
    if not np.isfinite(Z).all():
        raise ValueError("Nonfinite transformed features.")
    return Z


def initial_params(family, synthetic):
    if family == "xgboost":
        return dict(n_estimators=8 if synthetic else 200, max_depth=2, learning_rate=.05,
                    min_child_weight=8, subsample=.85, gamma=.5, reg_alpha=.01, reg_lambda=10.)
    if family == "random_forest":
        return dict(n_estimators=8 if synthetic else 300, max_depth=4,
                    min_samples_leaf=.05, max_features="sqrt")
    if family == "rbf_svm":
        return dict(C=1., gamma_multiplier=1.)
    raise ValueError(f"Unsupported classifier family: {family}")


def suggest_params(trial, family, synthetic):
    if family == "xgboost":
        return dict(n_estimators=trial.suggest_int("n_estimators", 8, 8) if synthetic else
                    trial.suggest_int("n_estimators", 100, 400, step=100),
                    max_depth=trial.suggest_int("max_depth", 1, 3),
                    learning_rate=trial.suggest_float("learning_rate", .015, .15, log=True),
                    min_child_weight=trial.suggest_float("min_child_weight", 2, 32, log=True),
                    subsample=trial.suggest_float("subsample", .7, 1), gamma=trial.suggest_float("gamma", 0, 5),
                    reg_alpha=trial.suggest_float("reg_alpha", 1e-5, 10, log=True),
                    reg_lambda=trial.suggest_float("reg_lambda", 1, 100, log=True))
    if family == "random_forest":
        return dict(n_estimators=trial.suggest_int("n_estimators", 8, 8) if synthetic else
                    trial.suggest_int("n_estimators", 200, 600, step=100),
                    max_depth=trial.suggest_int("max_depth", 2, 8),
                    min_samples_leaf=trial.suggest_float("min_samples_leaf", .02, .15),
                    max_features=trial.suggest_categorical("max_features", ["sqrt", .25, .5, 1.]))
    if family == "rbf_svm":
        return dict(C=trial.suggest_float("C", .001, 10, log=True),
                    gamma_multiplier=trial.suggest_float("gamma_multiplier", .01, 10, log=True))
    raise ValueError(f"Unsupported classifier family: {family}")


def make_estimator(family, params, seed, dimension):
    params = dict(params)
    if family == "xgboost":
        return XGBClassifier(**params, objective="binary:logistic", tree_method="hist",
                             eval_metric="logloss", random_state=seed, n_jobs=1, verbosity=0,
                             scale_pos_weight=1.0, colsample_bytree=1.0)
    if family == "random_forest":
        return RandomForestClassifier(**params, bootstrap=True, class_weight=None,
                   random_state=seed, n_jobs=1)
    if family != "rbf_svm":
        raise ValueError(f"Unsupported classifier family: {family}")
    multiplier = params.pop("gamma_multiplier")
    return SVC(**params, gamma=multiplier / max(dimension, 1), kernel="rbf", class_weight=None,
               cache_size=256, tol=1e-4, random_state=seed)


def fit_base(X, y, setting, family, params, seed, context, train_rows, predict_rows):
    if set(train_rows) & set(predict_rows):
        raise AssertionError("Leakage: fitting and held-out row IDs overlap.")
    state = fit_preprocessor(X, setting)
    Z = apply_preprocessor(X, state)
    model = None
    if state["active_features"] and Z.shape[1]:
        model = make_estimator(family, params, seed, Z.shape[1])
        class_counts = np.bincount(y, minlength=2)
        if class_counts.min() == 0:
            raise ValueError("Single-class base training partition.")
        weights = len(y) / (2. * class_counts[y])
        with warnings.catch_warnings(), threadpool_limits(1):
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(Z, y, sample_weight=weights)
    record = dict(context=context, family=family, setting="none" if setting is None else setting,
                  seed=seed, train_rows=digest(train_rows), predict_rows=digest(predict_rows),
                  train_n=len(train_rows), predict_n=len(predict_rows), train_experts=int(y.sum()),
                  components=state["components"], achieved_variance=state["achieved_variance"],
                  numerical_rank=state["numerical_rank"], original_features=X.shape[1],
                  all_missing=json.dumps(state["all_missing"]), constant=json.dumps(state["constant"]),
                  degenerate=model is None, hyperparameters=json.dumps(params, sort_keys=True))
    return dict(state=state, model=model, family=family, prevalence=float(y.mean())), record


def raw_scores(base, X):
    if base["model"] is None:
        return np.full(len(X), np.log(np.clip(base["prevalence"], 1e-12, 1-1e-12) /
                                      np.clip(1-base["prevalence"], 1e-12, 1-1e-12)))
    Z = apply_preprocessor(X, base["state"])
    if base["family"] == "rbf_svm":
        return np.asarray(base["model"].decision_function(Z), dtype=float)
    p = np.clip(np.asarray(base["model"].predict_proba(Z)[:, 1], dtype=np.float64), 1e-7, 1-1e-7)
    return np.log(p / (1-p))


def tune_and_refit(X, y, rows, excluded_rows, family, setting, cfg, seed, store, context):
    """Only supplied training rows/labels can reach the tuner. Exclusions are IDs."""
    if set(rows) & set(excluded_rows):
        raise AssertionError("Tuning scope includes protected rows.")
    key = dict(context=context, rows=rows, excluded=excluded_rows, family=family, setting=setting, seed=seed)
    def compute():
        records = []
        splits = stratified_indices(y, cfg["tuning_folds"], seed)
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=cfg["tpe_startup_trials"])
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.enqueue_trial(initial_params(family, cfg["synthetic"]))
        def objective(trial):
            params = suggest_params(trial, family, cfg["synthetic"])
            scores = []
            for k, (a, b) in enumerate(splits):
                # fit_base uses training-only preprocessing; saved audit includes each actual fit.
                base, record = fit_base(X[a], y[a], setting, family, params,
                                        seed_for(seed, k), f"{context}/trial{trial.number}/cv{k}",
                                        rows[a].tolist(), rows[b].tolist())
                records.append(record)
                scores.append(float(balanced_accuracy_score(y[b], raw_scores(base, X[b]) >= 0)))
            return float(np.mean(scores))
        study.optimize(objective, n_trials=cfg["tpe_trials"][family], n_jobs=1, show_progress_bar=False)
        best = sorted(study.trials, key=lambda t: (-t.value, t.number))[0]
        base, record = fit_base(X, y, setting, family, best.params, seed,
                                f"{context}/refit", rows.tolist(), list(excluded_rows))
        records.append(record)
        trials = [dict(number=t.number, value=t.value, params=t.params) for t in study.trials]
        return dict(base=base, records=records, params=best.params, trials=trials,
                    tune_rows=rows.tolist(), excluded_rows=list(excluded_rows))
    return store.get("tuned", key, compute)


def fit_sigmoid(scores, y):
    """Unweighted Platt likelihood on cross-fitted scores, with class-wise smoothing."""
    n0, n1 = np.bincount(y, minlength=2)
    if min(n0, n1) == 0:
        raise ValueError("Calibration requires both classes.")
    target = np.where(y, (n1+1)/(n1+2), 1/(n0+2))
    center = float(np.mean(scores))
    scale = float(np.std(scores))
    if scale < 1e-12:
        return dict(slope=0., intercept=float(np.log(y.mean()/(1-y.mean()))), center=center,
                    scale=1., status="constant_score_observed_prevalence")
    z = (scores-center)/scale
    def loss(beta):
        t = beta[0]*z + beta[1]
        residual = expit(t)-target
        return (float(np.mean(np.logaddexp(0, t)-target*t)),
                np.array([np.mean(residual*z), np.mean(residual)]))
    fit = minimize(loss, np.array([0., np.log(n1/n0)]), jac=True, method="BFGS",
                   options={"gtol": 1e-8, "maxiter": 2000})
    if not np.isfinite(fit.x).all() or np.linalg.norm(fit.jac) > 1e-5:
        raise RuntimeError(f"Sigmoid calibration failed: {fit.message}")
    return dict(slope=float(fit.x[0]), intercept=float(fit.x[1]), center=center, scale=scale,
                status="cross_fitted_unweighted_platt", gradient=float(np.linalg.norm(fit.jac)))


def predict_calibrated(fitted, X):
    if fitted["base"]["model"] is None:
        return np.full(len(X), fitted["base"]["prevalence"])
    s = fitted["sigmoid"]
    raw = np.asarray(raw_scores(fitted["base"], X), dtype=np.float64)
    p = expit(s["slope"] * (raw-s["center"])/s["scale"] + s["intercept"])
    if not np.isfinite(p).all():
        raise AssertionError("Invalid calibrated probabilities.")
    return np.clip(p, 1e-12, 1-1e-12)


def calibrated_branch(X, y, rows, prediction_X, prediction_rows, family, setting, cfg, seed, store, context):
    rows, prediction_rows = np.asarray(rows), np.asarray(prediction_rows)
    if np.intersect1d(rows, prediction_rows).size:
        raise AssertionError("Calibration prediction rows overlap training.")
    key = dict(context=context, rows=rows, prediction_rows=prediction_rows,
               family=family, setting=setting, seed=seed)
    def compute():
        start = time.perf_counter()
        raw = np.full(len(y), np.nan)
        records, audits, hyper = [], [], []
        for k, (a, b) in enumerate(stratified_indices(y, cfg["calibration_folds"], seed), 1):
            excluded = np.concatenate([rows[b], prediction_rows])
            tuned = tune_and_refit(X[a], y[a], rows[a], excluded, family, setting, cfg,
                                    seed_for(seed, "calibration", k), store, f"{context}/cal{k}")
            raw[b] = raw_scores(tuned["base"], X[b])
            records.extend(tuned["records"])
            audits.append(dict(context=f"{context}/cal{k}", train=rows[a].tolist(),
                               calibration_validation=rows[b].tolist(), protected=prediction_rows.tolist(),
                               tune_rows=tuned["tune_rows"]))
            hyper.append(dict(context=f"{context}/cal{k}", family=family, setting=setting,
                              params=tuned["params"], trials=tuned["trials"]))
        if not np.isfinite(raw).all():
            raise AssertionError("Incomplete calibration cross-fit.")
        sigmoid = fit_sigmoid(raw, y)
        tuned = tune_and_refit(X, y, rows, prediction_rows, family, setting, cfg,
                                seed_for(seed, "final"), store, f"{context}/full")
        records.extend(tuned["records"])
        hyper.append(dict(context=f"{context}/full", family=family, setting=setting,
                          params=tuned["params"], trials=tuned["trials"]))
        fitted = dict(base=tuned["base"], sigmoid=sigmoid)
        if fitted["base"]["model"] is None:
            sigmoid["status"] = "degenerate_final_representation_observed_prevalence"
        return dict(probabilities=predict_calibrated(fitted, prediction_X), fitted=fitted,
                    records=records, hyperparameters=hyper, audits=audits, rows=rows.tolist(),
                    prediction_rows=prediction_rows.tolist(), calibration_scores=raw,
                    calibration_labels=y, params=tuned["params"],
                    components=tuned["base"]["state"]["components"],
                    achieved_variance=tuned["base"]["state"]["achieved_variance"],
                    runtime_seconds=time.perf_counter()-start)
    return store.get("branch", key, compute)


def select_operating_threshold(y, probability, floor=.70):
    if len(np.unique(y)) != 2 or not np.isfinite(probability).all():
        raise ValueError("Threshold selection needs two classes and finite probabilities.")
    candidates = np.unique(np.r_[0.0, .5, probability, np.nextafter(max(probability), np.inf)])
    choices = []
    for threshold in candidates:
        label = probability >= threshold
        recall = float(label[y == 1].mean())
        specificity = float((~label[y == 0]).mean())
        if specificity + 1e-14 >= floor:
            choices.append(dict(threshold=float(threshold), recall=recall, specificity=specificity))
    if not choices:
        return dict(threshold=.5, recall=None, specificity=None, status="infeasible")
    chosen = min(choices, key=lambda x: (-x["recall"], -x["specificity"],
                                        abs(x["threshold"]-.5), -x["threshold"]))
    chosen["status"] = "degenerate_scores" if np.ptp(probability) < 1e-12 else "feasible"
    return chosen


def fuse_library(probabilities, candidate):
    settings = np.asarray(candidate["settings"], dtype=int)
    weights = np.asarray(candidate["weights"], dtype=float)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise AssertionError("Weights must lie on the probability simplex.")
    return probabilities[:, np.arange(9), settings] @ weights


def split_tables(frame, y, plan):
    counts, outer_rows, inner_rows = [], [], []
    for p in plan:
        a, b = np.asarray(p["train"]), np.asarray(p["test"])
        ga, gb = frame.Subject.to_numpy()[a], frame.Subject.to_numpy()[b]
        counts.append(dict(fold=p["fold"], train_runs=len(a), test_runs=len(b),
                           train_experts=int(y[a].sum()), test_experts=int(y[b].sum()),
                           train_novices=int((y[a] == 0).sum()), test_novices=int((y[b] == 0).sum()),
                           train_pilots=len(np.unique(ga)), test_pilots=len(np.unique(gb)),
                           shared_pilots=len(np.intersect1d(ga, gb)),
                           test_runs_from_shared_pilots=int(np.isin(gb, ga).sum())))
        for row in b:
            outer_rows.append(dict(row_id=int(row), source_row=int(frame.iloc[row].source_row),
                                   Subject=int(frame.iloc[row].Subject), run=int(frame.iloc[row].run),
                                   y=int(y[row]), fold=p["fold"]))
        for k, inn in enumerate(p["inner"], 1):
            for row in inn["validation"]:
                inner_rows.append(dict(row_id=row, outer_fold=p["fold"], inner_fold=k))
    return counts, outer_rows, inner_rows


def verify_stage_tree(folder):
    n = 0
    for receipt in sorted((Path(folder) / "stages").glob("*.json")):
        meta = json.loads(receipt.read_text(encoding="utf-8"))
        artifact = receipt.with_suffix(".joblib")
        if not artifact.exists() or sha256(artifact) != meta["sha256"]:
            raise RuntimeError(f"Completed stage hash mismatch: {artifact}")
        n += 1
    return n


def verify_completed(folder, identity=None):
    folder = Path(folder)
    path = folder / "COMPLETE.json"
    if not path.exists():
        raise RuntimeError("Run has not completed; use train --resume (or self-test --resume).")
    completed = json.loads(path.read_text(encoding="utf-8"))
    if identity is not None and completed["identity"] != identity:
        raise RuntimeError("Completed-run identity mismatch.")
    for name, expected in completed["files"].items():
        if not (folder / name).exists() or sha256(folder / name) != expected:
            raise RuntimeError(f"Output integrity mismatch: {name}")
    return completed


def run_experiment(folder, data, cfg, plan, manifest):
    folder = Path(folder)
    frame, X, y, columns, audit = data
    store = StageStore(folder, manifest["identity"])
    saved = {k: [] for k in ("predictions", "branch_predictions", "weights", "components", "budgets",
                             "search_candidates", "thresholds", "fit_records", "hyperparameters", "runtimes")}
    all_audits = []
    counts, outer_assignment, inner_assignment = split_tables(frame, y, plan)
    for name, table in (("split_counts", counts), ("outer_assignments", outer_assignment),
                        ("inner_assignments", inner_assignment)):
        atomic_csv(folder / (name + ".csv"), table)
    atomic_json(folder / "split_plan.json", plan)
    total_start = time.perf_counter()
    for p in plan:
        fold = p["fold"]
        train, test = np.asarray(p["train"]), np.asarray(p["test"])
        positions = {row: i for i, row in enumerate(train)}
        for family in FAMILIES:
            print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] fold {fold}/{cfg['outer_folds']} {family}: prediction library", flush=True)
            family_start = time.perf_counter()
            library = np.full((len(train), 9, 5), np.nan)
            early_library = np.full(len(train), np.nan)
            dimensions = np.zeros((9, 5, cfg["inner_folds"]))
            dimension_variance = np.zeros_like(dimensions)
            def receive(result, phase, modality, setting):
                saved["fit_records"].extend([dict(fold=fold, phase=phase, modality=modality, **r)
                                              for r in result["records"]])
                for h in result["hyperparameters"]:
                    saved["hyperparameters"].append(dict(fold=fold, phase=phase, modality=modality,
                         family=family, setting="none" if setting is None else setting,
                         context=h["context"], params=json.dumps(h["params"], sort_keys=True),
                         trials=json.dumps(h["trials"], sort_keys=True)))
                all_audits.extend(result["audits"])
                saved["runtimes"].append(dict(fold=fold, family=family, phase=phase, modality=modality,
                                              setting="none" if setting is None else setting,
                                              runtime_seconds=result["runtime_seconds"]))
            for m, modality in enumerate(MODALITIES):
                features = columns[modality]
                for s, setting in enumerate(PCA_SETTINGS):
                    for inner, inn in enumerate(p["inner"]):
                        a, b = np.asarray(inn["train"]), np.asarray(inn["validation"])
                        seed = seed_for(cfg["seed"], fold, family, m, s, "inner", inner)
                        result = calibrated_branch(X[np.ix_(a, features)], y[a], a, X[np.ix_(b, features)], b,
                                                   family, setting, cfg, seed, store,
                                                   f"outer{fold}/{family}/mod{m}/setting{s}/inner{inner+1}")
                        library[[positions[i] for i in b], m, s] = result["probabilities"]
                        dimensions[m, s, inner] = result["components"]
                        dimension_variance[m, s, inner] = result["achieved_variance"]
                        receive(result, "library", modality, setting)
                print(f"  library {modality} complete; new stages {store.created}, reused {store.reused}", flush=True)
            for inner, inn in enumerate(p["inner"]):
                a, b = np.asarray(inn["train"]), np.asarray(inn["validation"])
                result = calibrated_branch(X[a], y[a], a, X[b], b, family, None, cfg,
                         seed_for(cfg["seed"], fold, family, "early", inner), store,
                         f"outer{fold}/{family}/early/inner{inner+1}")
                early_library[[positions[i] for i in b]] = result["probabilities"]
                receive(result, "library", "All sensors", None)
            if not np.isfinite(library).all() or not np.isfinite(early_library).all():
                raise AssertionError("Prediction library incomplete.")
            lib_path = folder / f"library_fold{fold}_{family}.npz"
            with lib_path.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, row_ids=train, labels=y[train], probabilities=library,
                                    dimensions=dimensions, achieved_variance=dimension_variance,
                                    early_probabilities=early_library, identity=manifest["identity"])
            os.replace(lib_path.with_suffix(".tmp"), lib_path)
            def select_all():
                searches = {}
                for mode in ("joint", "pca_only", "weight_only", "random"):
                    target = searches["joint"]["budget"]["unique"] if mode == "random" else None
                    searches[mode] = run_optimizer(y[train], library, dimensions.mean(axis=2), mode,
                        seed_for(cfg["seed"], fold, family, "optimizer", mode), cfg["population"],
                        cfg["generations"], target_unique=target, tolerance=cfg["tolerance"])
                equal = [1/9] * 9
                selections = {"late_no_pca_equal": dict(settings=[4]*9, weights=equal),
                              "late_pca95_equal": dict(settings=[3]*9, weights=equal),
                              "pca_only": searches["pca_only"]["selected"],
                              "weight_only": searches["weight_only"]["selected"],
                              "joint_nsga2": searches["joint"]["selected"],
                              "joint_random": searches["random"]["selected"]}
                fused = {method: fuse_library(library, candidate) for method, candidate in selections.items()}
                fused["early_no_pca"] = early_library
                majority = float(np.sum(y[train]) > len(train)/2)
                fused["majority"] = np.full(len(train), majority)
                thresholds = {method: select_operating_threshold(y[train], scores, cfg["specificity_floor"])
                              for method, scores in fused.items() if method != "majority"}
                thresholds["majority"] = dict(threshold=.5, recall=majority, specificity=1-majority,
                                               status="fixed_majority_baseline_not_tuned")
                return dict(searches=searches, selections=selections, thresholds=thresholds,
                            inner_fused=fused, majority=majority, selection_rows=train.tolist(),
                            protected_test_rows=test.tolist(), library_sha256=sha256(lib_path))
            # This immutable checkpoint is completed BEFORE any outer-test branch is fitted or scored.
            locked = store.get("selection", dict(fold=fold, family=family, library_sha=sha256(lib_path)), select_all)
            atomic_json(folder / f"selection_fold{fold}_{family}.json", {k:v for k,v in locked.items() if k != "inner_fused"})
            for mode, search in locked["searches"].items():
                saved["budgets"].append(dict(fold=fold, family=family, **search["budget"]))
                for c in search["candidates"]:
                    saved["search_candidates"].append(dict(fold=fold, family=family, mode=mode,
                         **{k:v for k,v in c.items() if k not in ("weights", "settings")},
                         settings=json.dumps(c["settings"]), weights=json.dumps(c["weights"]),
                         selected=c["key"] == search["selected"]["key"]))
            print(f"  selections locked; distinct joint/random evaluations: {locked['searches']['joint']['budget']['unique']}/{locked['searches']['random']['budget']['unique']}", flush=True)
            needed = sorted({(m, int(s)) for candidate in locked["selections"].values()
                             for m, s in enumerate(candidate["settings"])})
            outer_results = {}
            for m, s in needed:
                modality, setting = MODALITIES[m], PCA_SETTINGS[s]
                features = columns[modality]
                result = calibrated_branch(X[np.ix_(train, features)], y[train], train,
                         X[np.ix_(test, features)], test, family, setting, cfg,
                         seed_for(cfg["seed"], fold, family, m, s, "outer"), store,
                         f"outer{fold}/{family}/mod{m}/setting{s}/outer_refit")
                outer_results[m, s] = result
                receive(result, "outer_refit", modality, setting)
                for j, row in enumerate(test):
                    saved["branch_predictions"].append(dict(family=family, fold=fold, modality=modality,
                          setting_index=s, setting="none" if setting is None else setting,
                          row_id=int(row), probability=float(result["probabilities"][j])))
            early = calibrated_branch(X[train], y[train], train, X[test], test, family, None, cfg,
                       seed_for(cfg["seed"], fold, family, "early", "outer"), store,
                       f"outer{fold}/{family}/early/outer_refit")
            receive(early, "outer_refit", "All sensors", None)
            for j, row in enumerate(test):
                saved["branch_predictions"].append(dict(family=family, fold=fold, modality="All sensors",
                         setting_index=4, setting="none", row_id=int(row), probability=float(early["probabilities"][j])))
            outer_scores = {"early_no_pca": early["probabilities"],
                            "majority": np.full(len(test), locked["majority"])}
            for method, candidate in locked["selections"].items():
                outer_scores[method] = sum(float(w)*outer_results[m, int(s)]["probabilities"]
                                          for m, (s, w) in enumerate(zip(candidate["settings"], candidate["weights"])))
                for m, (s, w) in enumerate(zip(candidate["settings"], candidate["weights"])):
                    result = outer_results[m, int(s)]
                    saved["weights"].append(dict(family=family, method=method, fold=fold,
                                                  modality=MODALITIES[m], weight=float(w)))
                    saved["components"].append(dict(family=family, method=method, fold=fold,
                         modality=MODALITIES[m], setting="none" if PCA_SETTINGS[s] is None else PCA_SETTINGS[s],
                         original_features=len(columns[MODALITIES[m]]), inner_mean_components=float(dimensions[m,s].mean()),
                         outer_components=result["components"], achieved_variance=result["achieved_variance"]))
            for method in METHODS:
                threshold = locked["thresholds"][method]
                saved["thresholds"].append(dict(family=family, method=method, fold=fold, **threshold))
                for rule, t in (("primary", .5), ("recall_floor", threshold["threshold"])):
                    for j, row in enumerate(test):
                        score = float(outer_scores[method][j])
                        saved["predictions"].append(dict(family=family, method=method, rule=rule, fold=fold,
                             row_id=int(row), Subject=int(frame.iloc[row].Subject), run=int(frame.iloc[row].run),
                             y=int(y[row]), probability=score, threshold=t, prediction=int(score >= t)))
            saved["runtimes"].append(dict(fold=fold, family=family, phase="family_wall_this_invocation",
                                          modality="all", setting="all", runtime_seconds=time.perf_counter()-family_start))
    for name, records in saved.items():
        atomic_csv(folder / (name + ".csv"), records)
    atomic_json(folder / "leakage_audit.json", all_audits)
    validation = validate_saved(folder, expected_rows=len(y), expected_folds=cfg["outer_folds"])
    atomic_json(folder / "runtime_summary.json", dict(wall_seconds_this_invocation=time.perf_counter()-total_start,
                 stages_created=store.created, stages_reused=store.reused,
                 note="Per-stage fit times retain original work; invocation wall time may include cache reuse."))
    atomic_json(folder / "training_validation.json", validation)
    outputs = [p for p in folder.iterdir() if p.is_file() and p.suffix in (".json", ".csv", ".npz")
               and p.name != "COMPLETE.json"]
    atomic_json(folder / "COMPLETE.json", dict(identity=manifest["identity"], files={p.name:sha256(p) for p in outputs}))
    return store


def validate_saved(folder, expected_rows, expected_folds):
    """Reproduce fused predictions independently from exported branch scores and weights."""
    folder = Path(folder)
    pred = pd.read_csv(folder / "predictions.csv", float_precision="round_trip")
    branch = pd.read_csv(folder / "branch_predictions.csv", float_precision="round_trip")
    weight = pd.read_csv(folder / "weights.csv", float_precision="round_trip")
    components = pd.read_csv(folder / "components.csv", keep_default_na=False)
    if len(pred) != expected_rows * len(FAMILIES) * len(METHODS) * 2:
        raise AssertionError("Wrong number of saved predictions.")
    if pred.duplicated(["family", "method", "rule", "row_id"]).any():
        raise AssertionError("Duplicate held-out row prediction.")
    if not np.array_equal(pred.prediction, (pred.probability >= pred.threshold).astype(int)):
        raise AssertionError("Saved labels do not reproduce thresholding.")
    outer = pd.read_csv(folder / "outer_assignments.csv").set_index("row_id")
    if not np.array_equal(outer.loc[pred.row_id, "fold"].to_numpy(), pred.fold.to_numpy()):
        raise AssertionError("Method changed fold membership.")
    for (family, method, rule), block in pred.groupby(["family", "method", "rule"]):
        if len(block) != expected_rows or block.fold.nunique() != expected_folds:
            raise AssertionError("Incomplete system/rule.")
    error = 0.
    for (family, fold, method), g in pred[pred.rule == "primary"].groupby(["family", "fold", "method"]):
        g = g.sort_values("row_id")
        if method == "majority":
            labels = outer.loc[outer.fold != fold, "y"]
            reproduced = np.full(len(g), float(labels.sum() > len(labels)/2))
        elif method == "early_no_pca":
            b = branch[(branch.family == family) & (branch.fold == fold) & (branch.modality == "All sensors")]
            reproduced = b.sort_values("row_id").probability.to_numpy()
        else:
            reproduced = np.zeros(len(g))
            for modality in MODALITIES:
                w = weight[(weight.family == family) & (weight.fold == fold) & (weight.method == method) & (weight.modality == modality)].weight.item()
                setting = components[(components.family == family) & (components.fold == fold) & (components.method == method) & (components.modality == modality)].setting.item()
                si = 4 if str(setting) == "none" else PCA_SETTINGS.index(float(setting))
                b = branch[(branch.family == family) & (branch.fold == fold) & (branch.modality == modality) & (branch.setting_index == si)]
                if b.row_id.tolist() != g.row_id.tolist():
                    b = b.sort_values("row_id")
                if not np.array_equal(b.row_id, g.row_id):
                    raise AssertionError("Branch rows differ from fused rows.")
                reproduced += w * b.probability.to_numpy()
        error = max(error, float(np.max(np.abs(reproduced - g.probability.to_numpy()))))
    if error > 2e-12:
        raise AssertionError(f"Saved fusion does not reproduce: {error}")
    if not np.allclose(weight.groupby(["family", "method", "fold"]).weight.sum(), 1):
        raise AssertionError("Saved weights fail normalization.")
    if (weight.weight < 0).any():
        raise AssertionError("Negative saved weights.")
    budget = pd.read_csv(folder / "budgets.csv")
    for (family, fold), g in budget.groupby(["family", "fold"]):
        if g[g['mode'] == "joint"].unique.item() != g[g['mode'] == "random"].unique.item():
            raise AssertionError("Random and NSGA-II distinct budgets differ.")
    audits = json.loads((folder / "leakage_audit.json").read_text(encoding="utf-8"))
    for a in audits:
        train, val, protected = map(set, (a["train"], a["calibration_validation"], a["protected"]))
        if train & (val | protected) or val & protected or set(a["tune_rows"]) != train:
            raise AssertionError("Calibration/tuning leakage found in saved audit.")
    records = pd.read_csv(folder / "fit_records.csv", keep_default_na=False)
    for r in records.to_dict("records"):
        if r["components"] < 0 or r["components"] > r["original_features"]:
            raise AssertionError("Invalid PCA dimensions.")
        if str(r["setting"]) != "none" and r["components"]:
            if r["components"] > int(r["numerical_rank"]) or r["achieved_variance"] + 1e-10 < float(r["setting"]):
                raise AssertionError("PCA target/rank failure.")
    return dict(saved_fusion_max_error=error, prediction_rows=len(pred),
                calibration_exclusion_checks=len(audits), fitted_representation_checks=len(records),
                fold_membership="passed", weight_normalization="passed", random_budget_match="passed")


def make_manifest(data, cfg, plan, source, sheet):
    frame, X, y, columns, audit = data
    provenance = dict(version=VERSION, cohort="synthetic" if cfg["synthetic"] else "recorded",
                      config=cfg, source=str(source), sheet=sheet, source_sha256=SOURCE_SHA256 if not cfg["synthetic"] else
                      hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest(),
                      code_sha256=sha256(__file__), packages=versions(),
                      platform=platform.platform(), feature_schema_sha256=digest(FEATURE_MODALITIES),
                      feature_schema=FEATURE_MODALITIES, active_columns=columns,
                      row_keys_sha256=digest(frame[["Subject", "run"]].values.tolist()),
                      plan_sha256=digest(plan), reference_provenance=REFERENCE_PROVENANCE,
                      audit=audit, scientific_scope="held-out runs from familiar pilots")
    provenance["identity"] = digest(provenance)
    return provenance


def initialize_run(folder, manifest, resume):
    folder = Path(folder)
    path = folder / "manifest.json"
    if path.exists():
        if not resume:
            raise RuntimeError("Output exists; choose a new directory or explicitly --resume.")
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != clean_json(manifest):
            raise RuntimeError("Source/config/code/environment identity changed. Existing run is preserved; choose a new output.")
        verify_stage_tree(folder)
        return
    if resume:
        raise RuntimeError("Cannot resume without manifest.json.")
    if any(p.name != ".run.lock" for p in folder.iterdir()):
        raise RuntimeError("Refusing a nonempty directory without this run's manifest.")
    atomic_json(path, manifest)
    atomic_csv(folder / "feature_schema.csv", [dict(order=i, feature=f, modality=FEATURE_MODALITIES[f])
                                               for i, f in enumerate(FEATURES)])


def core_self_checks(folder):
    rng = np.random.default_rng(918)
    X = rng.normal(size=(32, 8))
    X[:, 0] = np.nan
    X[:, 1] = 4.
    X[:, 2] = X[:, 3]
    for setting in PCA_SETTINGS:
        state = fit_preprocessor(X, setting)
        assert np.isfinite(apply_preprocessor(X, state)).all()
        if setting is None:
            assert state["components"] == 8
        else:
            assert state["components"] <= state["numerical_rank"] <= 5
            assert state["achieved_variance"] >= setting-1e-12
    degenerate = fit_preprocessor(np.full((12, 3), np.nan), .95)
    assert degenerate["components"] == 0 and degenerate["achieved_variance"] == 0
    y = np.tile([0, 0, 1, 1], 8)
    branch, rec = fit_base(np.zeros((32, 3)), y, .95, "rbf_svm", initial_params("rbf_svm", True), 1, "unit", list(range(32)), [40])
    assert np.array_equal(predict_calibrated(dict(base=branch, sigmoid={}), np.zeros((3, 3))), [.5]*3)
    threshold = select_operating_threshold(np.array([0,0,1,1]), np.full(4, .5))
    assert threshold["threshold"] > .5 and threshold["status"] == "degenerate_scores"
    assert threshold["specificity"] == 1
    caught = False
    try:
        fit_base(X, y, .9, "rbf_svm", initial_params("rbf_svm", True), 1, "leak", list(range(32)), [0])
    except AssertionError:
        caught = True
    assert caught
    scratch = Path(folder) / "unit_cache"
    scratch.mkdir(exist_ok=True)
    store = StageStore(scratch, "synthetic-unit-check")
    value = store.get("unit", {"x":1}, lambda: {"answer":42})
    value2 = store.get("unit", {"x":1}, lambda: (_ for _ in ()).throw(AssertionError("cache missed")))
    assert value == value2 and store.reused >= 1
    receipt = next(store.folder.glob("*.json"))
    artifact = receipt.with_suffix(".joblib")
    original = artifact.read_bytes()
    artifact.write_bytes(original+b"corruption-test")
    caught = False
    try:
        store.get("unit", {"x":1}, lambda: None)
    except RuntimeError:
        caught = True
    finally:
        artifact.write_bytes(original)
    assert caught
    return dict(preprocessing="rank, missing, constant, degenerate passed", threshold="degenerate feasible passed",
                protected_row_guard="passed", cache_reuse="passed", corruption_detection="passed",
                optimizer=optimizer_self_checks())


def extra_synthetic_checks(folder):
    """Intervention check: protected labels cannot affect a branch, and local TPE adapts."""
    folder = Path(folder)
    scratch = folder / "intervention_checks"
    scratch.mkdir(exist_ok=True)
    rng = np.random.default_rng(81)
    X = rng.normal(size=(64, 5))
    y = np.tile([0,1], 32)
    rows = np.arange(48)
    test = np.arange(48,64)
    cfg = configuration(True)
    cfg["tpe_trials"]["rbf_svm"] = 4
    cfg["tpe_startup_trials"] = 2
    a = StageStore(scratch, "independent-repeat-A")
    b = StageStore(scratch, "independent-repeat-B")
    one = calibrated_branch(X[rows], y[rows], rows, X[test], test, "rbf_svm", .90, cfg, 17, a, "intervention")
    changed_y = y.copy()
    changed_y[test] = 1-changed_y[test]
    two = calibrated_branch(X[rows], changed_y[rows], rows, X[test], test, "rbf_svm", .90, cfg, 17, b, "intervention")
    assert np.array_equal(one["probabilities"], two["probabilities"])
    assert one["params"] == two["params"]
    held_out_X = X[test].copy()
    held_out_X[:] = 1e6
    c = StageStore(scratch, "independent-feature-intervention")
    three = calibrated_branch(X[rows], y[rows], rows, held_out_X, test, "rbf_svm", .90, cfg, 17, c, "intervention")
    assert three["params"] == one["params"]
    assert np.array_equal(three["fitted"]["base"]["state"]["medians"], one["fitted"]["base"]["state"]["medians"])
    return dict(protected_label_intervention="identical fitted parameters and probabilities",
                protected_feature_intervention="identical preprocessing and hyperparameters",
                independent_seeded_repeat="bitwise identical RBF SVM probabilities",
                tpe_adaptive_trials=4)


def check_command(args):
    cfg = configuration(False)
    data = read_recorded(args.source, args.sheet)
    frame, X, y, columns, audit = data
    plan = make_plan(frame, y, cfg)
    counts, _, _ = split_tables(frame, y, plan)
    # Upper bound assumes all four PCA choices plus no-PCA are needed in every outer refit.
    representations = len(MODALITIES) * len(PCA_SETTINGS) + 1
    branch_outer_max = cfg["outer_folds"] * len(cfg["families"]) * representations
    branch_library = branch_outer_max * cfg["inner_folds"]
    fits_per_branch = (cfg["calibration_folds"]+1)*(8*cfg["tuning_folds"]+1)
    result = dict(status="PASS: read-only schema/labels/splits; no estimators fitted", audit=audit,
                  split_counts=counts, exact_reference_outer_and_inner_match=True, package_versions=versions(),
                  frozen_config=cfg, runtime_warning=dict(library_calibrated_branches=branch_library,
                  maximum_outer_refit_branches=branch_outer_max, base_fits_per_calibrated_branch=fits_per_branch,
                  upper_bound_base_fits=(branch_library+branch_outer_max)*fits_per_branch,
                  note="No measured real-cohort runtime; do not interpret this as an ETA."))
    print(json.dumps(clean_json(result), indent=2), flush=True)
    if args.output:
        target = Path(args.output)
        if target.exists():
            raise RuntimeError("Preflight output already exists; use a new file name.")
        atomic_json(target, result)


def training_command(args, synthetic=False):
    cfg = configuration(synthetic)
    data = synthetic_data() if synthetic else read_recorded(args.source, args.sheet)
    plan = make_plan(data[0], data[2], cfg)
    source = "GENERATED_SYNTHETIC_ONLY" if synthetic else Path(args.source).resolve()
    manifest = make_manifest(data, cfg, plan, source, "synthetic" if synthetic else args.sheet)
    folder = Path(args.output).resolve()
    with run_lock(folder), threadpool_limits(1):
        initialize_run(folder, manifest, args.resume)
        if (folder / "COMPLETE.json").exists():
            verify_completed(folder, manifest["identity"])
            print("Verified completed run; no training repeated.", flush=True)
        else:
            run_experiment(folder, data, cfg, plan, manifest)
        if synthetic:
            validation_file = folder / "SELF_TEST.json"
            if not validation_file.exists():
                checks = core_self_checks(folder)
                checks["interventions"] = extra_synthetic_checks(folder)
                # Independently regenerate EVERY saved branch's scores from its persisted model.
                count, error = 0, 0.
                for receipt in sorted((folder / "stages").glob("branch_*.json")):
                    metadata = json.loads(receipt.read_text(encoding="utf-8"))
                    branch_path = receipt.with_suffix(".joblib")
                    if sha256(branch_path) != metadata["sha256"]:
                        raise AssertionError("Saved branch hash mismatch.")
                    result = joblib.load(branch_path)
                    context = metadata["key"]["context"]
                    if "/mod" in context:
                        m = int(context.split("/mod")[1].split("/")[0])
                        cols = data[3][MODALITIES[m]]
                    else:
                        cols = list(range(data[1].shape[1]))
                    reproduced = predict_calibrated(result["fitted"], data[1][np.ix_(result["prediction_rows"], cols)])
                    error = max(error, float(np.max(np.abs(result["probabilities"]-reproduced))))
                    count += 1
                assert error < 1e-12
                checks["persisted_model_prediction_reproduction"] = dict(branches=count, max_error=error)
                # Resume library construction, optimizers, refits, exports without new model fits.
                before = sha256(folder / "predictions.csv")
                resumed = run_experiment(folder, data, cfg, plan, manifest)
                assert resumed.created == 0 and before == sha256(folder / "predictions.csv")
                checks["full_resume"] = dict(new_stages=resumed.created, reused=resumed.reused,
                                             predictions_sha256_unchanged=True)
                atomic_json(validation_file, checks)
        if not args.no_report:
            render_report(folder)
        print(f"Complete: {folder}", flush=True)


def report_command(args):
    folder = Path(args.output).resolve()
    with run_lock(folder):
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if manifest["code_sha256"] != sha256(__file__) or manifest["packages"] != versions():
            raise RuntimeError("Report code/package identity differs from training; preserve original environment/script.")
        verify_completed(folder, manifest["identity"])
        verify_stage_tree(folder)
        validate_saved(folder, manifest["audit"]["rows"], manifest["config"]["outer_folds"])
        render_report(folder)
    print(f"Report complete: {folder / 'manuscript'}", flush=True)


def cli_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", aliases=["preflight"], help="Read-only schema, labels, dependency and exact split checks")
    check.add_argument("--source", type=Path, required=True)
    check.add_argument("--sheet", default="data")
    check.add_argument("--output", type=Path, help="Optional NEW JSON preflight receipt")
    for name in ("train", "self-test"):
        child = sub.add_parser(name, help="Manual recorded training" if name == "train" else "Bounded synthetic end-to-end test")
        child.add_argument("--output", type=Path, required=True, help="NEW run directory, or original directory with --resume")
        child.add_argument("--resume", action="store_true")
        child.add_argument("--no-report", action="store_true", help="Skip figure rendering; report-only remains available")
        if name == "train":
            child.add_argument("--source", type=Path, required=True)
            child.add_argument("--sheet", default="data")
    report = sub.add_parser("report", aliases=["report-only"], help="Recompute tables/figures from verified saved predictions, no fitting")
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.command in ("check", "preflight"):
        check_command(args)
    elif args.command in ("report", "report-only"):
        report_command(args)
    else:
        training_command(args, synthetic=args.command == "self-test")



# ---- Self-contained mixed-variable evolutionary optimization -----------------
# This implementation requires only NumPy and the Python standard library.
# It implements nondominated sorting, normalized crowding distance, binary
# rank/crowding tournaments, and parent-plus-offspring elitist survival. The
# mixed-variable operators are explicit rather than delegated to pymoo.
# Algorithm/operator references: https://pymoo.org/algorithms/moo/nsga2.html ,
# https://pymoo.org/operators/crossover.html ,
# https://pymoo.org/operators/mutation.html . No pymoo import is required.
import time as _opt_time
import numpy as np


def _opt_normalize_weights(values):
    """Bound weights to [0,1], then normalize; repair an all-zero vector equally.

    Finite, binary64 normalized weights are the evaluated genotype. No decimal
    quantization or rounding for cache identity is applied. Nonfinite values are
    rejected, not silently converted. Vectors whose floating-point sum is within
    eight machine epsilons of one are already normalized and left untouched.
    This strict tolerance makes repair idempotent without decimal quantization:
    copying a candidate cannot create another key from roundoff alone.
    """
    weights = np.asarray(values, dtype=float).copy()
    if weights.shape != (9,) or not np.all(np.isfinite(weights)):
        raise ValueError("A candidate requires nine finite fusion weights.")
    weights = np.clip(weights, 0.0, 1.0)
    total = float(weights.sum())
    if total == 0.0:
        return np.full(9, 1.0 / 9.0)
    if abs(total - 1.0) > 8.0 * np.finfo(float).eps:
        weights /= total
        # Put the floating-point residual in the largest element; it cannot
        # make that element negative. This also keeps exact copied genotypes
        # stable under the explicit machine-precision normalization tolerance.
        weights[int(np.argmax(weights))] += 1.0 - float(weights.sum())
    if np.any(weights < 0.0) or not np.isclose(weights.sum(), 1.0, atol=1e-14, rtol=0):
        raise ValueError("Weight normalization failed.")
    return weights


def _opt_candidate_key(settings, weights):
    """An unambiguous exact binary64 identity, also used for final tie breaks."""
    return ",".join(str(int(x)) for x in settings) + "|" + ",".join(
        float(x).hex() for x in weights
    )


def _opt_select(candidates, mode, tolerance):
    if not candidates:
        raise ValueError("There are no valid optimizer candidates.")
    if mode == "weight_only":
        # One objective only. Compression and the one-point tolerance have no
        # role in either weight-only evolution or final weight-only selection.
        return min(candidates, key=lambda c: (
            -c["balanced_accuracy"], c["log_loss"], c["key"]
        ))
    best = max(c["balanced_accuracy"] for c in candidates)
    eligible = [c for c in candidates if c["balanced_accuracy"] >= best - tolerance - 1e-12]
    return min(eligible, key=lambda c: (c["components"], c["log_loss"], c["key"]))


def _opt_objectives(candidates, mode):
    if mode == "weight_only":
        return np.asarray([[1.0 - c["balanced_accuracy"]] for c in candidates])
    return np.asarray([[1.0 - c["balanced_accuracy"], c["components"]]
                       for c in candidates], dtype=float)


def _opt_fronts_and_crowding(objectives, keys):
    """Return fronts, zero-based ranks, and normalized objective-space crowding.

    Equal objective vectors do not dominate one another. A constant objective
    contributes zero crowding. Stable key ordering makes objective ties and
    extreme-point choices reproducible.
    """
    values = np.asarray(objectives, dtype=float)
    size = len(values)
    if values.ndim != 2 or len(keys) != size or not np.all(np.isfinite(values)):
        raise ValueError("Nondominated sorting requires finite objective vectors.")
    if size == 0:
        return [], np.empty(0, dtype=int), np.empty(0, dtype=float)
    # dominance[i,j] means candidate i strictly Pareto-dominates candidate j.
    dominance = np.all(values[:, None, :] <= values[None, :, :], axis=2) & np.any(
        values[:, None, :] < values[None, :, :], axis=2
    )
    remaining_dominators = dominance.sum(axis=0).astype(int)
    ranks = np.full(size, -1, dtype=int)
    fronts = []
    current = sorted(np.flatnonzero(remaining_dominators == 0).tolist(), key=lambda i: keys[i])
    while current:
        rank = len(fronts)
        fronts.append(current)
        ranks[current] = rank
        next_front = []
        for index in current:
            for dominated in np.flatnonzero(dominance[index]):
                remaining_dominators[dominated] -= 1
                if remaining_dominators[dominated] == 0:
                    next_front.append(int(dominated))
        current = sorted(next_front, key=lambda i: keys[i])
    if np.any(ranks < 0):
        raise RuntimeError("Nondominated sorting did not assign every candidate.")
    crowding = np.zeros(size, dtype=float)
    for front in fronts:
        if len(front) <= 2:
            crowding[front] = np.inf
            continue
        for objective in range(values.shape[1]):
            ordered = sorted(front, key=lambda i: (values[i, objective], keys[i]))
            span = float(values[ordered[-1], objective] - values[ordered[0], objective])
            if span <= 0.0:
                continue
            crowding[ordered[0]] = np.inf
            crowding[ordered[-1]] = np.inf
            for place in range(1, len(ordered) - 1):
                index = ordered[place]
                crowding[index] += (
                    values[ordered[place + 1], objective] - values[ordered[place - 1], objective]
                ) / span
    return fronts, ranks, crowding


def _opt_survive(candidates, population, mode):
    # Repeated genotypes are cached, never reevaluated, and never occupy multiple
    # survivor slots. No replacement proposals are added to spend missed budget.
    unique = {c["key"]: c for c in candidates}
    candidates = list(unique.values())
    if mode == "weight_only":
        return sorted(candidates, key=lambda c: (
            -c["balanced_accuracy"], c["log_loss"], c["key"]
        ))[:population]
    fronts, _, crowding = _opt_fronts_and_crowding(
        _opt_objectives(candidates, mode), [c["key"] for c in candidates]
    )
    keep = []
    for front in fronts:
        ordered = sorted(front, key=lambda i: (-crowding[i], candidates[i]["key"]))
        keep.extend(ordered[:population - len(keep)])
        if len(keep) == population:
            break
    return [candidates[i] for i in keep]


def _opt_sbx(first, second, rng, eta=15.0):
    """Bounded simulated binary crossover on each weight, with probability 0.5.

    Pair-level crossover is decided by the caller. The distribution index is
    fixed before training. Normalization to the simplex follows mutation.
    """
    child1, child2 = np.asarray(first, dtype=float).copy(), np.asarray(second, dtype=float).copy()
    for j in range(9):
        if rng.random() > 0.5 or abs(first[j] - second[j]) <= 1e-14:
            continue
        low, high = sorted((float(first[j]), float(second[j])))
        gap = high - low
        draw = float(rng.random())
        beta_low = 1.0 + 2.0 * low / gap
        alpha_low = 2.0 - beta_low ** (-(eta + 1.0))
        if draw <= 1.0 / alpha_low:
            spread_low = (draw * alpha_low) ** (1.0 / (eta + 1.0))
        else:
            spread_low = (1.0 / (2.0 - draw * alpha_low)) ** (1.0 / (eta + 1.0))
        beta_high = 1.0 + 2.0 * (1.0 - high) / gap
        alpha_high = 2.0 - beta_high ** (-(eta + 1.0))
        if draw <= 1.0 / alpha_high:
            spread_high = (draw * alpha_high) ** (1.0 / (eta + 1.0))
        else:
            spread_high = (1.0 / (2.0 - draw * alpha_high)) ** (1.0 / (eta + 1.0))
        left = np.clip(0.5 * (low + high - spread_low * gap), 0.0, 1.0)
        right = np.clip(0.5 * (low + high + spread_high * gap), 0.0, 1.0)
        if rng.random() < 0.5:
            left, right = right, left
        child1[j], child2[j] = left, right
    return child1, child2


def _opt_polynomial_mutation(weights, rng, eta=20.0):
    """Bounded polynomial mutation; per-weight probability 1/9."""
    child = np.asarray(weights, dtype=float).copy()
    for j in range(9):
        if rng.random() >= 1.0 / 9.0:
            continue
        value = float(child[j])
        draw = float(rng.random())
        power = 1.0 / (eta + 1.0)
        if draw <= 0.5:
            quantity = 2.0 * draw + (1.0 - 2.0 * draw) * (1.0 - value) ** (eta + 1.0)
            delta = quantity ** power - 1.0
        else:
            quantity = 2.0 * (1.0 - draw) + 2.0 * (draw - 0.5) * value ** (eta + 1.0)
            delta = 1.0 - quantity ** power
        child[j] = np.clip(value + delta, 0.0, 1.0)
    return child


def _opt_children(first, second, rng, mode):
    choices1 = np.asarray(first["settings"], dtype=int).copy()
    choices2 = np.asarray(second["settings"], dtype=int).copy()
    weights1 = np.asarray(first["weights"], dtype=float).copy()
    weights2 = np.asarray(second["weights"], dtype=float).copy()
    if rng.random() < 0.9:
        if mode != "weight_only":
            swap = rng.random(9) < 0.5
            temp = choices1[swap].copy()
            choices1[swap] = choices2[swap]
            choices2[swap] = temp
        if mode != "pca_only":
            weights1, weights2 = _opt_sbx(weights1, weights2, rng)
    children = []
    for choices, weights in ((choices1, weights1), (choices2, weights2)):
        if mode == "weight_only":
            choices[:] = 4
        else:
            for j in range(9):
                if rng.random() < 1.0 / 9.0:
                    # Uniform reset among the other three categories guarantees
                    # a selected mutation changes the categorical locus.
                    choices[j] = (choices[j] + int(rng.integers(1, 4))) % 4
        if mode == "pca_only":
            weights = np.full(9, 1.0 / 9.0)
        else:
            weights = _opt_normalize_weights(_opt_polynomial_mutation(weights, rng))
        children.append((choices, weights))
    return children


def run_optimizer(y, probabilities, counts, mode, seed, population, generations,
                  target_unique=None, tolerance=0.01):
    """Optimize one family within one outer-training partition.

    probabilities: (n_training_rows, 9 modalities, 5 settings), containing honest
      inner held-out probabilities; settings 0..3 mean variance targets
      .70/.80/.90/.95 and setting 4 means no PCA.
    counts: (9,5), actual branch dimensions averaged over the inner refits.
    mode: joint / pca_only (NSGA-II), weight_only (single-objective elitist GA),
      or random (joint uniform categorical plus Dirichlet(1,...,1) proposals).

    Initial population counts as generation 1. Each NSGA-II/GA run attempts
    exactly population * generations proposals, including duplicates. Cached
    proposals are not replaced. Distinct valid genotypes receive consecutive
    evaluation numbers. Random search requires target_unique to be the paired
    joint NSGA-II run's actual unique count and stops at exactly that count;
    random 'generation' records proposal batches, not evolutionary generations.
    Returned elapsed times describe optimization only (not library fitting).

    Selection uses all distinct evaluated candidates. The joint/PCA/random rule
    selects the fewest components within tolerance of the best inner balanced
    accuracy, then lower log loss, then exact genotype key. This tolerance is a
    practical choice, not a noninferiority test. No test labels are accepted or
    used by this function. The caller must preserve the outer split boundary.
    """
    started = _opt_time.perf_counter()
    labels = np.asarray(y)
    library = np.asarray(probabilities, dtype=float)
    dimensions = np.asarray(counts, dtype=float)
    if labels.ndim != 1 or len(labels) < 2 or set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("Optimization requires a one-dimensional binary target with both classes.")
    labels = labels.astype(int)
    if library.shape != (len(labels), 9, 5):
        raise ValueError("Probability library must have shape (n,9,5).")
    if not np.all(np.isfinite(library)) or np.any((library < 0.0) | (library > 1.0)):
        raise ValueError("Probability library must contain finite probabilities in [0,1].")
    if dimensions.shape != (9, 5) or not np.all(np.isfinite(dimensions)) or np.any(dimensions < 0):
        raise ValueError("Component counts must have shape (9,5), be finite, and be nonnegative.")
    if mode not in {"joint", "pca_only", "weight_only", "random"}:
        raise ValueError("Unknown optimizer mode: " + str(mode))
    for name, value in (("population", population), ("generations", generations)):
        if isinstance(value, (bool, np.bool_)) or int(value) != value or value < 1:
            raise ValueError(name + " must be a positive integer.")
    population, generations = int(population), int(generations)
    if not np.isfinite(tolerance) or tolerance < 0 or tolerance > 1:
        raise ValueError("The selection tolerance must lie in [0,1].")
    if mode == "random":
        if target_unique is None or isinstance(target_unique, (bool, np.bool_)) or int(target_unique) != target_unique or target_unique < 1:
            raise ValueError("Random search requires a positive, explicitly paired target_unique budget.")
        target_unique = int(target_unique)
    elif target_unique is not None:
        raise ValueError("target_unique applies only to the equal-budget random-search control.")
    rng = np.random.default_rng(seed)
    positives, negatives = labels == 1, labels == 0
    cache, failures, trace = {}, [], []
    attempted = cached = 0

    def evaluate(choices, weights, generation):
        nonlocal attempted, cached
        attempted += 1
        try:
            raw_choices = np.asarray(choices)
            if raw_choices.shape != (9,) or not np.all(np.isfinite(raw_choices)) or np.any(raw_choices != raw_choices.astype(int)):
                raise ValueError("Categorical settings must be nine finite integers.")
            choices = raw_choices.astype(int)
            allowed = {4} if mode == "weight_only" else {0, 1, 2, 3}
            if not set(choices.tolist()).issubset(allowed):
                raise ValueError("Candidate uses a setting outside the selected mode's domain.")
            weights = _opt_normalize_weights(weights)
            if mode == "pca_only":
                weights = np.full(9, 1.0 / 9.0)
            key = _opt_candidate_key(choices, weights)
            if key in cache:
                cached += 1
                return cache[key]
            fused = np.sum(library[:, np.arange(9), choices] * weights[None, :], axis=1)
            if not np.all(np.isfinite(fused)) or np.any((fused < -1e-14) | (fused > 1.0 + 1e-14)):
                raise ValueError("Fused probabilities left their valid domain.")
            fused = np.clip(fused, 0.0, 1.0)
            predicted = fused >= 0.5
            balanced = float(0.5 * (predicted[positives].mean() + (~predicted[negatives]).mean()))
            clipped = np.clip(fused, np.finfo(float).eps, 1.0 - np.finfo(float).eps)
            loss = float(-np.mean(labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped)))
            candidate = {
                "settings": choices.tolist(), "weights": weights.tolist(),
                "balanced_accuracy": balanced,
                "components": float(dimensions[np.arange(9), choices].sum()),
                "log_loss": loss, "key": key, "evaluation": len(cache) + 1,
                "generation": int(generation),
                "elapsed_seconds": float(_opt_time.perf_counter() - started),
            }
            cache[key] = candidate
            return candidate
        except (ValueError, FloatingPointError, OverflowError) as error:
            failures.append({"attempt": attempted, "generation": int(generation),
                             "reason": str(error)})
            return None

    def random_genotype():
        choices = np.full(9, 4, dtype=int) if mode == "weight_only" else rng.integers(0, 4, 9)
        weights = np.full(9, 1.0 / 9.0) if mode == "pca_only" else rng.dirichlet(np.ones(9))
        return choices, weights

    def record_trace(generation):
        candidates = list(cache.values())
        if not candidates:
            return
        selected = _opt_select(candidates, mode, tolerance)
        trace.append({
            "generation": int(generation), "attempted": attempted,
            "unique": len(cache), "cached": cached, "failed": len(failures),
            "best_balanced_accuracy": max(c["balanced_accuracy"] for c in candidates),
            "selected_balanced_accuracy": selected["balanced_accuracy"],
            "selected_components": selected["components"],
            "elapsed_seconds": float(_opt_time.perf_counter() - started),
        })

    if mode == "random":
        attempt_limit = max(1000, 100 * target_unique)
        while len(cache) < target_unique:
            if attempted >= attempt_limit:
                raise RuntimeError("Random search could not meet its exact distinct valid budget; no result accepted.")
            generation = attempted // population + 1
            evaluate(*random_genotype(), generation)
            if attempted % population == 0 or len(cache) == target_unique:
                record_trace(generation)
        active = []
    else:
        initial = [evaluate(*random_genotype(), 1) for _ in range(population)]
        active = _opt_survive([c for c in initial if c is not None], population, mode)
        if not active:
            raise RuntimeError("Every initial candidate was invalid; optimization stopped.")
        record_trace(1)
        for generation in range(2, generations + 1):
            if mode == "weight_only":
                ranks = crowding = None
            else:
                _, ranks, crowding = _opt_fronts_and_crowding(
                    _opt_objectives(active, mode), [c["key"] for c in active]
                )

            def tournament():
                one, two = (int(x) for x in rng.integers(0, len(active), size=2))
                if mode == "weight_only":
                    order = lambda i: (-active[i]["balanced_accuracy"], active[i]["log_loss"], active[i]["key"])
                else:
                    order = lambda i: (ranks[i], -crowding[i], active[i]["key"])
                return active[min((one, two), key=order)]

            offspring = []
            proposed = 0
            while proposed < population:
                for choices, weights in _opt_children(tournament(), tournament(), rng, mode):
                    if proposed == population:
                        break
                    candidate = evaluate(choices, weights, generation)
                    proposed += 1
                    if candidate is not None:
                        offspring.append(candidate)
            active = _opt_survive(active + offspring, population, mode)
            record_trace(generation)
    candidates = list(cache.values())
    fronts, _, _ = _opt_fronts_and_crowding(
        _opt_objectives(candidates, mode), [c["key"] for c in candidates]
    )
    nondominated = set(fronts[0])
    for index, candidate in enumerate(candidates):
        candidate["pareto"] = index in nondominated
    selected = _opt_select(candidates, mode, tolerance)
    if attempted != len(cache) + cached + len(failures):
        raise RuntimeError("Optimizer budget accounting does not reconcile.")
    budget = {
        "attempted": attempted, "unique": len(cache), "cached": cached,
        "failed": len(failures), "seed": int(seed),
        "runtime_seconds": float(_opt_time.perf_counter() - started),
        "population": population, "generations": generations, "mode": mode,
        "target_unique": target_unique,
        "selection_tolerance": 0.0 if mode == "weight_only" else float(tolerance),
        "selection_comparison_roundoff_guard": 1e-12,
        "weight_sum_roundoff_tolerance": 8.0 * np.finfo(float).eps,
        "initial_population_is_generation_one": True,
        "generation_convention": (
            "Random proposal batches; no evolution; exact target_unique termination"
            if mode == "random" else "Initial population is generation 1; population proposals per generation"
        ),
        "survivor_count": len(active),
        "sampling": "Uniform categorical; Dirichlet(1,...,1) weights; equal weights for pca_only",
        "operators": {"evolutionary_operators_active": mode != "random",
                      "categorical_operators_active": mode in {"joint", "pca_only"},
                      "weight_operators_active": mode in {"joint", "weight_only"},
                      "pair_crossover_probability": 0.9,
                      "categorical_uniform_swap_probability": 0.5,
                      "categorical_reset_probability": 1.0 / 9.0,
                      "categorical_reset_excludes_current": True,
                      "sbx_eta": 15.0, "sbx_per_weight_probability": 0.5,
                      "polynomial_mutation_eta": 20.0,
                      "polynomial_mutation_per_weight_probability": 1.0 / 9.0},
        "duplicate_convention": "Exact binary64 repaired genotype; normalization idempotent within 8 machine epsilons; cached; no replacement NSGA-II proposals",
        "algorithm": "Independent joint random search" if mode == "random" else (
            "Single-objective elitist genetic algorithm" if mode == "weight_only" else "NSGA-II"),
    }
    return {"selected": dict(selected), "candidates": candidates, "budget": budget,
            "convergence": trace, "failures": failures}


def optimizer_self_checks():
    """Bounded synthetic checks. These cannot validate real-data performance."""
    checks = []
    zero = _opt_normalize_weights(np.zeros(9))
    assert np.allclose(zero, 1.0 / 9.0) and np.isclose(zero.sum(), 1.0)
    repaired = _opt_normalize_weights(np.arange(-4.0, 5.0))
    assert np.all(repaired >= 0) and np.isclose(repaired.sum(), 1.0)
    for invalid in ([np.nan] * 9, [np.inf] * 9, [0.0] * 8):
        try:
            _opt_normalize_weights(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid fusion weights were accepted.")
    checks.append("finite weight validation, bounded repair, and all-zero equal-weight repair")
    repair_rng = np.random.default_rng(4387)
    for _ in range(10000):
        repaired_once = _opt_normalize_weights(repair_rng.uniform(0, 1, 9))
        repaired_twice = _opt_normalize_weights(repaired_once)
        assert np.array_equal(repaired_once, repaired_twice)
        assert _opt_candidate_key([0] * 9, repaired_once) == _opt_candidate_key([0] * 9, repaired_twice)
    assert np.array_equal(zero, _opt_normalize_weights(zero))
    checks.append("10,000 randomized idempotent repairs and invariant exact cache keys, including zero repair")
    examples = [
        {"balanced_accuracy": 0.90, "components": 30.0, "log_loss": 0.30, "key": "a"},
        {"balanced_accuracy": 0.895, "components": 20.0, "log_loss": 0.32, "key": "b"},
        {"balanced_accuracy": 0.889, "components": 1.0, "log_loss": 0.10, "key": "c"},
        {"balanced_accuracy": 0.895, "components": 20.0, "log_loss": 0.31, "key": "d"},
        {"balanced_accuracy": 0.895, "components": 20.0, "log_loss": 0.31, "key": "e"},
    ]
    assert _opt_select(examples, "joint", 0.01)["key"] == "d"
    assert _opt_select(examples, "weight_only", 0.01)["key"] == "a"
    checks.append("prespecified tolerance, dimension/log-loss/key ties, and genuine weight-only selection")
    objectives = np.array([[0.0, 3.0], [1.0, 2.0], [2.0, 1.0], [2.0, 4.0], [3.0, 3.0]])
    fronts, ranks, crowding = _opt_fronts_and_crowding(objectives, list("abcde"))
    assert set(fronts[0]) == {0, 1, 2} and set(fronts[1]) == {3, 4}
    assert ranks.tolist() == [0, 0, 0, 1, 1] and np.isinf(crowding[0]) and np.isinf(crowding[2])
    assert np.isclose(crowding[1], 2.0)
    same, _, same_crowding = _opt_fronts_and_crowding(np.zeros((4, 2)), list("abcd"))
    assert same == [[0, 1, 2, 3]] and np.all(same_crowding == 0.0)
    checks.append("known Pareto fronts, normalized crowding, and constant-objective handling")
    generator = np.random.default_rng(9182)
    parent1 = {"settings": [0] * 9, "weights": [1.0] + [0.0] * 8}
    parent2 = {"settings": [3] * 9, "weights": [0.0] * 8 + [1.0]}
    for mode in ("joint", "pca_only", "weight_only"):
        for _ in range(50):
            for settings, weights in _opt_children(parent1, parent2, generator, mode):
                assert np.all(weights >= 0) and np.all(weights <= 1) and np.isclose(weights.sum(), 1.0)
                assert set(settings.tolist()).issubset({4} if mode == "weight_only" else {0, 1, 2, 3})
                if mode == "pca_only":
                    assert np.array_equal(weights, np.full(9, 1.0 / 9.0))
    checks.append("mixed categorical/SBX/polynomial operators, simplex bounds, and ablation invariants")
    labels = np.array([0, 1] * 20)
    probability = generator.uniform(0.08, 0.92, size=(40, 9, 5))
    count = np.tile(np.array([1.0, 2.0, 3.0, 4.0, 6.0]), (9, 1))
    results = {}
    for mode in ("joint", "pca_only", "weight_only"):
        result = run_optimizer(labels, probability, count, mode, 9871, 8, 4)
        repeated = run_optimizer(labels, probability, count, mode, 9871, 8, 4)
        assert result["selected"]["key"] == repeated["selected"]["key"]
        assert [(c["key"], c["balanced_accuracy"], c["components"], c["log_loss"], c["pareto"])
                for c in result["candidates"]] == [
                    (c["key"], c["balanced_accuracy"], c["components"], c["log_loss"], c["pareto"])
                    for c in repeated["candidates"]]
        budget = result["budget"]
        assert budget["attempted"] == 32
        assert budget["attempted"] == budget["unique"] + budget["cached"] + budget["failed"]
        assert budget["failed"] == 0
        assert [c["evaluation"] for c in result["candidates"]] == list(range(1, budget["unique"] + 1))
        assert [row["attempted"] for row in result["convergence"]] == [8, 16, 24, 32]
        for candidate in result["candidates"]:
            p = sum(candidate["weights"][m] * probability[:, m, candidate["settings"][m]] for m in range(9))
            predicted = p >= 0.5
            tp = int(np.count_nonzero((labels == 1) & predicted))
            tn = int(np.count_nonzero((labels == 0) & ~predicted))
            independent_ba = 0.5 * (tp / int(sum(labels == 1)) + tn / int(sum(labels == 0)))
            assert abs(candidate["balanced_accuracy"] - independent_ba) < 1e-14
            clipped = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
            independent_loss = -sum(float(np.log(clipped[i] if label else 1.0 - clipped[i]))
                                    for i, label in enumerate(labels)) / len(labels)
            assert abs(candidate["log_loss"] - independent_loss) < 1e-14
            assert abs(candidate["components"] - sum(count[m, candidate["settings"][m]] for m in range(9))) < 1e-14
        results[mode] = result
    assert results["pca_only"]["budget"]["cached"] > 0
    checks.append("all evolutionary modes, deterministic repeat, exact duplicate accounting, independent objective recomputation")
    target = results["joint"]["budget"]["unique"]
    control = run_optimizer(labels, probability, count, "random", 7123, 8, 4, target_unique=target)
    assert control["budget"]["unique"] == target and control["budget"]["failed"] == 0
    for candidate in control["candidates"]:
        assert set(candidate["settings"]).issubset({0, 1, 2, 3})
    odd = run_optimizer(labels, probability, count, "joint", 7123, 3, 3)
    assert odd["budget"]["attempted"] == 9
    singleton = run_optimizer(labels, probability, count, "joint", 8123, 1, 1)
    assert singleton["budget"]["unique"] == singleton["budget"]["attempted"] == 1
    checks.append("equal distinct valid random-search budget, odd population, and initial-only convention")
    for bad_y, bad_probability, bad_count in (
        (np.zeros(40), probability, count),
        (labels, np.full_like(probability, np.nan), count),
        (labels, probability[:, :, :4], count),
        (labels, probability, -count),
    ):
        try:
            run_optimizer(bad_y, bad_probability, bad_count, "joint", 1, 2, 2)
        except ValueError:
            pass
        else:
            raise AssertionError("An invalid optimizer input was accepted.")
    checks.append("fail-closed missing-class, invalid probability, shape, and component-count validation")
    return {"status": "passed", "synthetic_only": True, "checks": checks,
            "example_budgets": {name: value["budget"] for name, value in results.items()},
            "random_budget": control["budget"]}


# --- Standalone manuscript reporting: consumes saved predictions, never fits. ---
def render_report(run_dir):
    """Verify saved predictions and create manuscript-ready tables and figures.

    No result is selected using outer-test metrics. All plotting functions below
    read the final saved predictions or training-side selection audit tables.
    """
    import hashlib
    import json
    import math
    import os
    import textwrap
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
    from matplotlib.ticker import PercentFormatter
    from sklearn import metrics as skm

    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("cohort") not in ("synthetic", "recorded"):
        raise ValueError("Report requires an explicit synthetic/recorded cohort identity.")
    synthetic = manifest["cohort"] == "synthetic"
    config = manifest["config"]
    output = run_dir / "manuscript"
    figures, tables = output / "figures", output / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(exist_ok=True)
    artifacts, captions, checks, warnings = [], [], [], []
    banner = "SYNTHETIC VALIDATION - NOT STUDY FINDINGS" if synthetic else "Recorded cohort | held-out runs from familiar pilots"
    footer = "Run-stratified evaluation | Fold variation is descriptive; no independence-based confidence intervals"
    labels = {"xgboost": "XGBoost", "random_forest": "Random forest", "rbf_svm": "RBF SVM"}
    methods = {"early_no_pca": "Early fusion, no PCA", "late_no_pca_equal": "Late fusion, no PCA / equal",
               "late_pca95_equal": "Late fusion, PCA 95% / equal", "pca_only": "Optimized PCA / equal",
               "weight_only": "No PCA / optimized weights", "joint_nsga2": "Joint PCA + weights / NSGA-II",
               "joint_random": "Joint PCA + weights / random", "majority": "Majority baseline"}
    palette = ["#2463A6", "#B57916", "#078078", "#935C9F", "#C85735"]
    styles = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                         "text.color": "#243442", "axes.labelcolor": "#243442", "axes.edgecolor": "#637482",
                         "grid.color": "#E1E6EA", "grid.linewidth": .6, "lines.linewidth": 1.7,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "figure.facecolor": "white", "savefig.facecolor": "white"})

    def atomic_text(path, content):
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(content, encoding="utf-8")
        os.replace(temp, path)
        artifacts.append(path)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def load(name, required=False):
        path = run_dir / (name + ".csv")
        if not path.exists():
            if required:
                raise ValueError("Missing report input: " + str(path))
            warnings.append("Optional table unavailable: " + name)
            return pd.DataFrame()
        return pd.read_csv(path, float_precision="round_trip")

    def fmt(value):
        if pd.isna(value):
            return "NA"
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"
        return str(value)

    def latex_escape(value):
        replace = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                   "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
        return "".join(replace.get(c, c) for c in str(value))

    def export_table(frame, name, note=""):
        if frame.empty:
            return
        data = frame.copy()
        data.insert(0, "cohort", manifest["cohort"])
        atomic_text(tables / (name + ".csv"), data.to_csv(index=False, float_format="%.17g"))
        rows = [[fmt(v) for v in row] for row in frame.itertuples(index=False, name=None)]
        mdrow = lambda row: "| " + " | ".join(str(v).replace("|", r"\|").replace("\n", " ") for v in row) + " |"
        md = ["# " + name.replace("_", " ").title(), "", "**" + banner + "**", "", note, "",
              mdrow(frame.columns), mdrow(["---"] * len(frame.columns))] + [mdrow(row) for row in rows]
        atomic_text(tables / (name + ".md"), "\n".join(md) + "\n")
        tex = ["% " + banner, "% " + note.replace("\n", " "), r"\begin{tabular}{" + "l" * len(frame.columns) + "}",
               r"\hline", r"\multicolumn{" + str(len(frame.columns)) + r"}{l}{\textbf{" + latex_escape(banner) + "}} " + chr(92) * 2,
               " & ".join(map(latex_escape, frame.columns)) + r" \\", r"\hline"]
        tex += [" & ".join(map(latex_escape, row)) + r" \\" for row in rows]
        tex += [r"\hline", r"\end{tabular}"]
        atomic_text(tables / (name + ".tex"), "\n".join(tex) + "\n")

    def save(fig, name, title, caption, bottom=.15, left=.09, top=.82):
        fig.suptitle(title, x=.055, y=.985, ha="left", fontsize=15, fontweight="bold")
        fig.text(.055, .985 - .38 / fig.get_figheight(), banner, fontsize=9, va="top",
                 color="#A04525" if synthetic else "#536777", fontweight="bold")
        fig.text(.055, .025, footer, fontsize=8, color="#536777")
        fig.subplots_adjust(left=left, right=.965, top=top, bottom=bottom, wspace=.28, hspace=.48)
        fig.canvas.draw()
        for suffix in ("png", "pdf", "svg"):
            target = figures / f"{name}.{suffix}"
            tmp = target.with_name(target.name + ".tmp")
            metadata = {"Creator": "Standalone pilot-expertise analysis", "CreationDate": None, "ModDate": None} if suffix == "pdf" else None
            fig.savefig(tmp, format=suffix, dpi=600, metadata=metadata)
            os.replace(tmp, target)
            artifacts.append(target)
        plt.close(fig)
        captions.append({"figure": name, "title": title, "caption": banner + ". " + caption})

    def metric_row(group):
        y = group.y.to_numpy(dtype=int)
        p = group.probability.to_numpy(dtype=float)
        pred = group.prediction.to_numpy(dtype=int)
        tn = int(np.sum((y == 0) & (pred == 0)))
        fp = int(np.sum((y == 0) & (pred == 1)))
        fn = int(np.sum((y == 1) & (pred == 0)))
        tp = int(np.sum((y == 1) & (pred == 1)))
        pos, neg = tp + fn, tn + fp
        if not pos or not neg:
            raise ValueError("Both target classes must be represented in every evaluation partition.")
        denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        # Independent AUC calculation gives half credit to tied positive/negative pairs.
        pairs = p[y == 1, None] - p[y == 0][None, :]
        auc = float(np.mean((pairs > 0) + .5 * (pairs == 0)))
        order = np.argsort(-p, kind="stable")
        ys, ps = y[order], p[order]
        ends = np.r_[np.flatnonzero(np.diff(ps) != 0), len(ps) - 1]
        ctp = np.cumsum(ys)[ends]
        ap = float(np.sum(np.diff(np.r_[0, ctp]) / pos * ctp / (ends + 1)))
        clipped = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
        result = dict(n=len(y), experts=pos, novices=neg, accuracy=(tp + tn) / len(y),
                      balanced_accuracy=.5 * (tp / pos + tn / neg), expert_recall=tp / pos,
                      specificity=tn / neg, roc_auc=auc, average_precision=ap,
                      f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                      mcc=(tp * tn - fp * fn) / denominator if denominator else 0.,
                      tn=tn, fp=fp, fn=fn, tp=tp, brier=float(np.mean((p - y) ** 2)),
                      log_loss=float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))))
        independent = dict(accuracy=skm.accuracy_score(y, pred), balanced_accuracy=skm.balanced_accuracy_score(y, pred),
                           expert_recall=skm.recall_score(y, pred, zero_division=0), specificity=skm.recall_score(y, pred, pos_label=0),
                           roc_auc=skm.roc_auc_score(y, p), average_precision=skm.average_precision_score(y, p),
                           f1=skm.f1_score(y, pred, zero_division=0), mcc=skm.matthews_corrcoef(y, pred),
                           brier=skm.brier_score_loss(y, p), log_loss=skm.log_loss(y, p, labels=[0, 1]))
        if any(not np.isclose(result[key], value, atol=2e-12, rtol=2e-12) for key, value in independent.items()):
            raise AssertionError("Independent metric calculation disagrees with scikit-learn.")
        if not np.array_equal([tn, fp, fn, tp], skm.confusion_matrix(y, pred, labels=[0, 1]).ravel()):
            raise AssertionError("Independent confusion matrix disagrees.")
        return result

    predictions = load("predictions", required=True)
    required = {"family", "method", "rule", "fold", "row_id", "Subject", "run", "y", "probability", "threshold", "prediction"}
    if not required.issubset(predictions.columns) or predictions.empty:
        raise ValueError("Predictions table is empty or lacks required fields.")
    if predictions[list(required)].isna().any().any():
        raise ValueError("Missing prediction values or identifiers.")
    if not set(predictions.y).issubset({0, 1}) or not set(predictions.prediction).issubset({0, 1}):
        raise ValueError("Labels and decisions must be binary.")
    if not np.isfinite(predictions.probability).all() or not predictions.probability.between(0, 1).all():
        raise ValueError("Saved expert probabilities must be finite and in [0, 1].")
    if not np.isfinite(predictions.threshold).all():
        raise ValueError("Nonfinite saved classification threshold.")
    if not np.array_equal(predictions.prediction, (predictions.probability >= predictions.threshold).astype(int)):
        raise ValueError("Saved predictions do not reproduce from saved probabilities and thresholds.")
    families = [family for family in labels if family in set(predictions.family)]
    if set(predictions.family) != set(labels) or set(config["families"]) != set(labels):
        raise ValueError("Report requires exactly the three configured classifier families: XGBoost, Random Forest and RBF SVM.")
    colors = dict(zip(families, palette))
    n_outer = int(config["outer_folds"])
    identity = ["row_id", "fold", "Subject", "run", "y"]
    reference = None
    for family in families:
        for method in methods:
            by_rule = {}
            for rule in ("primary", "recall_floor"):
                group = predictions[(predictions.family == family) & (predictions.method == method) & (predictions.rule == rule)].sort_values("row_id")
                if group.empty or group.row_id.duplicated().any() or group.fold.nunique() != n_outer:
                    raise ValueError(f"Incomplete held-out coverage: {family}/{method}/{rule}")
                if reference is None:
                    reference = group[identity].reset_index(drop=True)
                if not group[identity].reset_index(drop=True).equals(reference):
                    raise ValueError("Methods/rules do not use identical held-out rows, labels and fold membership.")
                if rule == "primary" and not np.all(group.threshold == .5):
                    raise ValueError("Primary operating threshold must be 0.5.")
                by_rule[rule] = group.probability.to_numpy()
            if not np.array_equal(by_rule["primary"], by_rule["recall_floor"]):
                raise ValueError("Operating rules must use identical probabilities.")
    expected_n = len(families) * len(methods) * 2 * len(reference)
    if len(predictions) != expected_n:
        raise ValueError("Unexpected or duplicated prediction systems.")
    checks += ["Every row held out exactly once per family/method/rule", "Identical outer row identity and labels across all systems",
               "Probability and threshold decision reproduction", "All three families and eight prespecified methods present",
               "Primary and secondary operating rules share probabilities"]
    pooled_rows, fold_rows = [], []
    for key, group in predictions.groupby(["family", "method", "rule"], sort=False):
        identifiers = dict(zip(("family", "method", "rule"), key))
        pooled_rows.append(dict(**identifiers, **metric_row(group)))
        for fold, partition in group.groupby("fold"):
            fold_rows.append(dict(**identifiers, fold=int(fold), **metric_row(partition)))
    pooled, folds = pd.DataFrame(pooled_rows), pd.DataFrame(fold_rows)
    checks.append("Pooled/per-fold confusion, discrimination, ranking and probability metrics independently agree with scikit-learn")
    metric_note = "Metrics recomputed from saved held-out predictions. Expert=1 (flight hours >=1000 in recorded cohort). Primary threshold=0.5; recall_floor is selected inside training data. Pooled metrics are not averages of folds."
    export_table(pooled, "pooled_metrics", metric_note)
    export_table(folds, "per_fold_metrics", metric_note + " Fold variation is descriptive, not independent-replicate uncertainty.")
    audit = {name: load(name, required=name in ("weights", "components", "budgets", "search_candidates", "thresholds", "split_counts"))
             for name in ("weights", "components", "budgets", "search_candidates", "thresholds", "split_counts", "fit_records", "hyperparameters", "runtimes")}
    for name, frame in audit.items():
        export_table(frame, name, "Source: saved training/evaluation audit. PCA variance targets are not fractions of raw features. Inner selection scores are not unbiased test estimates.")
    weights, components, candidates, budgets = (audit[name] for name in ("weights", "components", "search_candidates", "budgets"))
    if (weights.weight < 0).any() or not np.allclose(weights.groupby(["family", "method", "fold"]).weight.sum(), 1., atol=1e-10):
        raise ValueError("Fusion weights must be nonnegative and normalized.")
    for _, group in budgets.groupby(["family", "fold"]):
        count = group.set_index("mode")["unique"]
        if "joint" in count and "random" in count and int(count["joint"]) != int(count["random"]):
            raise ValueError("Random search does not match NSGA-II distinct valid evaluations.")
    checks += ["Nonnegative normalized saved fusion weights", "NSGA-II/random distinct candidate budget equality"]
    all_folds = sorted(predictions.fold.unique())
    primary = pooled[pooled.rule == "primary"]
    main = predictions[(predictions.method == "joint_nsga2") & (predictions.rule == "primary")]
    fweights = weights[weights.method == "joint_nsga2"]
    fcomp = components[components.method == "joint_nsga2"]
    modalities = list(dict.fromkeys(fweights.modality))
    short_mod = {"ecg_hrv": "ECG/HRV", "eda": "EDA", "ppg": "PPG", "emg": "EMG", "respiration": "Respiration",
                 "eye_tracking": "Eye tracking", "forearm_acceleration": "Forearm accel.", "torso_acceleration": "Torso accel.", "head_movement": "Head movement"}
    ml = lambda x: short_mod.get(x, x.replace("_", " "))

    # Pipeline: boundaries are explicit; arrows never return outer-test data to selection.
    fig, ax = plt.subplots(figsize=(13, 7.3))
    ax.set(xlim=(0, 13), ylim=(0, 8)); ax.axis("off")
    def box(x, y, w, h, title, body, color="#EAF1F7"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.06,rounding_size=.09", facecolor=color, edgecolor="#738899", linewidth=1))
        ax.text(x + .14, y + h - .22, title, fontsize=11, fontweight="bold", va="top")
        ax.text(x + .14, y + h - .65, body, fontsize=9, va="top", linespacing=1.5)
    ax.add_patch(Rectangle((.12, 1.25), 9.48, 6.1, fill=False, edgecolor="#2463A6", linewidth=1.6))
    ax.text(.3, 7.52, "OUTER TRAINING: selection boundary", color="#2463A6", fontweight="bold")
    box(.35, 5.65, 4.1, 1.45, "1  Inner probability library", f"{config['inner_folds']} stratified folds; nine modality branches\nPCA targets: 70 / 80 / 90 / 95%; plus no PCA")
    box(4.9, 5.65, 4.4, 1.45, "2  Each branch fit stays local", "TPE tuning excludes the prediction rows\nCross-fitted sigmoid; one final PCA refit")
    box(.35, 3.6, 4.1, 1.5, "3  Training-side search", "NSGA-II: balanced accuracy + dimensions\nRandom control: same distinct-valid budget")
    box(4.9, 3.6, 4.4, 1.5, "4  Lock settings and thresholds", f"Smallest representation within {float(config.get('tolerance', .01)):.2f} of best BA\nPrimary 0.5; secondary recall at specificity >=0.70")
    box(.35, 1.6, 8.95, 1.4, "5  Outer-training refit", "Same local tuning/calibration rule; nine branches within one classifier family\nThree separately evaluated families; all methods share the outer split")
    box(10.0, 3.55, 2.75, 3.55, "6  Held-out test", f"{n_outer} outer folds\nEach run tested once\n\nSave probabilities\nRecompute all metrics\nNo return to selection", "#F9F1DE")
    for a, b in [((4.45, 6.3), (4.85, 6.3)), ((2.4, 5.62), (2.4, 5.14)), ((4.47, 4.3), (4.85, 4.3)), ((7.0, 3.55), (7.0, 3.03)), ((9.38, 2.3), (11.3, 3.5))]:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color="#506777", linewidth=1.3))
    ax.text(.3, .65, "Scope: random class-stratified runs; pilot identities may overlap training and testing.\nPCA compresses representations; it does not establish physiological importance or eliminate sensors.", fontsize=10, va="top")
    save(fig, "01_nested_pipeline", "Modality-wise PCA and probability late fusion", "All fitting, calibration, optimization and threshold selection occur within outer training. The final test evaluates held-out runs; familiar pilots occur in training. Diagram describes the actual selected configuration, not evidence of performance.", bottom=.1, left=.025, top=.86)

    # Per-family fold facets keep inner optimization separate from held-out evaluation.
    max_components = max(float(candidates.components.max()), 1.)
    for family in families:
        fig, axes = plt.subplots(1, n_outer, figsize=(max(10, n_outer * 2.7), 4.8), squeeze=False, sharex=True, sharey=True)
        for ax, fold in zip(axes[0], all_folds):
            data = candidates[(candidates.family == family) & (candidates.fold == fold) & (candidates["mode"] == "joint")]
            ax.scatter(data.components, data.balanced_accuracy, s=12, c="#B8C5D0", alpha=.6, linewidth=0)
            pareto = data[data.pareto.astype(str).str.lower().isin(("true", "1"))].sort_values("components")
            ax.plot(pareto.components, pareto.balanced_accuracy, "o-", color=colors[family], markersize=4)
            selected = data[data.selected.astype(str).str.lower().isin(("true", "1"))]
            ax.scatter(selected.components, selected.balanced_accuracy, marker="*", s=130, color="#C87524", edgecolor="#243442", linewidth=.5, zorder=5)
            ax.set(title=f"Outer fold {fold}", xlabel="Mean retained components", xlim=(0, max_components * 1.04), ylim=(0, 1.03))
            ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.grid(alpha=.7)
        axes[0, 0].set_ylabel("Inner balanced accuracy")
        fig.legend(handles=[Line2D([], [], marker="o", linestyle="none", color="#B8C5D0", label="Evaluated"), Line2D([], [], marker="o", color=colors[family], label="Nondominated"), Line2D([], [], marker="*", linestyle="none", markersize=10, color="#C87524", label="Selected")], loc="lower center", bbox_to_anchor=(.5, .08), ncol=3, frameon=False)
        save(fig, f"02_pareto_{family}", labels[family] + ": training-side Pareto trade-offs", "Each panel is one outer fold's training-side selection library. Counts are means of actually fitted inner branch dimensions. Stars apply the prespecified tolerance, component, log-loss and deterministic tie rule. These are selection scores, not independent test performance.", bottom=.28)

    fig, axes = plt.subplots(1, 3, figsize=(14, 6.8), sharey=True)
    for ax, metric, title in zip(axes, ("balanced_accuracy", "expert_recall", "specificity"), ("Balanced accuracy", "Expert recall", "Specificity")):
        for i, family in enumerate(families):
            values = primary[primary.family == family].set_index("method").reindex(methods)[metric]
            ax.plot(values, np.arange(len(methods)) + (i - (len(families) - 1) / 2) * .13, linestyle="none",
                    marker=["o", "s", "^", "D", "v"][i], color=colors[family], markersize=5, label=labels[family])
        ax.set(title=title, xlim=(0, 1.03), yticks=np.arange(len(methods))); ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.grid(axis="x")
    axes[0].set_yticklabels(list(methods.values())); axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="lower center", bbox_to_anchor=(.6, .07), frameon=False)
    save(fig, "03_matched_ablations", "Matched ablations: pooled outer-test performance", "All methods use identical held-out runs and the primary threshold 0.5. Dots are pooled metrics, not means of folds. Full ranking, probability and fold-level metrics are in the tables. Existing unmatched experiments are excluded.", left=.30, bottom=.24)

    stability = fweights.groupby(["family", "modality"]).weight.agg(["mean", "std", "min", "max"]).reset_index()
    export_table(stability, "weight_stability", "Variation across overlapping outer training sets is descriptive. Weights are properties of the fitted fusion system and are not causal physiological importance.")
    for family in families:
        pivot = fweights[fweights.family == family].pivot(index="fold", columns="modality", values="weight").reindex(index=all_folds, columns=modalities)
        fig, ax = plt.subplots(figsize=(11.5, 5.2))
        im = ax.pcolormesh(np.arange(len(modalities)+1)-.5, np.arange(len(pivot)+1)-.5,
                          pivot.to_numpy(), vmin=0, vmax=1, cmap="Blues", rasterized=False)
        ax.set(xlim=(-.5, len(modalities)-.5), ylim=(len(pivot)-.5, -.5))
        for r in range(len(pivot)):
            for c in range(len(modalities)):
                v = pivot.iloc[r, c]; ax.text(c, r, f"{v:.2f}", ha="center", va="center", color="white" if v > .55 else "#243442", fontsize=10)
        ax.set(yticks=np.arange(len(pivot)), yticklabels=[f"Fold {f}" for f in all_folds], xticks=np.arange(len(modalities)), xticklabels=[textwrap.fill(ml(m), 12) for m in modalities])
        colorbar = fig.colorbar(im, ax=ax, fraction=.025, pad=.025, label="Normalized fusion weight")
        colorbar.solids.set_rasterized(False)
        save(fig, f"04_weights_{family}", labels[family] + ": selected fusion weights", "Rows are outer folds. Weights sum to one; all nine modalities remain available to the primary system. Variation is descriptive and must not be interpreted as causal importance.", bottom=.24)
    fig, axes = plt.subplots(1, len(families), figsize=(15, 6.8), sharex=True, sharey=True)
    for ax, family in zip(axes, families):
        sub = stability[stability.family == family].set_index("modality").reindex(modalities)
        ax.hlines(np.arange(len(modalities)), sub["min"], sub["max"], color=colors[family], linewidth=2)
        ax.plot(sub["mean"], np.arange(len(modalities)), "o", color=colors[family]); ax.set(title=labels[family], xlabel="Weight", xlim=(0, 1), yticks=np.arange(len(modalities))); ax.grid(axis="x")
    axes[0].set_yticklabels([ml(m) for m in modalities]); axes[0].invert_yaxis()
    save(fig, "05_weight_stability", "Fusion weights across outer folds", "Points show the mean selected weight; lines show the minimum-to-maximum range across outer folds, not confidence intervals. The same runs contribute to overlapping training partitions.", left=.13, bottom=.18)

    for family in families:
        data = fcomp[fcomp.family == family]
        fig, axes = plt.subplots(1, 2, figsize=(12, 6.7), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})
        original = data.groupby("modality").original_features.first().reindex(modalities)
        axes[0].barh(np.arange(len(modalities)), original, color="#E0E6EA", height=.65, label="Original features")
        for i, fold in enumerate(all_folds):
            subset = data[data.fold == fold].set_index("modality").reindex(modalities)
            offset = (i - (n_outer - 1) / 2) * .08
            axes[0].plot(subset.outer_components, np.arange(len(modalities)) + offset, linestyle="none", marker=["o", "s", "^", "D", "v"][i % 5], color=palette[i % len(palette)], markersize=4, label=f"Outer fit {fold}")
            axes[1].plot(subset.achieved_variance, np.arange(len(modalities)) + offset, linestyle="none", marker=["o", "s", "^", "D", "v"][i % 5], color=palette[i % len(palette)], markersize=4)
        axes[0].set(xlabel="Feature / component count", yticks=np.arange(len(modalities)), yticklabels=[ml(m) for m in modalities]); axes[0].invert_yaxis(); axes[0].grid(axis="x")
        axes[1].set(xlabel="Achieved variance (outer-training fit)", xlim=(0, 1.03)); axes[1].xaxis.set_major_formatter(PercentFormatter(1)); axes[1].grid(axis="x")
        fig.legend(*axes[0].get_legend_handles_labels(), ncol=min(n_outer + 1, 6), loc="lower center", bbox_to_anchor=(.57, .08), frameon=False)
        save(fig, f"06_components_{family}", labels[family] + ": representation size and retained variance", "Grey bars are original sensor-feature counts. Colored points are actual selected outer-training PCA representations and achieved variance. Inner optimization uses inner-fold mean counts, separately exported. Compression does not imply physical sensor elimination.", left=.16, bottom=.24)

    for curve in ("roc", "pr"):
        fig, ax = plt.subplots(figsize=(8.8, 7.3))
        for i, family in enumerate(families):
            group = main[main.family == family]
            if curve == "roc":
                x, y, _ = skm.roc_curve(group.y, group.probability); score = skm.roc_auc_score(group.y, group.probability); label = "AUC"
            else:
                y, x, _ = skm.precision_recall_curve(group.y, group.probability); score = skm.average_precision_score(group.y, group.probability); label = "AP"
            ax.plot(x, y, color=colors[family], linestyle=styles[i], label=f"{labels[family]}  {label}={score:.3f}")
        if curve == "roc":
            ax.plot([0, 1], [0, 1], color="#7C8790", linestyle="--", linewidth=1); ax.set(xlabel="False positive rate", ylabel="Expert recall")
        else:
            ax.axhline(main[main.family == families[0]].y.mean(), color="#7C8790", linestyle="--", linewidth=1, label="Expert prevalence"); ax.set(xlabel="Expert recall", ylabel="Precision")
        ax.set(xlim=(0, 1), ylim=(0, 1.02)); ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.grid(); ax.legend(loc="lower right" if curve == "roc" else "lower left", frameon=False, fontsize=9)
        save(fig, f"07_{curve}", "Joint NSGA-II: pooled held-out " + ("ROC curves" if curve == "roc" else "precision-recall curves"), "Each run contributes one untouched outer-test probability per family. Pooled probabilities come from multiple fitted models; per-fold AUC/AP are retained in the tables. No IID-run confidence bands are supplied.", bottom=.15)
    for rule in ("primary", "recall_floor"):
        fig, axes = plt.subplots(1, len(families), figsize=(14.5, 4.7), sharex=True, sharey=True)
        for ax, family in zip(axes, families):
            group = predictions[(predictions.method == "joint_nsga2") & (predictions.rule == rule) & (predictions.family == family)]
            cm = skm.confusion_matrix(group.y, group.prediction, labels=[0, 1]); rates = cm / cm.sum(axis=1, keepdims=True)
            ax.pcolormesh(np.arange(3)-.5, np.arange(3)-.5, rates, vmin=0, vmax=1,
                          cmap="Blues", rasterized=False)
            ax.set(xlim=(-.5,1.5), ylim=(1.5,-.5), aspect="equal")
            for r in range(2):
                for c in range(2):
                    ax.text(c, r, f"{cm[r,c]}\n{rates[r,c]:.1%}", ha="center", va="center", color="white" if rates[r,c] > .55 else "#243442", fontsize=11)
            ax.set(title=labels[family], xticks=[0, 1], xticklabels=["Novice", "Expert"], yticks=[0, 1], yticklabels=["Novice", "Expert"], xlabel="Predicted")
        axes[0].set_ylabel("Observed")
        save(fig, f"08_confusion_{rule}", "Joint NSGA-II: " + ("primary threshold 0.5" if rule == "primary" else "training-selected recall rule"), "Cells show held-out counts and row-normalized percentages. Secondary thresholds maximize training-side expert recall at specificity >=0.70; this is not a guarantee on outer-test specificity. Thresholds and feasibility statuses are exported.", left=.065, bottom=.21)
    calibration_rows = []
    fig, axes = plt.subplots(1, len(families), figsize=(15, 4.9), sharex=True, sharey=True)
    for ax, family in zip(axes, families):
        group = main[main.family == family]; bin_id = np.minimum((group.probability.to_numpy() * 10).astype(int), 9)
        rows = []
        for b in range(10):
            part = group.iloc[np.flatnonzero(bin_id == b)]
            row = dict(family=family, bin=b + 1, lower=b / 10, upper=(b + 1) / 10, n=len(part), mean_probability=part.probability.mean(), observed_expert_fraction=part.y.mean())
            calibration_rows.append(row)
            if len(part): rows.append(row)
        binned = pd.DataFrame(rows)
        ax.plot([0, 1], [0, 1], color="#7C8790", linestyle="--", linewidth=1)
        ax.plot(binned.mean_probability, binned.observed_expert_fraction, "o-", color=colors[family], markersize=4)
        for row in rows:
            ax.annotate(str(row["n"]), (row["mean_probability"], row["observed_expert_fraction"]), xytext=(0, 5), textcoords="offset points", fontsize=7, ha="center")
        ax.set(title=labels[family], xlabel="Mean predicted probability", xlim=(0, 1), ylim=(0, 1.08)); ax.grid()
        ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Observed expert fraction")
    save(fig, "09_calibration", "Joint NSGA-II: held-out calibration", "Ten fixed-width probability bins; labels give bin sample counts. Empty bins are not plotted but are retained in the numerical table. Dashed line is ideal calibration. Calibrated branches do not guarantee a calibrated optimized mixture.", bottom=.20)
    export_table(pd.DataFrame(calibration_rows), "calibration_bins", "Held-out joint NSGA-II probabilities; bins are [lower, upper), with probability 1 included in the last bin. Empty bins have NA estimates.")

    # Prefix-best balanced accuracy is labelled as a diagnostic, not final Pareto selection.
    for xcolumn, xname, name in (("evaluation", "Distinct valid candidate evaluations", "unique"), ("elapsed_seconds", "Search elapsed time (seconds)", "time")):
        fig, axes = plt.subplots(1, len(families), figsize=(15, 5.0), sharey=True)
        for ax, family in zip(axes, families):
            for fold in all_folds:
                for mode, color, line in (("joint", "#2463A6", "-"), ("random", "#C87524", "--")):
                    sub = candidates[(candidates.family == family) & (candidates.fold == fold) & (candidates["mode"] == mode)].sort_values("evaluation")
                    ax.plot(sub[xcolumn], sub.balanced_accuracy.cummax(), color=color, linestyle=line, alpha=.5, linewidth=1.2)
            ax.set(title=labels[family], xlabel=textwrap.fill(xname, 23), ylim=(0, 1.03)); ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.grid()
        axes[0].set_ylabel("Best inner balanced accuracy seen")
        fig.legend(handles=[Line2D([], [], color="#2463A6", label="NSGA-II"), Line2D([], [], color="#C87524", linestyle="--", label="Equal-budget random")], loc="lower center", bbox_to_anchor=(.5, .07), ncol=2, frameon=False)
        save(fig, f"10_convergence_{name}", "Training-side search convergence", "Each line is one outer fold. The y-axis is prefix-best inner balanced accuracy, a convergence diagnostic; final selection also uses the component tolerance rule. Candidate libraries and distinct-valid budgets match. Search time excludes probability-library construction and need not match across algorithms.", bottom=.28)

    # Compact publication tables preserve family and operating rule rather than picking a test winner.
    pub_cols = ["method", "balanced_accuracy", "expert_recall", "specificity", "roc_auc", "average_precision", "brier", "log_loss"]
    for rule in ("primary", "recall_floor"):
        for family in families:
            tab = pooled[(pooled.family == family) & (pooled.rule == rule)].set_index("method").reindex(methods).reset_index()[pub_cols]
            tab["method"] = tab.method.map(methods)
            export_table(tab, f"publication_{family}_{rule}", metric_note)
            fig, ax = plt.subplots(figsize=(13.8, 4.8)); ax.axis("off")
            headers = ["Method", "Bal. acc.", "Recall", "Spec.", "ROC AUC", "AP", "Brier", "Log loss"]
            cells = [[row[0]] + [f"{v:.3f}" for v in row[1:]] for row in tab.itertuples(index=False, name=None)]
            artist = ax.table(cellText=cells, colLabels=headers, colWidths=[.38] + [.088] * 7, loc="center", cellLoc="right")
            artist.auto_set_font_size(False); artist.set_fontsize(10); artist.scale(1, 1.65)
            for (r, c), cell in artist.get_celld().items():
                cell.set_edgecolor("#D4DEE5"); cell.set_linewidth(.5)
                if r == 0: cell.set_facecolor("#EAF1F7"); cell.set_text_props(weight="bold")
                else: cell.set_facecolor("#F7F9FA" if r % 2 == 0 else "white")
                if c == 0: cell.set_text_props(ha="left")
            save(fig, f"table_{family}_{rule}", labels[family] + ": " + ("primary operating rule" if rule == "primary" else "training-selected recall rule"), metric_note + " Rates are fractions. No test-set winner is designated.", top=.78, bottom=.15, left=.045)

    trial_description = json.dumps(config.get("tpe_trials", "See configuration"), sort_keys=True)
    methods_text = f"""# Analysis methods and interpretation

**{banner}**

Working title: Pareto-Optimized Multimodal Learning for Pilot Expertise Classification: Modality-Wise PCA and Late Fusion.

The evaluated outcome is the binary hours-threshold proxy expert = flight_hours >= 1000. Sensor inputs alone are used. The recorded design has nine disjoint modalities and 445 original sensor features. The analysis uses {n_outer} shuffled class-stratified outer folds of individual runs, with {config['inner_folds']} stratified inner folds for training-side selection. The recorded split seed is 20261012; the execution configuration is reproduced below. There is no additional permanent holdout. Every run contributes one outer-test prediction per system. The intended estimand is performance on held-out runs from familiar pilots, because pilots may occur in both training and testing.

For each modality, missing-value processing, standardization, rank-limited PCA and classifier fitting use only the applicable training rows. PCA settings are retained-variance targets (0.70, 0.80, 0.90 and 0.95), not fractions of input variables. The script records actual dimensions and achieved variance for every fitting stage. Three classifier families are evaluated separately: XGBoost, random forest and RBF SVM. All branches within a system share the family. TPE trial budgets are {trial_description}; local tuning uses {config.get('tuning_folds', 'configured')} folds. Hyperparameter spaces and initial configurations are fixed in the standalone script and run manifest.

Class balancing is applied once during estimator training. Sigmoid calibration uses training-side cross-fitting with {config.get('calibration_folds', 'configured')} folds, unweighted calibration labels, and the observed training prevalence. Each calibration holdout is excluded from preprocessing, base-estimator fitting and hyperparameter selection. A single final pipeline is fitted on all applicable training rows, giving one final PCA representation. Inner library predictions similarly exclude the inner held-out rows from all fitting and selection. The resulting library is used for fusion selection, and therefore its optimization scores are training-side selection scores.

NSGA-II jointly searches nine categorical PCA settings and nine nonnegative normalized weights. Objectives are one minus pooled inner balanced accuracy at threshold 0.5 and the mean total retained component count across inner folds. Population={config.get('population')}; generations={config.get('generations')}; actual attempted, unique, cached and failed evaluations and timings are exported. Selection admits an absolute balanced-accuracy tolerance of {float(config.get('tolerance', .01)):.3f} from the best inner score, then minimizes component count, log loss and deterministic tie order. This tolerance is a practical rule, not a statistical noninferiority claim. No global optimality is claimed. Random search uses the same joint domain, library and actual distinct-valid evaluation budget.

Matched controls include early fusion without PCA; late fusion with no PCA and equal weights; fixed 95% PCA and equal weights; optimized PCA with equal weights; no PCA with a weight-only search; joint NSGA-II; joint random search; and a majority baseline. The primary classification rule is probability >=0.5. The secondary threshold maximizes training-side expert recall subject to specificity >=0.70 with deterministic ties; exported statuses flag feasibility. This training constraint does not guarantee outer-test specificity. Each branch is refitted within the outer training set using the same local tuning/calibration rule, and the locked fusion is applied to untouched outer-test probabilities.

All manuscript metrics are recalculated from saved predictions and checked against scikit-learn. Pooled metrics and per-fold metrics are reported separately. Pooled ranking curves combine probabilities from different fitted models; fold-specific AUC/AP are retained. Figures use common scales where comparisons require them. Fold ranges or standard deviations are descriptive and are not confidence intervals. Candidate convergence plots show prefix-best inner balanced accuracy, while final Pareto selection additionally uses representation size.

## Limitations and reporting boundaries

Runs cluster within pilots, and outer training partitions overlap. This evaluation does not demonstrate generalization to unseen pilots or treat 419 runs as independent participants. No IID-run bootstrap intervals, significance stars or independent-fold inferential claims are produced. Expertise is a flight-hours proxy rather than a direct demonstrated skill assessment. PCA preserves variance rather than necessarily class-discriminative information. Fitted fusion weights are not causal physiological importance. Representation compression does not establish hardware sensor removal or measured acquisition/computational cost reduction. An optimized mixture of calibrated branches need not remain perfectly calibrated. Equal candidate budgets do not imply equal end-to-end compute. PCA, probability fusion and NSGA-II are established methods; this report makes no novelty or publication-acceptance claim. Layout is not asserted to satisfy an unspecified journal template.

{'This entire output uses synthetic data only, with explicitly reduced settings. It validates execution and presentation, not scientific performance on the recorded cohort.' if synthetic else 'All numeric results are descriptive held-out estimates under the specified run-level design.'}

## Exact execution configuration

```json
{json.dumps(config, indent=2, sort_keys=True)}
```

## Source evidence

The run manifest, saved predictions, split tables, branch-fit records, selected hyperparameters, thresholds and search audit tables accompany this report. The standalone script and preserved AGREED_METHODOLOGY.md define the full procedure. Report regeneration performs no training.
"""
    atomic_text(output / "METHODS_AND_LIMITATIONS.md", methods_text)
    caption_text = "# Figure captions\n\n**" + banner + "**\n\n" + "\n\n".join("## " + c["figure"] + "\n\n" + c["caption"] for c in captions)
    atomic_text(output / "FIGURE_CAPTIONS.md", caption_text + "\n")
    atomic_text(output / "TABLE_NOTES.md", "# Table notes\n\n**" + banner + "**\n\n" + metric_note + "\n\nRows retain explicit family, method, rule and fold identifiers. NA denotes unavailable or undefined values, including empty calibration bins and single-observation standard deviations. Full numerical precision is retained in CSV exports. Markdown and LaTeX are display versions. Compact table pages round to three decimals. Weight ranges and fold variation are descriptive. Calibration-fit records may include multiple training-side representations; reported outer components refer to the single final branch refit. The majority baseline uses the explicitly recorded fixed score and associated decisions; it is repeated across family panels for matched comparisons.\n")
    validation = {"cohort": manifest["cohort"], "status": "passed", "checks": checks,
                  "warnings": warnings, "rows_per_system": len(reference), "prediction_rows": len(predictions),
                  "pooled_metric_rows": len(pooled), "fold_metric_rows": len(folds),
                  "figure_designs": len(captions), "png_dpi": 600, "vector_formats": ["pdf", "svg"],
                  "visual_inspection": "Generated successfully. Representative layout must be inspected by the implementing analyst; this receipt does not claim visual inspection.",
                  "input_sha256": {p.name: digest(p) for p in [run_dir / "manifest.json"] + sorted(run_dir.glob("*.csv"))},
                  "artifacts": {str(p.relative_to(output)).replace("\\", "/"): digest(p) for p in artifacts}}
    atomic_text(output / "report_validation.json", json.dumps(validation, indent=2, sort_keys=True) + "\n")
    return validation


if __name__ == "__main__":
    cli_main()
