#!/usr/bin/env python3
"""Standalone exploratory nested participant-stratified five-fold classification.

419 runs are observations clustered in 35 pilots. Expert = recorded hours >=1000.
All 445 named sensor columns enter every primary model. Metadata are never inputs.
Use `check`, then `train`; see --help. `predict` accepts sensor-only CSV/XLSX.
No real-cohort model training is performed merely by importing or checking this file.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
import hashlib
import json
import multiprocessing
import platform
import shutil
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import optuna
import pandas as pd
import scipy
import sklearn
import threadpoolctl
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "results_fivefold_1000h"
HOURS_THRESHOLD = 1000.0
FAMILIES = ("xgboost", "logistic", "random_forest", "extra_trees", "rbf_svm")
BASELINES = ("majority", "prevalence")
ALL_MODELS = FAMILIES + BASELINES
META = ("Subject", "run", "level", "flight_hours", "performance")
LABELS = dict(xgboost="XGBoost", logistic="L2 logistic", random_forest="Random forest",
              extra_trees="Extra trees", rbf_svm="RBF SVM", majority="Majority", prevalence="Prevalence")
BUDGETS = dict(xgboost=40, logistic=24, random_forest=24, extra_trees=24, rbf_svm=24)

# Embedded exact source schema. This file has no dependency on a sibling file.
FEATURE_MODALITIES = {'HRV_MeanNN': 'ECG/HRV',
 'HRV_SDNN': 'ECG/HRV',
 'HRV_SDANN1': 'ECG/HRV',
 'HRV_SDNNI1': 'ECG/HRV',
 'HRV_SDANN2': 'ECG/HRV',
 'HRV_SDNNI2': 'ECG/HRV',
 'HRV_RMSSD': 'ECG/HRV',
 'HRV_SDSD': 'ECG/HRV',
 'HRV_CVNN': 'ECG/HRV',
 'HRV_CVSD': 'ECG/HRV',
 'HRV_MedianNN': 'ECG/HRV',
 'HRV_MadNN': 'ECG/HRV',
 'HRV_MCVNN': 'ECG/HRV',
 'HRV_IQRNN': 'ECG/HRV',
 'HRV_Prc20NN': 'ECG/HRV',
 'HRV_Prc80NN': 'ECG/HRV',
 'HRV_pNN50': 'ECG/HRV',
 'HRV_pNN20': 'ECG/HRV',
 'HRV_MinNN': 'ECG/HRV',
 'HRV_MaxNN': 'ECG/HRV',
 'HRV_HTI': 'ECG/HRV',
 'HRV_TINN': 'ECG/HRV',
 'HRV_VLF': 'ECG/HRV',
 'HRV_LF': 'ECG/HRV',
 'HRV_HF': 'ECG/HRV',
 'HRV_VHF': 'ECG/HRV',
 'HRV_LFHF': 'ECG/HRV',
 'HRV_LFn': 'ECG/HRV',
 'HRV_HFn': 'ECG/HRV',
 'HRV_LnHF': 'ECG/HRV',
 'HRV_SD1': 'ECG/HRV',
 'HRV_SD2': 'ECG/HRV',
 'HRV_SD1SD2': 'ECG/HRV',
 'HRV_S': 'ECG/HRV',
 'HRV_CSI': 'ECG/HRV',
 'HRV_CVI': 'ECG/HRV',
 'HRV_CSI_Modified': 'ECG/HRV',
 'HRV_PIP': 'ECG/HRV',
 'HRV_IALS': 'ECG/HRV',
 'HRV_PSS': 'ECG/HRV',
 'HRV_PAS': 'ECG/HRV',
 'HRV_GI': 'ECG/HRV',
 'HRV_SI': 'ECG/HRV',
 'HRV_AI': 'ECG/HRV',
 'HRV_PI': 'ECG/HRV',
 'HRV_C1d': 'ECG/HRV',
 'HRV_C1a': 'ECG/HRV',
 'HRV_SD1d': 'ECG/HRV',
 'HRV_SD1a': 'ECG/HRV',
 'HRV_C2d': 'ECG/HRV',
 'HRV_C2a': 'ECG/HRV',
 'HRV_SD2d': 'ECG/HRV',
 'HRV_SD2a': 'ECG/HRV',
 'HRV_Cd': 'ECG/HRV',
 'HRV_Ca': 'ECG/HRV',
 'HRV_SDNNd': 'ECG/HRV',
 'HRV_SDNNa': 'ECG/HRV',
 'HRV_DFA_alpha1': 'ECG/HRV',
 'HRV_MFDFA_alpha1_Width': 'ECG/HRV',
 'HRV_MFDFA_alpha1_Peak': 'ECG/HRV',
 'HRV_MFDFA_alpha1_Mean': 'ECG/HRV',
 'HRV_MFDFA_alpha1_Max': 'ECG/HRV',
 'HRV_MFDFA_alpha1_Delta': 'ECG/HRV',
 'HRV_MFDFA_alpha1_Asymmetry': 'ECG/HRV',
 'HRV_MFDFA_alpha1_Fluctuation': 'ECG/HRV',
 'HRV_MFDFA_alpha1_Increment': 'ECG/HRV',
 'HRV_DFA_alpha2': 'ECG/HRV',
 'HRV_MFDFA_alpha2_Width': 'ECG/HRV',
 'HRV_MFDFA_alpha2_Peak': 'ECG/HRV',
 'HRV_MFDFA_alpha2_Mean': 'ECG/HRV',
 'HRV_MFDFA_alpha2_Max': 'ECG/HRV',
 'HRV_MFDFA_alpha2_Delta': 'ECG/HRV',
 'HRV_MFDFA_alpha2_Asymmetry': 'ECG/HRV',
 'HRV_MFDFA_alpha2_Fluctuation': 'ECG/HRV',
 'HRV_MFDFA_alpha2_Increment': 'ECG/HRV',
 'HRV_ApEn': 'ECG/HRV',
 'HRV_SampEn': 'ECG/HRV',
 'HRV_ShanEn': 'ECG/HRV',
 'HRV_FuzzyEn': 'ECG/HRV',
 'HRV_MSEn': 'ECG/HRV',
 'HRV_CMSEn': 'ECG/HRV',
 'HRV_RCMSEn': 'ECG/HRV',
 'HRV_CD': 'ECG/HRV',
 'HRV_HFD': 'ECG/HRV',
 'HRV_KFD': 'ECG/HRV',
 'HRV_LZC': 'ECG/HRV',
 'scr_number_of_peaks': 'EDA',
 'scr_mean_amplitude': 'EDA',
 'scr_mean_rise_time': 'EDA',
 'scr_mean_recovery_time': 'EDA',
 'scl_mean': 'EDA',
 'scl_std': 'EDA',
 'scl_min': 'EDA',
 'scl_max': 'EDA',
 'phasic_mean': 'EDA',
 'phasic_std': 'EDA',
 'phasic_min': 'EDA',
 'phasic_max': 'EDA',
 'ppg_heart_rate_mean': 'PPG',
 'ppg_hrv_rmssd': 'PPG',
 'ppg_amplitude_mean': 'PPG',
 'ppg_amplitude_std': 'PPG',
 'ppg_peak_count': 'PPG',
 'ppg_peak_amplitude_mean': 'PPG',
 'ppg_peak_interval_mean': 'PPG',
 'flexor_mean_amplitude': 'EMG',
 'flexor_rms': 'EMG',
 'flexor_std_deviation': 'EMG',
 'flexor_median_amplitude': 'EMG',
 'flexor_mad': 'EMG',
 'flexor_waveform_length': 'EMG',
 'flexor_zero_crossings': 'EMG',
 'flexor_slope_sign_changes': 'EMG',
 'flexor_total_power': 'EMG',
 'flexor_mean_frequency': 'EMG',
 'flexor_median_frequency': 'EMG',
 'flexor_spectral_entropy': 'EMG',
 'flexor_spectral_edge_frequency': 'EMG',
 'extensor_mean_amplitude': 'EMG',
 'extensor_rms': 'EMG',
 'extensor_std_deviation': 'EMG',
 'extensor_median_amplitude': 'EMG',
 'extensor_mad': 'EMG',
 'extensor_waveform_length': 'EMG',
 'extensor_zero_crossings': 'EMG',
 'extensor_slope_sign_changes': 'EMG',
 'extensor_total_power': 'EMG',
 'extensor_mean_frequency': 'EMG',
 'extensor_median_frequency': 'EMG',
 'extensor_spectral_entropy': 'EMG',
 'extensor_spectral_edge_frequency': 'EMG',
 'overall_gaze_entropy_LX': 'Eye Tracking',
 'psd_max_LX': 'Eye Tracking',
 'psd_freq_of_max_LX': 'Eye Tracking',
 'overall_gaze_entropy_LY': 'Eye Tracking',
 'psd_max_LY': 'Eye Tracking',
 'psd_freq_of_max_LY': 'Eye Tracking',
 'overall_gaze_entropy_LZ': 'Eye Tracking',
 'psd_max_LZ': 'Eye Tracking',
 'psd_freq_of_max_LZ': 'Eye Tracking',
 'overall_gaze_entropy_RX': 'Eye Tracking',
 'psd_max_RX': 'Eye Tracking',
 'psd_freq_of_max_RX': 'Eye Tracking',
 'overall_gaze_entropy_RY': 'Eye Tracking',
 'psd_max_RY': 'Eye Tracking',
 'psd_freq_of_max_RY': 'Eye Tracking',
 'overall_gaze_entropy_RZ': 'Eye Tracking',
 'psd_max_RZ': 'Eye Tracking',
 'psd_freq_of_max_RZ': 'Eye Tracking',
 'eyes_closed_fraction_L': 'Eye Tracking',
 'eyes_closed_fraction_R': 'Eye Tracking',
 'pupil_diam_mean_L': 'Eye Tracking',
 'pupil_diam_stdev_L': 'Eye Tracking',
 'pupil_diam_skew_L': 'Eye Tracking',
 'pupil_diam_kurt_L': 'Eye Tracking',
 'pupil_diam_mean_R': 'Eye Tracking',
 'pupil_diam_stdev_R': 'Eye Tracking',
 'pupil_diam_skew_R': 'Eye Tracking',
 'pupil_diam_kurt_R': 'Eye Tracking',
 'fix_dur_mean': 'Eye Tracking',
 'fix_dur_stdev': 'Eye Tracking',
 'fix_dur_skew': 'Eye Tracking',
 'fix_dur_kurt': 'Eye Tracking',
 'fix_density_mean': 'Eye Tracking',
 'fix_density_stdev': 'Eye Tracking',
 'fix_density_skew': 'Eye Tracking',
 'fix_density_kurt': 'Eye Tracking',
 'sac_main_seq_mean': 'Eye Tracking',
 'sac_main_seq_stdev': 'Eye Tracking',
 'sac_peak_vel_mean': 'Eye Tracking',
 'sac_peak_vel_stdev': 'Eye Tracking',
 'accelerometry_forearm_r_x_mps2_mean': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_median': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_std': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_max': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_min': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_range': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_skewness': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_kurtosis': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_rms': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_sma': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_spectral_entropy': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_spectral_flux': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_spectral_centroid': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_low_freq_energy': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_mid_freq_energy': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_high_freq_energy': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_wavelet_energy_level_1': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_wavelet_entropy_level_1': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_wavelet_energy_level_2': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_wavelet_entropy_level_2': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_wavelet_energy_level_3': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_wavelet_entropy_level_3': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_wavelet_energy_level_4': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_wavelet_entropy_level_4': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_wavelet_energy_level_5': 'Forearm Accel.',
 'accelerometry_forearm_r_x_mps2_wavelet_entropy_level_5': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_mean': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_median': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_std': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_max': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_min': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_range': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_skewness': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_kurtosis': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_rms': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_sma': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_spectral_entropy': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_spectral_flux': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_spectral_centroid': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_spectral_rolloff': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_low_freq_energy': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_mid_freq_energy': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_high_freq_energy': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_wavelet_energy_level_1': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_wavelet_entropy_level_1': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_wavelet_energy_level_2': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_wavelet_entropy_level_2': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_wavelet_energy_level_3': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_wavelet_entropy_level_3': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_wavelet_energy_level_4': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_wavelet_entropy_level_4': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_wavelet_energy_level_5': 'Forearm Accel.',
 'accelerometry_forearm_r_y_mps2_wavelet_entropy_level_5': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_mean': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_median': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_std': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_max': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_min': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_range': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_skewness': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_kurtosis': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_rms': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_sma': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_spectral_entropy': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_spectral_flux': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_spectral_centroid': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_spectral_rolloff': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_low_freq_energy': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_mid_freq_energy': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_high_freq_energy': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_wavelet_energy_level_1': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_wavelet_entropy_level_1': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_wavelet_energy_level_2': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_wavelet_entropy_level_2': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_wavelet_energy_level_3': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_wavelet_entropy_level_3': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_wavelet_energy_level_4': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_wavelet_entropy_level_4': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_wavelet_energy_level_5': 'Forearm Accel.',
 'accelerometry_forearm_r_z_mps2_wavelet_entropy_level_5': 'Forearm Accel.',
 'forearm_magnitude_mean_x': 'Forearm Accel.',
 'forearm_magnitude_std_x': 'Forearm Accel.',
 'forearm_magnitude_max_x': 'Forearm Accel.',
 'forearm_magnitude_min_x': 'Forearm Accel.',
 'forearm_magnitude_range_x': 'Forearm Accel.',
 'forearm_magnitude_skewness_x': 'Forearm Accel.',
 'forearm_magnitude_kurtosis_x': 'Forearm Accel.',
 'forearm_magnitude_rms_x': 'Forearm Accel.',
 'forearm_magnitude_sma_x': 'Forearm Accel.',
 'forearm_magnitude_spectral_entropy_x': 'Forearm Accel.',
 'forearm_magnitude_spectral_flux_x': 'Forearm Accel.',
 'forearm_magnitude_spectral_centroid_x': 'Forearm Accel.',
 'forearm_magnitude_low_freq_energy_x': 'Forearm Accel.',
 'forearm_magnitude_mid_freq_energy_x': 'Forearm Accel.',
 'forearm_magnitude_high_freq_energy_x': 'Forearm Accel.',
 'forearm_magnitude_wavelet_energy_level_1_x': 'Forearm Accel.',
 'forearm_magnitude_wavelet_entropy_level_1_x': 'Forearm Accel.',
 'forearm_magnitude_wavelet_energy_level_2_x': 'Forearm Accel.',
 'forearm_magnitude_wavelet_entropy_level_2_x': 'Forearm Accel.',
 'forearm_magnitude_wavelet_energy_level_3_x': 'Forearm Accel.',
 'forearm_magnitude_wavelet_entropy_level_3_x': 'Forearm Accel.',
 'forearm_magnitude_wavelet_energy_level_4_x': 'Forearm Accel.',
 'forearm_magnitude_wavelet_entropy_level_4_x': 'Forearm Accel.',
 'forearm_magnitude_wavelet_energy_level_5_x': 'Forearm Accel.',
 'forearm_magnitude_wavelet_entropy_level_5_x': 'Forearm Accel.',
 'respiration_rate_x': 'Respiration',
 'respiration_rate_variability_x': 'Respiration',
 'average_peak_interval': 'Respiration',
 'rms_respiration_x': 'Respiration',
 'total_power_x': 'Respiration',
 'total_wavelet_energy_x': 'Respiration',
 'signal_entropy_x': 'Respiration',
 'spectral_entropy_x': 'Respiration',
 'spectral_centroid_x': 'Respiration',
 'peak_frequency_x': 'Respiration',
 'respiration_rate_y': 'Respiration',
 'respiration_rate_variability_y': 'Respiration',
 'inhalation_duration': 'Respiration',
 'exhalation_duration': 'Respiration',
 'average_tidal_volume': 'Respiration',
 'minute_ventilation': 'Respiration',
 'duty_cycle': 'Respiration',
 'peak_amplitude': 'Respiration',
 'rms_respiration_y': 'Respiration',
 'total_power_y': 'Respiration',
 'total_wavelet_energy_y': 'Respiration',
 'signal_entropy_y': 'Respiration',
 'spectral_entropy_y': 'Respiration',
 'spectral_centroid_y': 'Respiration',
 'peak_frequency_y': 'Respiration',
 'rmssd': 'Respiration',
 'iqr_bbi': 'Respiration',
 'resp_skewness': 'Respiration',
 'resp_kurtosis': 'Respiration',
 'accelerometry_torso_x_mps2_mean': 'Torso Accel.',
 'accelerometry_torso_x_mps2_median': 'Torso Accel.',
 'accelerometry_torso_x_mps2_std': 'Torso Accel.',
 'accelerometry_torso_x_mps2_max': 'Torso Accel.',
 'accelerometry_torso_x_mps2_min': 'Torso Accel.',
 'accelerometry_torso_x_mps2_range': 'Torso Accel.',
 'accelerometry_torso_x_mps2_skewness': 'Torso Accel.',
 'accelerometry_torso_x_mps2_kurtosis': 'Torso Accel.',
 'accelerometry_torso_x_mps2_rms': 'Torso Accel.',
 'accelerometry_torso_x_mps2_sma': 'Torso Accel.',
 'accelerometry_torso_x_mps2_spectral_entropy': 'Torso Accel.',
 'accelerometry_torso_x_mps2_spectral_flux': 'Torso Accel.',
 'accelerometry_torso_x_mps2_spectral_centroid': 'Torso Accel.',
 'accelerometry_torso_x_mps2_low_freq_energy': 'Torso Accel.',
 'accelerometry_torso_x_mps2_mid_freq_energy': 'Torso Accel.',
 'accelerometry_torso_x_mps2_high_freq_energy': 'Torso Accel.',
 'accelerometry_torso_x_mps2_wavelet_energy_level_1': 'Torso Accel.',
 'accelerometry_torso_x_mps2_wavelet_entropy_level_1': 'Torso Accel.',
 'accelerometry_torso_x_mps2_wavelet_energy_level_2': 'Torso Accel.',
 'accelerometry_torso_x_mps2_wavelet_entropy_level_2': 'Torso Accel.',
 'accelerometry_torso_x_mps2_wavelet_energy_level_3': 'Torso Accel.',
 'accelerometry_torso_x_mps2_wavelet_entropy_level_3': 'Torso Accel.',
 'accelerometry_torso_x_mps2_wavelet_energy_level_4': 'Torso Accel.',
 'accelerometry_torso_x_mps2_wavelet_entropy_level_4': 'Torso Accel.',
 'accelerometry_torso_x_mps2_wavelet_energy_level_5': 'Torso Accel.',
 'accelerometry_torso_x_mps2_wavelet_entropy_level_5': 'Torso Accel.',
 'accelerometry_torso_y_mps2_mean': 'Torso Accel.',
 'accelerometry_torso_y_mps2_median': 'Torso Accel.',
 'accelerometry_torso_y_mps2_std': 'Torso Accel.',
 'accelerometry_torso_y_mps2_max': 'Torso Accel.',
 'accelerometry_torso_y_mps2_min': 'Torso Accel.',
 'accelerometry_torso_y_mps2_range': 'Torso Accel.',
 'accelerometry_torso_y_mps2_skewness': 'Torso Accel.',
 'accelerometry_torso_y_mps2_kurtosis': 'Torso Accel.',
 'accelerometry_torso_y_mps2_rms': 'Torso Accel.',
 'accelerometry_torso_y_mps2_sma': 'Torso Accel.',
 'accelerometry_torso_y_mps2_spectral_entropy': 'Torso Accel.',
 'accelerometry_torso_y_mps2_spectral_flux': 'Torso Accel.',
 'accelerometry_torso_y_mps2_spectral_centroid': 'Torso Accel.',
 'accelerometry_torso_y_mps2_low_freq_energy': 'Torso Accel.',
 'accelerometry_torso_y_mps2_mid_freq_energy': 'Torso Accel.',
 'accelerometry_torso_y_mps2_high_freq_energy': 'Torso Accel.',
 'accelerometry_torso_y_mps2_wavelet_energy_level_1': 'Torso Accel.',
 'accelerometry_torso_y_mps2_wavelet_entropy_level_1': 'Torso Accel.',
 'accelerometry_torso_y_mps2_wavelet_energy_level_2': 'Torso Accel.',
 'accelerometry_torso_y_mps2_wavelet_entropy_level_2': 'Torso Accel.',
 'accelerometry_torso_y_mps2_wavelet_energy_level_3': 'Torso Accel.',
 'accelerometry_torso_y_mps2_wavelet_entropy_level_3': 'Torso Accel.',
 'accelerometry_torso_y_mps2_wavelet_energy_level_4': 'Torso Accel.',
 'accelerometry_torso_y_mps2_wavelet_entropy_level_4': 'Torso Accel.',
 'accelerometry_torso_y_mps2_wavelet_energy_level_5': 'Torso Accel.',
 'accelerometry_torso_y_mps2_wavelet_entropy_level_5': 'Torso Accel.',
 'accelerometry_torso_z_mps2_mean': 'Torso Accel.',
 'accelerometry_torso_z_mps2_median': 'Torso Accel.',
 'accelerometry_torso_z_mps2_std': 'Torso Accel.',
 'accelerometry_torso_z_mps2_max': 'Torso Accel.',
 'accelerometry_torso_z_mps2_min': 'Torso Accel.',
 'accelerometry_torso_z_mps2_range': 'Torso Accel.',
 'accelerometry_torso_z_mps2_skewness': 'Torso Accel.',
 'accelerometry_torso_z_mps2_kurtosis': 'Torso Accel.',
 'accelerometry_torso_z_mps2_rms': 'Torso Accel.',
 'accelerometry_torso_z_mps2_sma': 'Torso Accel.',
 'accelerometry_torso_z_mps2_spectral_entropy': 'Torso Accel.',
 'accelerometry_torso_z_mps2_spectral_flux': 'Torso Accel.',
 'accelerometry_torso_z_mps2_spectral_centroid': 'Torso Accel.',
 'accelerometry_torso_z_mps2_low_freq_energy': 'Torso Accel.',
 'accelerometry_torso_z_mps2_mid_freq_energy': 'Torso Accel.',
 'accelerometry_torso_z_mps2_high_freq_energy': 'Torso Accel.',
 'accelerometry_torso_z_mps2_wavelet_energy_level_1': 'Torso Accel.',
 'accelerometry_torso_z_mps2_wavelet_entropy_level_1': 'Torso Accel.',
 'accelerometry_torso_z_mps2_wavelet_energy_level_2': 'Torso Accel.',
 'accelerometry_torso_z_mps2_wavelet_entropy_level_2': 'Torso Accel.',
 'accelerometry_torso_z_mps2_wavelet_energy_level_3': 'Torso Accel.',
 'accelerometry_torso_z_mps2_wavelet_entropy_level_3': 'Torso Accel.',
 'accelerometry_torso_z_mps2_wavelet_energy_level_4': 'Torso Accel.',
 'accelerometry_torso_z_mps2_wavelet_entropy_level_4': 'Torso Accel.',
 'accelerometry_torso_z_mps2_wavelet_energy_level_5': 'Torso Accel.',
 'accelerometry_torso_z_mps2_wavelet_entropy_level_5': 'Torso Accel.',
 'torso_magnitude_mean_y': 'Torso Accel.',
 'torso_magnitude_std_y': 'Torso Accel.',
 'torso_magnitude_max_y': 'Torso Accel.',
 'torso_magnitude_min_y': 'Torso Accel.',
 'torso_magnitude_range_y': 'Torso Accel.',
 'torso_magnitude_skewness_y': 'Torso Accel.',
 'torso_magnitude_kurtosis_y': 'Torso Accel.',
 'torso_magnitude_rms_y': 'Torso Accel.',
 'torso_magnitude_sma_y': 'Torso Accel.',
 'torso_magnitude_spectral_entropy_y': 'Torso Accel.',
 'torso_magnitude_spectral_flux_y': 'Torso Accel.',
 'torso_magnitude_spectral_centroid_y': 'Torso Accel.',
 'torso_magnitude_low_freq_energy_y': 'Torso Accel.',
 'torso_magnitude_mid_freq_energy_y': 'Torso Accel.',
 'torso_magnitude_high_freq_energy_y': 'Torso Accel.',
 'torso_magnitude_wavelet_energy_level_1_y': 'Torso Accel.',
 'torso_magnitude_wavelet_entropy_level_1_y': 'Torso Accel.',
 'torso_magnitude_wavelet_energy_level_2_y': 'Torso Accel.',
 'torso_magnitude_wavelet_entropy_level_2_y': 'Torso Accel.',
 'torso_magnitude_wavelet_energy_level_3_y': 'Torso Accel.',
 'torso_magnitude_wavelet_entropy_level_3_y': 'Torso Accel.',
 'torso_magnitude_wavelet_energy_level_4_y': 'Torso Accel.',
 'torso_magnitude_wavelet_entropy_level_4_y': 'Torso Accel.',
 'torso_magnitude_wavelet_energy_level_5_y': 'Torso Accel.',
 'torso_magnitude_wavelet_entropy_level_5_y': 'Torso Accel.',
 'ang_vel_mean': 'Head Movement',
 'ang_vel_std': 'Head Movement',
 'ang_vel_max': 'Head Movement',
 'ang_acc_mean': 'Head Movement',
 'ang_acc_std': 'Head Movement',
 'ang_jerk_mean': 'Head Movement',
 'motion_smoothness': 'Head Movement',
 'angular_speed_mean': 'Head Movement',
 'angular_speed_std': 'Head Movement',
 'fixation_duration_total': 'Eye Tracking',
 'fixation_mean': 'Eye Tracking',
 'fixation_std': 'Eye Tracking',
 'scan_frequency': 'Eye Tracking',
 'scan_amplitude': 'Eye Tracking',
 'scan_entropy': 'Eye Tracking',
 'dwell_cluster_variance': 'Eye Tracking',
 'yaw_skewness': 'Head Movement',
 'yaw_kurtosis': 'Head Movement',
 'pitch_variance': 'Head Movement',
 'roll_variance': 'Head Movement',
 'head_stability_index': 'Head Movement',
 'dominant_frequency': 'Head Movement',
 'spectral_entropy': 'Head Movement',
 'spectral_centroid': 'Head Movement',
 'spectral_spread': 'Head Movement',
 'band_power_low': 'Head Movement',
 'band_power_mid': 'Head Movement',
 'band_power_high': 'Head Movement',
 'trajectory_speed_mean': 'Head Movement',
 'trajectory_speed_std': 'Head Movement',
 'trajectory_curvature_mean': 'Head Movement',
 'trajectory_tortuosity': 'Head Movement',
 'head_displacement_magnitude': 'Head Movement',
 'vertical_scan_amplitude': 'Eye Tracking',
 'lateral_scan_amplitude': 'Eye Tracking',
 'forward_scan_amplitude': 'Eye Tracking',
 'scanpath_entropy': 'Eye Tracking'}
FEATURES = tuple(FEATURE_MODALITIES)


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


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean_json(value), indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(clean_json(value), sort_keys=True).encode()).hexdigest()


def versions():
    return dict(python=platform.python_version(), platform=platform.platform(),
                **{m.__name__: m.__version__ for m in
                   (np, pd, scipy, sklearn, xgb, optuna, joblib, matplotlib, openpyxl, threadpoolctl)})


def read_frame(path, sheet="data"):
    """Check raw headers before pandas can silently rename duplicate columns."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream))
        frame = pd.read_csv(path, float_precision="round_trip")
    elif path.suffix.lower() == ".xlsx":
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            header = list(next(book[sheet].iter_rows(values_only=True)))
        finally:
            book.close()
        frame = pd.read_excel(path, sheet_name=sheet)
    else:
        raise ValueError("Input must be .csv or .xlsx.")
    if len(header) != len(set(header)) or any(v is None or v == "" for v in header):
        raise ValueError("Duplicate or blank input column names require review.")
    if frame.empty:
        raise ValueError("Input has no rows.")
    return frame


def sensor_matrix(frame):
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate columns are not allowed.")
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing {len(missing)} sensor columns: {missing[:12]}")
    X = frame.loc[:, list(FEATURES)].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if X.shape[1] != 445 or set(FEATURES) & set(META):
        raise ValueError("Invalid embedded 445-feature sensor schema.")
    return X


def participant_info(y, g):
    people, first, counts = np.unique(g, return_index=True, return_counts=True)
    labels = np.asarray(y)[first]
    if any(np.unique(y[g == person]).size != 1 for person in people):
        raise ValueError("Labels must be constant within participants.")
    return people, labels, counts


def load_data(path, sheet="data", cohort="recorded"):
    frame = read_frame(path, sheet)
    for column in ("Subject", "run", "flight_hours"):
        if column not in frame:
            raise ValueError(f"Missing metadata {column}")
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column]).all():
            raise ValueError(f"{column} must be finite.")
    for column in ("Subject", "run"):
        if not np.equal(frame[column], np.floor(frame[column])).all():
            raise ValueError(f"{column} must contain integer IDs.")
        frame[column] = frame[column].astype(np.int64)
    if (frame.flight_hours < 0).any() or not frame.groupby("Subject").flight_hours.nunique().eq(1).all():
        raise ValueError("Hours must be nonnegative and constant within a participant.")
    if frame.duplicated(["Subject", "run"]).any():
        raise ValueError("Duplicate participant/run keys require review; no rows were dropped.")
    frame = frame.copy()
    frame["source_row"] = np.arange(len(frame))
    frame = frame.sort_values(["Subject", "run"], kind="stable").reset_index(drop=True)
    X = sensor_matrix(frame)
    y = frame.flight_hours.ge(HOURS_THRESHOLD).to_numpy(dtype=int)
    g = frame.Subject.to_numpy(dtype=np.int64)
    people, labels, counts = participant_info(y, g)
    cc = np.bincount(labels, minlength=2)
    if cc.min() < 5:
        raise ValueError("Five stratified outer folds require at least five pilots per class.")
    audit = dict(rows=len(frame), participants=len(people), novice_participants=int(cc[0]),
                 expert_participants=int(cc[1]), novice_runs=int(sum(y == 0)), expert_runs=int(sum(y == 1)),
                 sensor_features=len(FEATURES), hours_threshold=HOURS_THRESHOLD, cohort=cohort,
                 nonfinite_sensor_cells=int((~np.isfinite(X)).sum()),
                 all_missing_columns=[FEATURES[i] for i in np.flatnonzero((~np.isfinite(X)).all(axis=0))],
                 runs_by_subject=dict(zip(people.tolist(), counts.tolist())),
                 modalities=dict(Counter(FEATURE_MODALITIES.values())),
                 ignored_columns=[c for c in frame if c not in FEATURES and c not in META and c != "source_row"])
    if cohort == "recorded":
        actual = (len(frame), len(people), int(cc[0]), int(cc[1]), int(sum(y == 0)), int(sum(y == 1)))
        if actual != (419, 35, 24, 11, 287, 132):
            raise ValueError(f"Recorded cohort mismatch: {actual}; use --cohort custom only for an intentional new/test cohort.")
        if sorted(counts.tolist()) != [11] + [12] * 34:
            raise ValueError("The reference cohort contains 34 participants with 12 runs and one with 11 runs.")
    return frame, X, y, g, audit


def counts_receipt(y, g, indices):
    yy, gg = y[indices], g[indices]
    people, labels, _ = participant_info(yy, gg)
    return dict(subjects=people.tolist(), rows=len(yy), participants=len(people),
                novice_participants=int(sum(labels == 0)), expert_participants=int(sum(labels == 1)),
                novice_runs=int(sum(yy == 0)), expert_runs=int(sum(yy == 1)),
                row_fraction=len(yy) / len(y), participant_fraction=len(people) / len(np.unique(g)))


def grouped_splits(y, g, n_splits, seed):
    people, labels, _ = participant_info(y, g)
    if np.bincount(labels, minlength=2).min() < n_splits:
        raise ValueError(f"Cannot make {n_splits} stratified folds of participants; reduce --inner-folds.")
    result = []
    for number, (a, b) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(people, labels), 1):
        train = np.flatnonzero(np.isin(g, people[a]))
        test = np.flatnonzero(np.isin(g, people[b]))
        if set(g[train]) & set(g[test]) or len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
            raise ValueError("Invalid participant split.")
        result.append((train, test, dict(fold=number, train=counts_receipt(y, g, train),
                                         validation=counts_receipt(y, g, test))))
    if not np.array_equal(np.sort(np.concatenate([b for _, b, _ in result])), np.arange(len(y))):
        raise ValueError("Every run must occur exactly once in validation.")
    return result


def equal_participant_weights(g):
    people, counts = np.unique(g, return_counts=True)
    lookup = dict(zip(people, counts))
    return np.array([1.0 / lookup[s] for s in g])


def training_weights(y, g):
    """Mean 1; equal class mass and equal pilot mass within each class, once."""
    people, labels, counts = participant_info(y, g)
    cc = np.bincount(labels, minlength=2)
    if cc.min() == 0:
        raise ValueError("Both classes required for training weights.")
    lookup = {s: len(y) / (2.0 * cc[c] * n) for s, c, n in zip(people, labels, counts)}
    return np.array([lookup[s] for s in g])


def fit_preprocessor(X, g):
    clean = np.where(np.isfinite(X), X, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        medians = np.nanmedian(clean, axis=0)
    missing = ~np.isfinite(medians)
    medians[missing] = 0
    filled = np.where(np.isfinite(clean), clean, medians)
    # Explicit weighted moments avoid cancellation/negative variance in constant
    # columns with fractional weights. Constants remain present and become zero.
    participant_weights = equal_participant_weights(g)
    mean = np.average(filled, axis=0, weights=participant_weights)
    constant = np.ptp(filled, axis=0) == 0
    mean[constant] = filled[0, constant]
    variance = np.average((filled - mean) ** 2, axis=0, weights=participant_weights)
    scale = np.sqrt(variance)
    scale[constant | (scale == 0)] = 1.0
    return dict(medians=medians, mean=mean, scale=scale,
                all_missing_columns=np.flatnonzero(missing).tolist(),
                constant_columns=np.flatnonzero(constant).tolist(),
                n_features=X.shape[1], imputation="training-run median; zero if entirely missing",
                scaling="training-only participant-balanced mean and variance")


def transform(X, state, scaled=False):
    filled = np.where(np.isfinite(X), X, state["medians"])
    if scaled:
        filled = (filled - state["mean"]) / state["scale"]
    with np.errstate(over="ignore"):
        result = filled.astype(np.float32)
    if result.shape[1] != 445 or not np.isfinite(result).all():
        raise ValueError("Preprocessing produced invalid values or dimensions.")
    return result


def fixed_threshold(family):
    return 0.0 if family == "rbf_svm" else 0.5


def score_model(model, X, family):
    score = model.decision_function(X) if family == "rbf_svm" else model.predict_proba(X)[:, 1]
    if not np.isfinite(score).all():
        raise ValueError("Model returned nonfinite scores.")
    return np.asarray(score, dtype=float)


def make_model(family, config, seed):
    if family == "xgboost":
        return xgb.XGBClassifier(**config, objective="binary:logistic", tree_method="hist", eval_metric="logloss",
                                 random_state=seed, n_jobs=1, verbosity=0, scale_pos_weight=1.0,
                                 colsample_bytree=1.0, colsample_bylevel=1.0, colsample_bynode=1.0)
    if family == "logistic":
        # sklearn 1.9: default l1_ratio=0 means L2; no deprecated penalty argument.
        return LogisticRegression(**config, solver="lbfgs", max_iter=10000, tol=1e-6, class_weight=None,
                                  random_state=seed)
    if family in ("random_forest", "extra_trees"):
        cls = RandomForestClassifier if family == "random_forest" else ExtraTreesClassifier
        return cls(**config, bootstrap=(family == "random_forest"), class_weight=None,
                   random_state=seed, n_jobs=1)
    if family == "rbf_svm":
        # Default calibration is disabled. sklearn 1.9 deprecates even an
        # explicitly passed probability=False; omit it, then verify after fit.
        return SVC(**config, kernel="rbf", class_weight=None, cache_size=256,
                   tol=1e-4, random_state=seed)
    raise ValueError(f"Unknown family {family}")


def suggest_config(trial, family):
    if family == "xgboost":
        return dict(n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
                    max_depth=trial.suggest_int("max_depth", 1, 3),
                    learning_rate=trial.suggest_float("learning_rate", .015, .15, log=True),
                    min_child_weight=trial.suggest_float("min_child_weight", 2, 32, log=True),
                    subsample=trial.suggest_float("subsample", .7, 1),
                    gamma=trial.suggest_float("gamma", 0, 5),
                    reg_alpha=trial.suggest_float("reg_alpha", 1e-5, 10, log=True),
                    reg_lambda=trial.suggest_float("reg_lambda", 1, 100, log=True))
    if family == "logistic":
        return dict(C=trial.suggest_float("C", 1e-4, 10, log=True))
    if family in ("random_forest", "extra_trees"):
        return dict(n_estimators=trial.suggest_int("n_estimators", 200, 600, step=100),
                    max_depth=trial.suggest_int("max_depth", 2, 8),
                    min_samples_leaf=trial.suggest_float("min_samples_leaf", .02, .15),
                    max_features=trial.suggest_categorical("max_features", ["sqrt", .25, .5, 1.0]))
    return dict(C=trial.suggest_float("C", .001, 10, log=True),
                gamma=trial.suggest_float("gamma", 1e-5, .02, log=True))


def initial_config(family):
    if family == "xgboost":
        return dict(n_estimators=200, max_depth=2, learning_rate=.05, min_child_weight=8,
                    subsample=.85, gamma=.5, reg_alpha=.01, reg_lambda=10)
    if family == "logistic":
        return dict(C=.1)
    if family in ("random_forest", "extra_trees"):
        return dict(n_estimators=300, max_depth=4, min_samples_leaf=.05, max_features="sqrt")
    return dict(C=1., gamma=1. / 445)


def fit_model(family, config, seed, X, y, weights):
    model = make_model(family, config, seed)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X, y, sample_weight=weights)
    if model.n_features_in_ != 445:
        raise ValueError("A model lost sensor columns.")
    if family == "rbf_svm" and hasattr(model, "predict_proba"):
        raise ValueError("SVM probability calibration must remain disabled.")
    return model


def threshold_table(y, scores, g, reference):
    """Every possible >= decision partition, including no positive predictions."""
    w = equal_participant_weights(g)
    candidates = np.unique(np.r_[scores, reference, np.nextafter(scores.max(), np.inf)])
    decision = scores[None, :] >= candidates[:, None]
    recall = (decision[:, y == 1] @ w[y == 1]) / w[y == 1].sum()
    specificity = ((~decision[:, y == 0]) @ w[y == 0]) / w[y == 0].sum()
    # Treat numerical summation noise as a tie; never report rates above one.
    recall = np.round(np.clip(recall, 0, 1), 12)
    specificity = np.round(np.clip(specificity, 0, 1), 12)
    return pd.DataFrame(dict(threshold=candidates, expert_recall=recall, specificity=specificity))


def select_threshold(y, scores, g, floor, reference):
    table = threshold_table(y, scores, g, reference)
    feasible = table[table.specificity >= floor - 1e-12].copy()
    # Always feasible: threshold just above max(score) predicts every run novice.
    feasible["distance"] = abs(feasible.threshold - reference)
    row = feasible.sort_values(["expert_recall", "specificity", "distance", "threshold"],
                               ascending=[False, False, True, False], kind="stable").iloc[0]
    return dict(threshold=float(row.threshold), expert_recall=float(row.expert_recall),
                specificity=float(row.specificity), no_experts_detected=bool(row.expert_recall == 0)), table


def prepare_inner(X, y, g, n_splits, seed):
    cache, receipts = [], []
    for a, b, receipt in grouped_splits(y, g, n_splits, seed):
        state = fit_preprocessor(X[a], g[a])
        cache.append(dict(train=a, validation=b, y=y[a], weights=training_weights(y[a], g[a]), state=state,
                          A=transform(X[a], state), B=transform(X[b], state),
                          As=transform(X[a], state, True), Bs=transform(X[b], state, True)))
        receipt.update(all_missing_features=[FEATURES[i] for i in state["all_missing_columns"]], n_features=445)
        receipts.append(receipt)
    return cache, receipts


def inner_predictions(cache, y, family, config, seed):
    scores = np.full(len(y), np.nan)
    scaled = family in ("logistic", "rbf_svm")
    for index, fold in enumerate(cache):
        model = fit_model(family, config, seed + index, fold["As" if scaled else "A"], fold["y"], fold["weights"])
        scores[fold["validation"]] = score_model(model, fold["Bs" if scaled else "B"], family)
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete inner out-of-fold predictions.")
    return scores


def tune_family(cache, y, g, family, settings, seed, folder):
    folder.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=8, n_ei_candidates=32)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=optuna.pruners.NopPruner())
    study.enqueue_trial(initial_config(family))
    histories, best_scores = [], {}

    def objective(trial):
        started = time.monotonic()
        config = suggest_config(trial, family)
        scores = inner_predictions(cache, y, family, config, seed)
        operating, _ = select_threshold(y, scores, g, settings["specificity_floor"], fixed_threshold(family))
        auc = float(roc_auc_score(y, scores, sample_weight=equal_participant_weights(g)))
        trial.set_user_attr("operating", operating)
        trial.set_user_attr("participant_balanced_run_auc", auc)
        trial.set_user_attr("seconds", time.monotonic() - started)
        best_scores[trial.number] = scores
        return operating["expert_recall"]

    def progress(study_, trial):
        row = dict(trial=trial.number, state=trial.state.name, objective=trial.value,
                   params=trial.params, **trial.user_attrs)
        histories.append(row)
        save_json(histories, folder / "trials.json")
        if (trial.number + 1) % 8 == 0 or trial.number + 1 == settings["budgets"][family]:
            print(f"{folder.parent.name}/{family}: {trial.number + 1}/{settings['budgets'][family]} trials", flush=True)

    # Sequential trials: seed remains reproducible with multiple outer workers.
    study.optimize(objective, n_trials=settings["budgets"][family], n_jobs=1, callbacks=[progress])
    winner = min(study.trials, key=lambda t: (-t.value, -t.user_attrs["operating"]["specificity"],
                                             -t.user_attrs["participant_balanced_run_auc"], t.number))
    selected = dict(family=family, trial=winner.number, config=winner.params, **winner.user_attrs,
                    criterion="Max participant-balanced run recall with inner specificity >= floor; ties: specificity, AUC, earlier trial",
                    specificity_floor=settings["specificity_floor"], n_features=445,
                    score_kind="uncalibrated_margin" if family == "rbf_svm" else "uncalibrated_probability",
                    fixed_reference=fixed_threshold(family), calibration="none")
    scores = best_scores[winner.number]
    inner = pd.DataFrame(dict(Subject=g, true_label=y, score=scores))
    inner["inner_fold"] = 0
    for i, fold in enumerate(cache, 1):
        inner.loc[fold["validation"], "inner_fold"] = i
    inner.to_csv(folder / "selected_inner_predictions.csv", index=False)
    threshold_table(y, scores, g, fixed_threshold(family)).to_csv(folder / "inner_threshold_candidates.csv", index=False)
    pd.DataFrame([dict(trial=t.number, recall=t.value, specificity=t.user_attrs["operating"]["specificity"],
                       threshold=t.user_attrs["operating"]["threshold"],
                       auc=t.user_attrs["participant_balanced_run_auc"], **t.params) for t in study.trials]).to_csv(
                           folder / "trials.csv", index=False)
    save_json(selected, folder / "selected.json")
    return selected


def verify_completed(folder, fingerprint):
    path = Path(folder) / "completion.json"
    if not path.exists():
        return False
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt["fingerprint"] != fingerprint:
        raise ValueError(f"Mismatched completion record: {folder}; choose a fresh --output.")
    for relative, expected in receipt["artifacts"].items():
        artifact = Path(folder) / relative
        if not artifact.is_file() or sha256(artifact) != expected:
            raise ValueError(f"Missing or changed completed artifact: {artifact}; restore it or choose a fresh --output.")
    return True


def complete_folder(folder, fingerprint, **extra):
    files = {p.relative_to(folder).as_posix(): sha256(p) for p in sorted(folder.rglob("*"))
             if p.is_file() and p.name != "completion.json" and not p.name.endswith(".tmp")}
    save_json(dict(fingerprint=fingerprint, artifacts=files, finished_utc=datetime.now(timezone.utc).isoformat(),
                   **extra), folder / "completion.json")


def fit_task(number, source, sheet, output, settings, fingerprint):
    """One isolated outer fold, or number=0 for separate full-cohort final fits."""
    folder = Path(output) / (f"fold_{number:02d}" if number else "final_models")
    manifest = json.loads((Path(output) / "run_manifest.json").read_text(encoding="utf-8"))
    if sha256(source) != manifest["data_sha256"] or sha256(__file__) != manifest["code_sha256"]:
        raise ValueError("Input or script changed while the run was active.")
    if verify_completed(folder, fingerprint):
        print(f"Verified completed {folder.name}; skipping.", flush=True)
        return str(folder)
    folder.mkdir(parents=True, exist_ok=True)
    frame, X, y, g, _ = load_data(source, sheet, settings["cohort"])
    if number:
        a, b, split = grouped_splits(y, g, 5, settings["seed"])[number - 1]
    else:
        a, b = np.arange(len(y)), np.array([], dtype=int)
        split = dict(note="Separate full-cohort deployment fit, never an evaluation estimate",
                     train=counts_receipt(y, g, a))
    seed = settings["seed"] + 1000 * (number if number else 6)
    # All data handed to the tuner belong to this task's TRAINING participants.
    cache, inner_receipts = prepare_inner(X[a], y[a], g[a], settings["inner_folds"], seed)
    save_json(dict(outer=split, inner=inner_receipts), folder / "splits.json")
    state = fit_preprocessor(X[a], g[a])
    weights = training_weights(y[a], g[a])
    save_json(state, folder / "preprocessor.json")
    pd.DataFrame(dict(Subject=g[a], run=frame.iloc[a].run.to_numpy(), label=y[a], weight=weights)).to_csv(
        folder / "training_weights.csv", index=False)
    predictions = []
    for index, family in enumerate(FAMILIES):
        family_seed = seed + index * 10000
        selected = tune_family(cache, y[a], g[a], family, settings, family_seed, folder / family)
        scaled = family in ("logistic", "rbf_svm")
        model = fit_model(family, selected["config"], family_seed, transform(X[a], state, scaled), y[a], weights)
        threshold = selected["operating"]["threshold"]
        bundle = dict(model=model, state=state, family=family, features=list(FEATURES),
                      threshold=threshold, fixed_threshold=fixed_threshold(family), selected=selected,
                      fingerprint=fingerprint, versions=versions(), training_subjects=np.unique(g[a]).tolist(),
                      purpose="outer_evaluation" if number else "full_cohort_inference", hours_threshold=1000.)
        joblib.dump(bundle, folder / family / "model.joblib", compress=3)
        if family == "xgboost":
            model.get_booster().save_model(folder / family / "model.ubj")
        if number:
            scores = score_model(model, transform(X[b], state, scaled), family)
            predictions.append(prediction_frame(frame.iloc[b], y[b], family, number, scores, threshold))
    if number:
        _, participant_labels, _ = participant_info(y[a], g[a])
        prevalence = float(participant_labels.mean())
        majority = float(prevalence > .5)  # Ties resolve novice by specification.
        for family, score in (("majority", majority), ("prevalence", prevalence)):
            predictions.append(prediction_frame(frame.iloc[b], y[b], family, number,
                                                 np.full(len(b), score), .5))
        pd.concat(predictions, ignore_index=True).to_csv(folder / "outer_predictions.csv", index=False)
    save_json(dict(n_features=445, feature_names=list(FEATURES), families=FAMILIES,
                   learned_transforms="Fitted independently inside each training split",
                   weighting="N/(2 * participants_in_class * runs_for_participant)",
                   additional_class_weight=None, xgboost_scale_pos_weight=1,
                   calibration="none; SVC native margins with calibration disabled", seed=seed, settings=settings,
                   native_pools=[{k: info.get(k) for k in ("internal_api", "num_threads", "version")}
                                 for info in threadpoolctl.threadpool_info()],
                   scope="outer_fold" if number else "separate_full_cohort_fit"), folder / "receipt.json")
    complete_folder(folder, fingerprint, fold=number, n_features=445, primary_models=5)
    return str(folder)


def prediction_frame(frame, y, family, fold, scores, threshold):
    result = pd.DataFrame(dict(source_row=frame.source_row.to_numpy(), Subject=frame.Subject.to_numpy(),
                               run=frame.run.to_numpy(), true_label=y, model=family, fold=fold,
                               score=scores, threshold=threshold, fixed_threshold=fixed_threshold(family)))
    result["pred_tuned"] = (scores >= threshold).astype(int)
    result["pred_fixed"] = (scores >= fixed_threshold(family)).astype(int)
    result["score_kind"] = ("uncalibrated_margin" if family == "rbf_svm" else
                            "hard_label" if family == "majority" else
                            "training_participant_prevalence" if family == "prevalence" else "uncalibrated_probability")
    return result


def aggregate_participants(runs):
    keys = ["model", "Subject"]
    for c in ("true_label", "fold", "threshold", "fixed_threshold"):
        if not runs.groupby(keys)[c].nunique().eq(1).all():
            raise ValueError(f"Inconsistent {c} within a participant/model.")
    people = runs.groupby(keys, sort=True).agg(true_label=("true_label", "first"), fold=("fold", "first"),
        score=("score", "mean"), threshold=("threshold", "first"), fixed_threshold=("fixed_threshold", "first"),
        n_runs=("run", "size"), score_kind=("score_kind", "first")).reset_index()
    people["pred_tuned"] = (people.score >= people.threshold).astype(int)
    people["pred_fixed"] = (people.score >= people.fixed_threshold).astype(int)
    return people


def metric_values(y, score, predicted, probability, weights=None):
    """Weighted metrics; bootstrap weights are whole-pilot replication counts.

    AUC/AP use grouped score ties. Independently cross-checked against sklearn.
    Undefined precision/NPV return NaN; F1 and degenerate MCC follow zero convention.
    """
    y, score, predicted = np.asarray(y, int), np.asarray(score, float), np.asarray(predicted, int)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    tp, fn = w[(y == 1) & (predicted == 1)].sum(), w[(y == 1) & (predicted == 0)].sum()
    tn, fp = w[(y == 0) & (predicted == 0)].sum(), w[(y == 0) & (predicted == 1)].sum()
    def ratio(a, b):
        return a / b if b > 0 else np.nan
    recall, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    result = dict(accuracy=ratio(tp + tn, w.sum()), expert_recall=recall, specificity=specificity,
                  false_positive_rate=1 - specificity, balanced_accuracy=(recall + specificity) / 2,
                  precision=ratio(tp, tp + fp), negative_predictive_value=ratio(tn, tn + fn),
                  f1=ratio(2 * tp, 2 * tp + fp + fn), mcc=(tp * tn - fp * fn) / denom if denom else 0.)
    order = np.argsort(score, kind="stable")
    unique, starts = np.unique(score[order], return_index=True)
    positive = np.add.reduceat(w[order] * y[order], starts)
    negative = np.add.reduceat(w[order] * (1 - y[order]), starts)
    npos, nneg = positive.sum(), negative.sum()
    result["roc_auc"] = ratio(np.sum(positive * (np.cumsum(negative) - .5 * negative)), npos * nneg)
    cp, cn = np.cumsum(positive[::-1]), np.cumsum(negative[::-1])
    precision = np.divide(cp, cp + cn, out=np.zeros_like(cp), where=(cp + cn) > 0)
    result["average_precision"] = ratio(np.sum(positive[::-1] * precision), npos)
    if probability:
        if ((score < 0) | (score > 1)).any():
            raise ValueError("Probability diagnostics require scores in [0,1].")
        p = np.clip(score, np.finfo(float).eps, 1 - np.finfo(float).eps)
        result["brier"] = float(np.average((score - y) ** 2, weights=w))
        result["log_loss"] = float(np.average(-(y * np.log(p) + (1 - y) * np.log(1 - p)), weights=w))
    return result


def bootstrap_counts(y, g, draws, seed):
    """Stratified resampling of PEOPLE, preserving all runs for each draw."""
    people, labels, _ = participant_info(y, g)
    rng = np.random.default_rng(seed)
    counts = np.zeros((draws, len(people)), dtype=int)
    for c in (0, 1):
        ix = np.flatnonzero(labels == c)
        counts[:, ix] = rng.multinomial(len(ix), np.ones(len(ix)) / len(ix), size=draws)
    inverse = np.searchsorted(people, g)
    return people, counts, inverse


def confusion_record(y, pred):
    return dict(tn=int(sum((y == 0) & (pred == 0))), fp=int(sum((y == 0) & (pred == 1))),
                fn=int(sum((y == 1) & (pred == 0))), tp=int(sum((y == 1) & (pred == 1))))


def metric_table(frame, grain, settings, intervals=True):
    rows = []
    for family in ALL_MODELS:
        d = frame[frame.model == family].sort_values(["Subject"] + (["run"] if grain == "run" else []))
        y, s, g = d.true_label.to_numpy(int), d.score.to_numpy(), d.Subject.to_numpy()
        probability = family not in ("rbf_svm", "majority")
        people, counts, inverse = bootstrap_counts(y, g, settings["bootstraps"] if intervals else 0, settings["seed"] + 987)
        for operating in ("tuned", "fixed"):
            pred = d[f"pred_{operating}"].to_numpy(int)
            estimate = metric_values(y, s, pred, probability)
            simulated = [metric_values(y, s, pred, probability, weights=draw[inverse]) for draw in counts]
            for metric, value in estimate.items():
                values = np.array([v[metric] for v in simulated])
                finite = values[np.isfinite(values)]
                lo, hi = np.quantile(finite, [.025, .975]) if finite.size else (np.nan, np.nan)
                rows.append(dict(grain=grain, model=family, operating=operating, metric=metric, estimate=value,
                    ci_low=lo, ci_high=hi, finite_bootstraps=len(finite), requested_bootstraps=len(counts),
                    n_observations=len(d), n_participants=len(people), n_expert_observations=int(sum(y == 1)),
                    n_novice_observations=int(sum(y == 0)), **confusion_record(y, pred)))
    return pd.DataFrame(rows)


def reliability_table(frame, grain):
    rows = []
    for family in (*FAMILIES[:-1], "prevalence"):
        d = frame[frame.model == family]
        bins = np.minimum((d.score.to_numpy() * 5).astype(int), 4)
        for b in range(5):
            subset = d[bins == b]
            rows.append(dict(grain=grain, model=family, bin=b, lower=b / 5, upper=(b + 1) / 5,
                             n_observations=len(subset), n_participants=subset.Subject.nunique(),
                             mean_score=subset.score.mean(), observed_expert_fraction=subset.true_label.mean()))
    return pd.DataFrame(rows)


def save_figure(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_figures(runs, people, metrics, reliability, folder, synthetic=False):
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#665A00", "#444444", "#888888"]
    styles = ["-", "--", "-.", ":", "-", "--", ":"]
    flag = "SYNTHETIC SOFTWARE CHECK — " if synthetic else ""
    for grain, frame in (("run", runs), ("participant", people)):
        n = len(frame[frame.model == FAMILIES[0]])
        npilots = frame.Subject.nunique()
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), constrained_layout=True)
        for i, family in enumerate(ALL_MODELS):
            d = frame[frame.model == family]
            fpr, tpr, _ = roc_curve(d.true_label, d.score)
            precision, recall, _ = precision_recall_curve(d.true_label, d.score)
            m = metrics[(metrics.grain == grain) & (metrics.model == family) & (metrics.operating == "tuned")].set_index("metric")
            axes[0].plot(fpr, tpr, color=colors[i], ls=styles[i], label=f"{LABELS[family]} ({m.loc['roc_auc','estimate']:.2f})")
            axes[1].step(recall, precision, where="post", color=colors[i], ls=styles[i], label=f"{LABELS[family]} ({m.loc['average_precision','estimate']:.2f})")
        axes[0].plot([0, 1], [0, 1], color="#AAAAAA", lw=1)
        prevalence = frame[frame.model == FAMILIES[0]].true_label.mean()
        axes[1].axhline(prevalence, color="#AAAAAA", lw=1)
        for ax in axes:
            ax.set(xlim=(0, 1), ylim=(0, 1.03))
            ax.grid(alpha=.15)
            ax.legend(fontsize=8, loc="lower right" if ax == axes[0] else "lower left")
        axes[0].set(xlabel="False positive rate", ylabel="Expert recall", title="ROC (legend: AUC)")
        axes[1].set(xlabel="Expert recall", ylabel="Expert precision", title="Precision–recall (legend: AP)")
        fig.suptitle(f"{flag}Pooled outer predictions • {grain} level\n{n} observations, {npilots} participants; SVM uses uncalibrated margins", fontsize=12)
        save_figure(fig, folder, f"{grain}_roc_pr")

        fig, axes = plt.subplots(2, 5, figsize=(14, 6.5), constrained_layout=True)
        for j, family in enumerate(FAMILIES):
            d = frame[frame.model == family]
            for i, operating in enumerate(("tuned", "fixed")):
                c = confusion_record(d.true_label.to_numpy(), d[f"pred_{operating}"].to_numpy())
                values = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
                ax = axes[i, j]
                ax.imshow(values / values.sum(axis=1, keepdims=True), vmin=0, vmax=1, cmap="Blues")
                for (r, col), v in np.ndenumerate(values):
                    frac = v / values[r].sum()
                    ax.text(col, r, f"{v}\n{frac:.0%}", ha="center", va="center", color="white" if frac > .55 else "black")
                ref = "0 margin" if family == "rbf_svm" else "0.5"
                ax.set(title=f"{LABELS[family]}\n{'Inner-tuned' if i == 0 else 'Fixed ' + ref}",
                       xticks=[0, 1], xticklabels=["Novice", "Expert"], yticks=[0, 1], yticklabels=["Novice", "Expert"])
                ax.set_xlabel("Predicted")
                if j == 0:
                    ax.set_ylabel("True class")
        fig.suptitle(f"{flag}{grain.capitalize()} confusion matrices • counts and within-class percentages\n{n} observations clustered in {npilots} participants", fontsize=12)
        save_figure(fig, folder, f"{grain}_confusion")

        fig, axes = plt.subplots(1, 3, figsize=(13, 5.3), constrained_layout=True)
        for ax, metric, title in zip(axes, ["expert_recall", "specificity", "balanced_accuracy"],
                                     ["Expert recall", "Novice specificity", "Balanced accuracy"]):
            for i, operating in enumerate(("tuned", "fixed")):
                d = metrics[(metrics.grain == grain) & (metrics.operating == operating) & (metrics.metric == metric)].set_index("model").loc[list(ALL_MODELS)]
                yy = np.arange(len(d)) + (i - .5) * .20
                for pos, row in zip(yy, d.itertuples()):
                    ax.hlines(pos, row.ci_low, row.ci_high, color=colors[i], lw=1.4)
                    ax.plot(row.estimate, pos, "o" if i == 0 else "s", color=colors[i], ms=5)
                ax.plot([], [], "o" if i == 0 else "s", color=colors[i], label="Inner-tuned" if i == 0 else "Fixed reference")
            ax.set(yticks=np.arange(len(ALL_MODELS)), yticklabels=[LABELS[f] for f in ALL_MODELS], xlim=(-.03, 1.03), title=title)
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=.2)
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, fontsize=9, loc="lower center", bbox_to_anchor=(.5, -.12), ncol=2)
        fig.suptitle(f"{flag}{grain.capitalize()} estimates with conditional 95% participant-bootstrap intervals\nWhole pilots resampled within class; no refitting uncertainty", fontsize=12)
        save_figure(fig, folder, f"{grain}_intervals")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.3), constrained_layout=True)
    for ax, grain in zip(axes, ("run", "participant")):
        for i, family in enumerate((*FAMILIES[:-1], "prevalence")):
            d = reliability[(reliability.grain == grain) & (reliability.model == family) & (reliability.n_observations > 0)]
            ax.plot(d.mean_score, d.observed_expert_fraction, marker=["o", "s", "^", "D", "v"][i], color=colors[i], ls=styles[i], label=LABELS[family])
        ax.plot([0, 1], [0, 1], color="#AAAAAA", ls="--")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted score", ylabel="Observed expert fraction", title=f"{grain.capitalize()} level")
        ax.legend(fontsize=8)
        ax.grid(alpha=.15)
    fig.suptitle(f"{flag}Reliability diagnostic • five fixed bins\nClass-weighted scores are uncalibrated; SVM margins excluded; bin counts in CSV", fontsize=12)
    save_figure(fig, folder, "probability_reliability")


def summarize(output, source, sheet, settings, fingerprint):
    output = Path(output)
    frame, _, y, g, audit = load_data(source, sheet, settings["cohort"])
    parts = []
    for fold in range(1, 6):
        folder = output / f"fold_{fold:02d}"
        if not verify_completed(folder, fingerprint):
            raise ValueError(f"Incomplete outer fold {fold}")
        parts.append(pd.read_csv(folder / "outer_predictions.csv", float_precision="round_trip"))
    runs = pd.concat(parts, ignore_index=True).sort_values(["model", "Subject", "run"]).reset_index(drop=True)
    expected_keys = set(zip(frame.Subject, frame.run))
    for family in ALL_MODELS:
        d = runs[runs.model == family]
        if len(d) != len(frame) or d.duplicated(["Subject", "run"]).any() or set(zip(d.Subject, d.run)) != expected_keys:
            raise ValueError("Outer predictions must cover every run exactly once per model.")
        lookup = frame.assign(true_label=y).set_index(["Subject", "run"]).true_label
        if not np.array_equal(lookup.loc[list(zip(d.Subject, d.run))].to_numpy(), d.true_label.to_numpy()):
            raise ValueError("Prediction labels do not match source labels.")
    people = aggregate_participants(runs)
    folder = output / "evaluation"
    folder.mkdir(exist_ok=True)
    runs.to_csv(folder / "pooled_run_predictions.csv", index=False)
    people.to_csv(folder / "pooled_participant_predictions.csv", index=False)
    print("Summarizing pooled predictions with whole-participant bootstrap intervals...", flush=True)
    metrics = pd.concat([metric_table(runs, "run", settings), metric_table(people, "participant", settings)], ignore_index=True)
    metrics.to_csv(folder / "metrics_with_cluster_intervals.csv", index=False)
    fold_metrics = []
    for fold in range(1, 6):
        for grain, data in (("run", runs), ("participant", people)):
            d = metric_table(data[data.fold == fold], grain, settings, intervals=False)
            d["fold"] = fold
            fold_metrics.append(d)
    pd.concat(fold_metrics, ignore_index=True).to_csv(folder / "per_fold_metrics.csv", index=False)
    confusion = metrics.drop_duplicates(["grain", "model", "operating"])[
        ["grain", "model", "operating", "n_observations", "n_participants", "n_expert_observations", "n_novice_observations", "tn", "fp", "fn", "tp"]]
    confusion.to_csv(folder / "confusion_counts.csv", index=False)
    reliability = pd.concat([reliability_table(runs, "run"), reliability_table(people, "participant")], ignore_index=True)
    reliability.to_csv(folder / "reliability_bins.csv", index=False)
    make_figures(runs, people, metrics, reliability, folder / "figures", synthetic=settings["synthetic_test"])
    lines = ["# Exploratory nested five-fold evaluation", "",
             f"{audit['rows']} runs clustered in {audit['participants']} participants. Expert = recorded flight_hours >=1000.",
             "Primary: pooled run predictions, exactly once per run per family. Secondary: mean score per participant using that participant's outer-fold threshold.",
             f"Inner selection: participant-balanced run expert recall subject to specificity >={settings['specificity_floor']:.2f}; this is an analysis choice, not a validated requirement or an outer-performance guarantee.",
             "", "| Model | Rule | Run AUC | Expert recall | Specificity | False positives | Missed experts |", "|---|---|---:|---:|---:|---:|---:|"]
    for family in ALL_MODELS:
        for rule in ("tuned", "fixed"):
            d = metrics[(metrics.grain == "run") & (metrics.model == family) & (metrics.operating == rule)].set_index("metric")
            r = d.iloc[0]
            lines.append(f"| {LABELS[family]} | {rule} | {d.loc['roc_auc','estimate']:.3f} | {d.loc['expert_recall','estimate']:.3f} | {d.loc['specificity','estimate']:.3f} | {int(r.fp)}/{int(r.n_novice_observations)} | {int(r.fn)}/{int(r.n_expert_observations)} |")
    lines += ["", "Fixed reference is 0.5 for probability models and zero for the native SVM margin. Baselines use the same fixed rule in both rows.",
              "Full estimates, 95% intervals, confusion counts and denominators are in evaluation/ CSV files. Curves and figures are PNG/PDF.",
              "", "## Interpretation limits", "",
              "This revised specification was motivated by the prior LOSO analysis. It is exploratory, not preregistered confirmation. A new split does not guarantee better generalization.",
              "Only 35 independent pilots (11 experts in the recorded cohort) support inference. Training cohorts overlap; five fold estimates are not five independent experiments. Do not use a naive fold t-test or a binomial interval treating runs as independent people.",
              "Intervals resample whole participants within class from frozen outer predictions. They condition on the observed class composition, selected split and fitted models; they omit retraining, model-selection and between-split uncertainty. Precision intervals omit bootstrap samples with no predicted positives; finite counts are reported.",
              "The specificity safeguard applies to pooled participant-balanced INNER validation runs, not to every fold, aggregated participant, future cohort or outer predictions. No-expert inner solutions are retained and flagged rather than relaxing the floor.",
              "Pooled AUC/AP compare scores from separately fitted folds. This is particularly limited for uncalibrated SVM margins; per-fold AUC/AP are also supplied. No probability diagnostics are applied to SVM margins.",
              "Class-balanced model probabilities are not automatically calibrated to real-world prevalence. Brier/log loss and reliability curves are diagnostics, not proof of calibration. No post-hoc outer-test calibration is performed.",
              "All five families are reported. No outer-test winner is selected or given an independent-performance claim. Fixed-threshold and tuned rows share the same selected hyperparameters and scores; this is not a separate fixed-threshold tuning experiment.",
              "The 445 inputs include physiology, eye tracking and movement. These comparisons do not isolate physiology or establish an advantage of sensor fusion. Hours are an experience proxy; protocol, acquisition details and ethics claims in the original manuscript remain unverified.",
              "Full-cohort final models, if requested, have separate inner searches and refits; their training fits are not evaluation results. No classifier significance tests or relabeling are performed."]
    if settings["cohort"] == "custom":
        lines.insert(2, "CUSTOM COHORT: these are not results for the recorded pilot study.")
    if settings["synthetic_test"]:
        lines.insert(2, "SYNTHETIC SOFTWARE CHECK: these are not scientific findings.")
    (folder / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    complete_folder(folder, fingerprint, observations=len(frame), participants=len(np.unique(g)))
    return metrics


def split_plan(frame, y, g, settings):
    outer = grouped_splits(y, g, 5, settings["seed"])
    assignments = frame[["source_row", "Subject", "run"]].copy()
    assignments["true_label"] = y
    assignments["outer_fold"] = 0
    plan, rows = [], []
    for number, (a, b, receipt) in enumerate(outer, 1):
        assignments.loc[b, "outer_fold"] = number
        inner = grouped_splits(y[a], g[a], settings["inner_folds"], settings["seed"] + number * 1000)
        plan.append(dict(outer=receipt, inner=[item[2] for item in inner]))
        for role in ("train", "validation"):
            row = dict(fold=number, role="outer_test" if role == "validation" else "outer_train", **receipt[role])
            row["subjects"] = ",".join(map(str, row["subjects"]))
            rows.append(row)
    return assignments, plan, pd.DataFrame(rows)


def configuration(args):
    return dict(seed=args.seed, inner_folds=args.inner_folds, specificity_floor=args.specificity_floor,
                budgets={family: getattr(args, family + "_trials") for family in FAMILIES},
                bootstraps=args.bootstraps, cohort=args.cohort, outer_folds=5,
                final_models=not args.no_final, synthetic_test=args.synthetic_test, version=VERSION)


def validate_arguments(args):
    if hasattr(args, "inner_folds") and args.inner_folds < 2:
        raise ValueError("--inner-folds must be at least 2.")
    if hasattr(args, "specificity_floor") and not 0 <= args.specificity_floor <= 1:
        raise ValueError("--specificity-floor must be in [0,1].")
    if hasattr(args, "bootstraps") and args.bootstraps < 20:
        raise ValueError("Use at least 20 bootstraps (2000 default; small counts only for software checks).")
    if hasattr(args, "workers") and not 1 <= args.workers <= 5:
        raise ValueError("--workers must be between 1 and 5.")
    if hasattr(args, "seed") and not 0 <= args.seed < 2**32 - 100000:
        raise ValueError("Seed outside supported range.")
    for family in FAMILIES:
        if hasattr(args, family + "_trials") and getattr(args, family + "_trials") < 1:
            raise ValueError("Every model needs at least one trial.")


@contextmanager
def output_lock(output):
    """OS releases the lock after crashes; a stale filename does not block resume."""
    output.mkdir(parents=True, exist_ok=True)
    stream = (output / ".run.lock").open("a+b")
    stream.seek(0, 2)
    if stream.tell() == 0:
        stream.write(b"0")
        stream.flush()
    stream.seek(0)
    locked = False
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked = True
        yield
    except OSError as exc:
        if not locked:
            raise RuntimeError("Another process has this output directory locked.") from exc
        raise
    finally:
        if locked:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def run_check(args):
    frame, X, y, g, audit = load_data(args.input, args.sheet, args.cohort)
    settings = configuration(args)
    assignments, plan, counts = split_plan(frame, y, g, settings)
    folder = Path(args.output).resolve()
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Check output must be a new or empty directory; choose a fresh --output.")
    folder.mkdir(parents=True, exist_ok=True)
    audit.update(source=str(Path(args.input).resolve()), source_sha256=sha256(args.input),
                 code_sha256=sha256(__file__), package_versions=versions(), training_performed=False)
    save_json(audit, folder / "data_audit.json")
    save_json(plan, folder / "nested_split_plan.json")
    assignments.to_csv(folder / "outer_assignments.csv", index=False)
    counts.to_csv(folder / "outer_split_counts.csv", index=False)
    print(json.dumps(clean_json(audit), indent=2), flush=True)
    print(counts.drop(columns="subjects").to_string(index=False), flush=True)
    print(f"Checked all nested split groups/classes and {X.shape[1]} inputs; NO TRAINING. Saved {folder}", flush=True)


def run_train(args):
    output, source = Path(args.output).resolve(), Path(args.input).resolve()
    settings = configuration(args)
    frame, _, y, g, audit = load_data(source, args.sheet, args.cohort)
    assignments, plan, counts = split_plan(frame, y, g, settings)
    # Validate the final search as well before spending time on outer tasks.
    if settings["final_models"]:
        grouped_splits(y, g, settings["inner_folds"], settings["seed"] + 6000)
    expected = dict(code_sha256=sha256(__file__), data_sha256=sha256(source), source=str(source),
                    sheet=args.sheet, settings=settings, packages=versions(), features=list(FEATURES),
                    thread_policy="native and estimator threads=1; sequential Optuna trials; spawn outer workers")
    fingerprint = digest(expected)
    expected["fingerprint"] = fingerprint
    with output_lock(output):
        manifest_path = output / "run_manifest.json"
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not args.resume:
                raise ValueError("Output already has a run; use --resume with identical settings or a fresh --output.")
            if old != clean_json(expected):
                raise ValueError("Resume refused: code, data, protocol or environment changed. Choose a fresh --output.")
        else:
            if args.resume:
                raise ValueError("No existing manifest to resume. Run without --resume in a fresh --output.")
            if any(p.name != ".run.lock" for p in output.iterdir()):
                raise ValueError("Output is nonempty and has no matching manifest. Choose a fresh --output.")
            save_json(expected, manifest_path)
            shutil.copyfile(__file__, output / "script_snapshot.py")
            save_json(audit, output / "data_audit.json")
            save_json(FEATURE_MODALITIES, output / "feature_manifest.json")
            save_json(plan, output / "nested_split_plan.json")
            assignments.to_csv(output / "outer_assignments.csv", index=False)
            counts.to_csv(output / "outer_split_counts.csv", index=False)
        if (output / "completion.json").exists():
            verify_completed(output, fingerprint)
            print(f"Entire run verified complete: {output}", flush=True)
            return
        pending = [i for i in range(1, 6) if not verify_completed(output / f"fold_{i:02d}", fingerprint)]
        print(f"Five outer folds; {len(pending)} pending. {len(y)} runs / {len(np.unique(g))} pilots. All five model families.", flush=True)
        if args.workers == 1:
            for number in pending:
                fit_task(number, source, args.sheet, output, settings, fingerprint)
        elif pending:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(pending)),
                                     mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = [pool.submit(fit_task, number, source, args.sheet, output, settings, fingerprint) for number in pending]
                for future in as_completed(futures):
                    print(f"Completed {future.result()}", flush=True)
        if sha256(source) != expected["data_sha256"] or sha256(__file__) != expected["code_sha256"]:
            raise ValueError("Source or code changed during training; do not combine these results.")
        if not verify_completed(output / "evaluation", fingerprint):
            summarize(output, source, args.sheet, settings, fingerprint)
        if settings["final_models"]:
            print("Separate full-cohort inner searches and final refits (not performance evaluation).", flush=True)
            fit_task(0, source, args.sheet, output, settings, fingerprint)
        # The persistent lock file is excluded; all meaningful outputs are hashed.
        artifacts = {p.relative_to(output).as_posix(): sha256(p) for p in sorted(output.rglob("*"))
                     if p.is_file() and p != output / "completion.json" and p.name != ".run.lock" and not p.name.endswith(".tmp")}
        save_json(dict(fingerprint=fingerprint, artifacts=artifacts, outer_folds=5,
                       rows=len(y), participants=len(np.unique(g)), final_models=settings["final_models"],
                       finished_utc=datetime.now(timezone.utc).isoformat()), output / "completion.json")
        print(f"Completed: {output / 'evaluation' / 'SUMMARY.md'}", flush=True)


def predict(args):
    """No hours/labels needed. User selects a family; no hidden outer winner."""
    frame = read_frame(args.input, args.sheet)
    X = sensor_matrix(frame)
    model_dir = Path(args.model_dir).resolve()
    receipt_path = model_dir / "completion.json"
    if not receipt_path.exists():
        raise ValueError("Final model directory is incomplete; completion.json is required.")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    verify_completed(model_dir, receipt["fingerprint"])
    bundle_path = model_dir / args.family / "model.joblib"
    # joblib can execute code; only load bundles you created and trust.
    bundle = joblib.load(bundle_path)
    if bundle["purpose"] != "full_cohort_inference" or bundle["features"] != list(FEATURES):
        raise ValueError("Inference requires the matching full-cohort, all-feature bundle.")
    if bundle["versions"] != versions():
        raise ValueError("Model package environment changed. Use the training environment for inference.")
    if bundle["fingerprint"] != receipt["fingerprint"] or bundle["family"] != args.family:
        raise ValueError("Inconsistent final model identity.")
    with threadpool_limits(limits=1):
        scores = score_model(bundle["model"], transform(X, bundle["state"], args.family in ("logistic", "rbf_svm")), args.family)
    result = pd.DataFrame(dict(input_row=np.arange(len(frame)), model=args.family, expert_score=scores,
                               score_kind=bundle["selected"]["score_kind"], threshold=bundle["threshold"],
                               fixed_threshold=bundle["fixed_threshold"],
                               predicted_expert=(scores >= bundle["threshold"]).astype(int),
                               predicted_expert_fixed=(scores >= bundle["fixed_threshold"]).astype(int)))
    for column in ("Subject", "run"):
        if column in frame:
            result[column] = frame[column].to_numpy()
    destination = Path(args.predictions).resolve()
    participant_path = destination.with_name(destination.stem + "_participants.csv")
    if destination.exists() or ("Subject" in result and participant_path.exists()):
        raise ValueError("Prediction output exists. Choose a fresh --predictions path.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if "Subject" in result:
        if result.Subject.isna().any():
            raise ValueError("Optional Subject must be present for every row when aggregating.")
        people = result.groupby("Subject").agg(expert_score=("expert_score", "mean"), n_runs=("expert_score", "size")).reset_index()
        people["threshold"] = bundle["threshold"]
        people["fixed_threshold"] = bundle["fixed_threshold"]
        people["predicted_expert"] = (people.expert_score >= bundle["threshold"]).astype(int)
        people["predicted_expert_fixed"] = (people.expert_score >= bundle["fixed_threshold"]).astype(int)
        people["score_kind"] = bundle["selected"]["score_kind"]
        people.to_csv(participant_path, index=False)
    result.to_csv(destination, index=False)
    print(f"Saved {len(result)} sensor-only predictions: {destination}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("check", "train"):
        c = sub.add_parser(command, help="Validate schema/splits without fitting" if command == "check" else "Run nested evaluation and separate final fits",
                           formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        c.add_argument("--input", type=Path, required=True)
        c.add_argument("--sheet", default="data")
        c.add_argument("--output", type=Path, default=ROOT / "check_recorded_cohort" if command == "check" else DEFAULT_OUTPUT)
        c.add_argument("--cohort", choices=["recorded", "custom"], default="recorded", help="Recorded enforces the supplied 419-run / 35-pilot cohort")
        c.add_argument("--synthetic-test", action="store_true", help="Mark figures/summary as synthetic software checks; never use for real findings")
        c.add_argument("--seed", type=int, default=20261012)
        c.add_argument("--inner-folds", type=int, default=4, help="Stratified folds of unique training pilots; no run-wise splits")
        c.add_argument("--specificity-floor", type=float, default=.70, help="Minimum inner participant-balanced run specificity; exploratory trade-off, not an outer guarantee")
        c.add_argument("--bootstraps", type=int, default=2000)
        for family in FAMILIES:
            c.add_argument("--" + family.replace("_", "-") + "-trials", type=int, default=BUDGETS[family], dest=family + "_trials")
        c.add_argument("--no-final", action="store_true", help="Only outer evaluation; do not produce full-cohort inference models")
        if command == "train":
            c.add_argument("--workers", type=int, default=2, help="Parallel outer folds (1–5); all native threads stay at one")
            c.add_argument("--resume", action="store_true", help="Strict completed-task reuse; interrupted tasks restart deterministically")
        c.set_defaults(func=run_check if command == "check" else run_train)
    c = sub.add_parser("predict", help="Apply one explicitly selected final model to new sensor-only data")
    c.add_argument("--input", type=Path, required=True)
    c.add_argument("--sheet", default="data")
    c.add_argument("--model-dir", type=Path, default=DEFAULT_OUTPUT / "final_models")
    c.add_argument("--family", choices=FAMILIES, required=True)
    c.add_argument("--predictions", type=Path, required=True)
    c.set_defaults(func=predict)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    validate_arguments(args)
    with threadpool_limits(limits=1):
        args.func(args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
