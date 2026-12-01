from enum import Enum

import mne
import numpy as np
import pandas as pd
import neurokit2 as nk
from sklearn.preprocessing import MinMaxScaler


class BCIEEGQuality(Enum):
    COLLECTING = '-'
    OK = 'Ok'
    BAD = 'Bad'


class BCIService:
    
    def __init__(self, low_freq: float, high_freq: float, fs: int = 256):
        self.metrics_buffer_normalize = None
        self.low_freq = low_freq
        self.high_freq = high_freq
        self.EEG = np.zeros((4, 0))
        self.fs = fs
        self.band_channels_buffer = []
        self.metrics_buffer = []
        self.raw = None
        self.ch_names = ['TP9', 'AF3', 'AF4', 'TP10']
        self.ch_types = ['eeg'] * len(self.ch_names)
        self.buffer_len = 50
    
    def min_max_scaling(self, X):
        scaler = MinMaxScaler()
        self.metrics_buffer_normalize = scaler.fit_transform(X)
    
    def mne_data_structure(self):
        data = np.array(self.EEG) * 1e-6
        info = mne.create_info(ch_names=self.ch_names, sfreq=self.fs, ch_types=self.ch_types)
        self.raw = mne.io.RawArray(data, info)
        self.raw.set_montage('standard_1020')
        self.raw.filter(self.low_freq, self.high_freq, fir_design='firwin', verbose=False, filter_length='auto')
    
    def quality_check(self, TP9, AF7, AF8, TP10):
        if self.EEG.shape[1] < 2560:
            eeg = np.array([TP9, AF7, AF8, TP10])
            self.EEG = np.hstack((self.EEG, eeg))
            return BCIEEGQuality.COLLECTING, None
        else:
            # create mne data structure
            self.mne_data_structure()
            bad_channels = mne.preprocessing.find_bad_channels_lof(self.raw, picks=None, n_neighbors=20, threshold=1, return_scores=True)
            
            if len(bad_channels[0]) > 1:
                return BCIEEGQuality.BAD, bad_channels[0]
            
            return BCIEEGQuality.OK, None
    
    def process_signals(self, TP9, AF7, AF8, TP10):
        if self.EEG.shape[1] < 1280:
            eeg = np.array([TP9, AF7, AF8, TP10])
            self.EEG = np.hstack((self.EEG, eeg))
            return None, None, None
        else:
            # create mne data structure
            self.mne_data_structure()

            # extract features
            by_channel = nk.eeg_power(self.raw, sampling_rate=self.fs, frequency_band=['Beta', 'Alpha', 'Theta', 'Delta'])
            
            # update channels buffer
            self.band_channels_buffer.append(by_channel)
            
            if len(self.band_channels_buffer) == self.buffer_len:
                band_mean_ = np.array(self.band_channels_buffer)
                band_mean_ = pd.DataFrame(band_mean_.reshape(self.buffer_len, 20))
                
                if self.buffer_len == 50:
                    self.buffer_len = 100
                elif self.buffer_len == 100:
                    self.buffer_len = 200

                AF3_beta = self.minmax(band_mean_[band_mean_[5] == 'AF3'][[6]])
                AF3_alpha = self.minmax(band_mean_[band_mean_[5] == 'AF3'][[7]])

                AF4_beta = self.minmax(band_mean_[band_mean_[10] == 'AF4'][[11]])
                AF4_alpha = self.minmax(band_mean_[band_mean_[10] == 'AF4'][[12]])

                # Valence Index
                valence = ((AF4_alpha.mean().to_numpy() / AF4_beta.mean().to_numpy()) -
                            (AF3_alpha.mean().to_numpy() / AF3_beta.mean().to_numpy()))

                arousal = ((AF3_beta.mean().to_numpy() + AF4_beta.mean().to_numpy()) /
                            (AF3_alpha.mean().to_numpy() + AF4_alpha.mean().to_numpy()))

                dominance = (AF3_beta.mean().to_numpy() / AF3_alpha.mean().to_numpy())
                
                self.metrics_buffer.append([valence, arousal, dominance])

                if len(self.metrics_buffer) == 50:
                    # convert list of valence, arousal and dominance
                    # normalize metrics buffer
                    self.min_max_scaling(np.array(self.metrics_buffer).squeeze())
                    valence_final = self.metrics_buffer_normalize[:, 0].mean()
                    arousal_final = self.metrics_buffer_normalize[:, 1].mean()
                    dominance_final = self.metrics_buffer_normalize[:, 2].mean()
                    print('Valence :', valence)
                    print('Arousal :', arousal)
                    print('Dominance :', dominance)
                    # resize metrics buffer
                    self.metrics_buffer = self.metrics_buffer[1:]
                else:
                    valence_final = None
                    arousal_final = None
                    dominance_final = None

                # resize buffer
                self.EEG = self.EEG[:, 32:]
                
                # resize band_buffer
                self.band_channels_buffer = self.band_channels_buffer[1:]
                
                return valence_final, arousal_final, dominance_final
                
            else:
                
                # resize buffer
                self.EEG = self.EEG[:, 32:]
                
                return None, None, None
            
    def reset(self):
        self.EEG = np.zeros((4, 0))
        self.band_channels_buffer = []
        self.raw = None
        
    def minmax(self, x):
        min_, max_ = x.min(), x.max()
        return (x - min_) / (max_ - min_)
