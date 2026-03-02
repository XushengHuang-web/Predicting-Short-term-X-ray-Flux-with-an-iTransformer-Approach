# -*- coding: utf-8 -*-

import numpy as np
import torch
from iTransformer import iTransformer
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data import Dataset as ds
import torch.optim as optim
import sys
import os
import netCDF4 as nc
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.ticker as mticker
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from math import sqrt
from datetime import datetime
import pytz
import pandas as pd
import csv
from netCDF4 import Dataset
import math

beijing_tz = pytz.timezone('Asia/Shanghai')
# using solar energy settings
INPUT_SIZE = 1
out_shape=1
# deltaT = 30
FILE_PATH = "/sci_xrsf_l2_avg1m_g15_s20100331_e20200304"  # 文件夹路径
OUT_PATH = "/xrs_processed_data/"  #输出文件夹路径
MEAN,STANDARD=0,0
utc_now = datetime.utcnow()
beijing_tz = pytz.timezone('Asia/Shanghai')
beijing_time = utc_now.replace(tzinfo=pytz.utc).astimezone(beijing_tz)
formatted_beijing_time = beijing_time.strftime('%Y-%m-%d %H:%M:%S')
# output both file and terminal
class Logger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a")
    def write(self, message):
        self.terminal.write(message)
        self.terminal.flush()
        self.log.write(message)
        self.log.flush()
    def flush(self):
        pass

# R
def computeCorrelation(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    SSR=np.sum(y_true*y_pred)
    Yt=np.sqrt(np.sum(y_true*y_true))
    Yp=np.sqrt(np.sum(y_pred*y_pred))

    SST = Yp*Yt
    return SSR / SST

# MAPE指标
def MAPE(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100# R


class DataSolve(object):
    def __init__(self,name):

        def read_XRayData():
            list = []
            result = []
            b_fluxDataAll = np.empty(0)
            a_fluxDataAll = np.empty(0)
            b_fluxDataAllFinal = np.empty(0)
            a_fluxDataAllFinal = np.empty(0)
            for dirpath, dirnames, filenames in os.walk(name):
                for i in filenames:
                    list.append(dirpath.replace("\\", "/") + "/" + i)
            for i in list:
                nf = Dataset(i)
                b_fluxData = nf.variables["xrsb_flux"][:].data  # 可以选择a_flux 也可以选择b_flux
                # a_fluxData = nc.variables["xrsa_flux"][:].data
                b_fluxDataAll = np.append(b_fluxDataAll, b_fluxData)
                b_fluxData_time = nc.num2date(nf.variables['time'][:][:], 'seconds since 2000-01-01 12:00:00').data
            for i in range(len(b_fluxDataAll)):
                if b_fluxDataAll[i] == -9999.0:
                    b_fluxDataAll[i] = 8.104379903496458e-07
            for i in b_fluxDataAll:
                result.append(i*1e8)

            result = np.array(result)
            result = result.reshape(-1, 1)
            return result, b_fluxData_time
        self.datas, self.data_time = read_XRayData()
    # 划分训练集 测试集
    def split(self):

        scaler=StandardScaler()

         # scaler = MinMaxScaler()
        self.datas=scaler.fit_transform(self.datas)

        print(scaler.mean_)
        print(scaler.scale_)
        aa = scaler.mean_
        bb = scaler.scale_
        global MEAN,STANDARD
        MEAN,STANDARD=scaler.mean_,scaler.scale_
        # m=self.test_y
        # print(m*scaler.scale_[0]+scaler.mean_[0])

        # udge leap year
        Jan_Feb_2010, Mar_Apr_2010, May_Jun_2010, Jul_Aug_2010, Sep_Oct_2010, Nov_Dec_2010, \
        Jan_Feb_2011, Mar_Apr_2011, May_Jun_2011, Jul_Aug_2011, Sep_Oct_2011, Nov_Dec_2011, \
        Jan_Feb_2012, Mar_Apr_2012, May_Jun_2012, Jul_Aug_2012, Sep_Oct_2012, Nov_Dec_2012, \
        Jan_Feb_2013, Mar_Apr_2013, May_Jun_2013, Jul_Aug_2013, Sep_Oct_2013, Nov_Dec_2013, \
        Jan_Feb_2014, Mar_Apr_2014, May_Jun_2014, Jul_Aug_2014, Sep_Oct_2014, Nov_Dec_2014, \
        Jan_Feb_2015, Mar_Apr_2015, May_Jun_2015, Jul_Aug_2015, Sep_Oct_2015, Nov_Dec_2015, \
        Jan_Feb_2016, Mar_Apr_2016, May_Jun_2016, Jul_Aug_2016, Sep_Oct_2016, Nov_Dec_2016, \
        Jan_Feb_2017, Mar_Apr_2017, May_Jun_2017, Jul_Aug_2017, Sep_Oct_2017, Nov_Dec_2017, \
        Jan_Feb_2018, Mar_Apr_2018, May_Jun_2018, Jul_Aug_2018, Sep_Oct_2018, Nov_Dec_2018, \
        Jan_Feb_2019, Mar_Apr_2019, May_Jun_2019, Jul_Aug_2019, Sep_Oct_2019, Nov_Dec_2019, \
        Jan_Feb_2020, Mar_Apr_2020, May_Jun_2020, Jul_Aug_2020, Sep_Oct_2020, Nov_Dec_2020 = [], [], [], [], [], [], \
                                                                                             [], [], [], [], [], [], \
                                                                                             [], [], [], [], [], [], \
                                                                                             [], [], [], [], [], [], \
                                                                                             [], [], [], [], [], [], \
                                                                                             [], [], [], [], [], [], \
                                                                                             [], [], [], [], [], [], \
                                                                                             [], [], [], [], [], [], \
                                                                                             [], [], [], [], [], [], \
                                                                                             [], [], [], [], [], [], \
                                                                                             [], [], [], [], [], []
        Jan_Feb_time_2010, Mar_Apr_time_2010, May_Jun_time_2010, Jul_Aug_time_2010, Sep_Oct_time_2010, Nov_Dec_time_2010, \
        Jan_Feb_time_2011, Mar_Apr_time_2011, May_Jun_time_2011, Jul_Aug_time_2011, Sep_Oct_time_2011, Nov_Dec_time_2011, \
        Jan_Feb_time_2012, Mar_Apr_time_2012, May_Jun_time_2012, Jul_Aug_time_2012, Sep_Oct_time_2012, Nov_Dec_time_2012, \
        Jan_Feb_time_2013, Mar_Apr_time_2013, May_Jun_time_2013, Jul_Aug_time_2013, Sep_Oct_time_2013, Nov_Dec_time_2013, \
        Jan_Feb_time_2014, Mar_Apr_time_2014, May_Jun_time_2014, Jul_Aug_time_2014, Sep_Oct_time_2014, Nov_Dec_time_2014, \
        Jan_Feb_time_2015, Mar_Apr_time_2015, May_Jun_time_2015, Jul_Aug_time_2015, Sep_Oct_time_2015, Nov_Dec_time_2015, \
        Jan_Feb_time_2016, Mar_Apr_time_2016, May_Jun_time_2016, Jul_Aug_time_2016, Sep_Oct_time_2016, Nov_Dec_time_2016, \
        Jan_Feb_time_2017, Mar_Apr_time_2017, May_Jun_time_2017, Jul_Aug_time_2017, Sep_Oct_time_2017, Nov_Dec_time_2017, \
        Jan_Feb_time_2018, Mar_Apr_time_2018, May_Jun_time_2018, Jul_Aug_time_2018, Sep_Oct_time_2018, Nov_Dec_time_2018, \
        Jan_Feb_time_2019, Mar_Apr_time_2019, May_Jun_time_2019, Jul_Aug_time_2019, Sep_Oct_time_2019, Nov_Dec_time_2019, \
        Jan_Feb_time_2020, Mar_Apr_time_2020, May_Jun_time_2020, Jul_Aug_time_2020, Sep_Oct_time_2020, Nov_Dec_time_2020 = [], [], [], [], [], [], \
                                                                                                                           [], [], [], [], [], [], \
                                                                                                                           [], [], [], [], [], [], \
                                                                                                                           [], [], [], [], [], [], \
                                                                                                                           [], [], [], [], [], [], \
                                                                                                                           [], [], [], [], [], [], \
                                                                                                                           [], [], [], [], [], [], \
                                                                                                                           [], [], [], [], [], [], \
                                                                                                                           [], [], [], [], [], [], \
                                                                                                                           [], [], [], [], [], [], \
                                                                                                                           [], [], [], [], [], [],
        train = []
        val = []
        test = []

        def splitDataSet(year, data_time, datas, Jan_Feb_time, Mar_Apr_time, May_Jun_time, Jul_Aug_time, Sep_Oct_time, Nov_Dec_time,
                         Jan_Feb, Mar_Apr, May_Jun, Jul_Aug, Sep_Oct, Nov_Dec):

            if (data_time.year == year):
                if (data_time.month == 1 or data_time.month == 2):
                    Jan_Feb_time.append(data_time)
                    Jan_Feb.append(datas)
                if (data_time.month == 3 or data_time.month == 4):
                    Mar_Apr_time.append(data_time)
                    Mar_Apr.append(datas)
                if (data_time.month == 5 or data_time.month == 6):
                    May_Jun_time.append(data_time)
                    May_Jun.append(datas)
                if (data_time.month == 7 or data_time.month == 8):
                    Jul_Aug_time.append(data_time)
                    Jul_Aug.append(datas)
                if (data_time.month == 9 or data_time.month == 10):
                    Sep_Oct_time.append(data_time)
                    Sep_Oct.append(datas)
                if (data_time.month == 11 or data_time.month == 12):
                    Nov_Dec_time.append(data_time)
                    Nov_Dec.append(datas)
            return Jan_Feb_time, Mar_Apr_time, May_Jun_time, Jul_Aug_time, Sep_Oct_time, Nov_Dec_time, Jan_Feb, Mar_Apr, May_Jun, Jul_Aug, Sep_Oct, Nov_Dec

        for i in range(len(self.data_time)):
            # if (is_leap_year(bbb)):
            if (self.data_time[i].year == 2010):
                Jan_Feb_time_2010, Mar_Apr_time_2010, May_Jun_time_2010, Jul_Aug_time_2010, Sep_Oct_time_2010, Nov_Dec_time_2010, Jan_Feb_2010, Mar_Apr_2010, May_Jun_2010, Jul_Aug_2010, Sep_Oct_2010, Nov_Dec_2010 = \
                    splitDataSet(2010, self.data_time[i], self.datas[i], Jan_Feb_time_2010, Mar_Apr_time_2010, May_Jun_time_2010, Jul_Aug_time_2010,
                                 Sep_Oct_time_2010, Nov_Dec_time_2010, Jan_Feb_2010, Mar_Apr_2010, May_Jun_2010,
                                 Jul_Aug_2010, Sep_Oct_2010, Nov_Dec_2010)
            # print("2010finish")
            if (self.data_time[i].year == 2011):
                Jan_Feb_time_2011, Mar_Apr_time_2011, May_Jun_time_2011, Jul_Aug_time_2011, Sep_Oct_time_2011, Nov_Dec_time_2011, Jan_Feb_2011, Mar_Apr_2011, May_Jun_2011, Jul_Aug_2011, Sep_Oct_2011, Nov_Dec_2011 = \
                    splitDataSet(2011, self.data_time[i], self.datas[i], Jan_Feb_time_2011, Mar_Apr_time_2011, May_Jun_time_2011, Jul_Aug_time_2011,
                                 Sep_Oct_time_2011, Nov_Dec_time_2011, Jan_Feb_2011, Mar_Apr_2011, May_Jun_2011,
                                 Jul_Aug_2011, Sep_Oct_2011, Nov_Dec_2011)
            # print("2011finish")
            if (self.data_time[i].year == 2012):
                Jan_Feb_time_2012, Mar_Apr_time_2012, May_Jun_time_2012, Jul_Aug_time_2012, Sep_Oct_time_2012, Nov_Dec_time_2012, Jan_Feb_2012, Mar_Apr_2012, May_Jun_2012, Jul_Aug_2012, Sep_Oct_2012, Nov_Dec_2012 = \
                    splitDataSet(2012, self.data_time[i], self.datas[i], Jan_Feb_time_2012, Mar_Apr_time_2012, May_Jun_time_2012, Jul_Aug_time_2012,
                                 Sep_Oct_time_2012, Nov_Dec_time_2012, Jan_Feb_2012, Mar_Apr_2012, May_Jun_2012,
                                 Jul_Aug_2012, Sep_Oct_2012, Nov_Dec_2012)
            # print("2012finish")
            if (self.data_time[i].year == 2013):
                Jan_Feb_time_2013, Mar_Apr_time_2013, May_Jun_time_2013, Jul_Aug_time_2013, Sep_Oct_time_2013, Nov_Dec_time_2013, Jan_Feb_2013, Mar_Apr_2013, May_Jun_2013, Jul_Aug_2013, Sep_Oct_2013, Nov_Dec_2013 = \
                    splitDataSet(2013, self.data_time[i], self.datas[i], Jan_Feb_time_2013, Mar_Apr_time_2013, May_Jun_time_2013, Jul_Aug_time_2013,
                                 Sep_Oct_time_2013, Nov_Dec_time_2013, Jan_Feb_2013, Mar_Apr_2013, May_Jun_2013,
                                 Jul_Aug_2013, Sep_Oct_2013, Nov_Dec_2013)
            # print("2013finish")
            if (self.data_time[i].year == 2014):
                Jan_Feb_time_2014, Mar_Apr_time_2014, May_Jun_time_2014, Jul_Aug_time_2014, Sep_Oct_time_2014, Nov_Dec_time_2014, Jan_Feb_2014, Mar_Apr_2014, May_Jun_2014, Jul_Aug_2014, Sep_Oct_2014, Nov_Dec_2014 = \
                    splitDataSet(2014, self.data_time[i], self.datas[i], Jan_Feb_time_2014, Mar_Apr_time_2014, May_Jun_time_2014, Jul_Aug_time_2014,
                                 Sep_Oct_time_2014, Nov_Dec_time_2014, Jan_Feb_2014, Mar_Apr_2014, May_Jun_2014,
                                 Jul_Aug_2014, Sep_Oct_2014, Nov_Dec_2014)
            # print("2014finish")
            if (self.data_time[i].year == 2015):
                Jan_Feb_time_2015, Mar_Apr_time_2015, May_Jun_time_2015, Jul_Aug_time_2015, Sep_Oct_time_2015, Nov_Dec_time_2015, Jan_Feb_2015, Mar_Apr_2015, May_Jun_2015, Jul_Aug_2015, Sep_Oct_2015, Nov_Dec_2015 = \
                    splitDataSet(2015, self.data_time[i], self.datas[i], Jan_Feb_time_2015, Mar_Apr_time_2015, May_Jun_time_2015, Jul_Aug_time_2015,
                                 Sep_Oct_time_2015, Nov_Dec_time_2015, Jan_Feb_2015, Mar_Apr_2015, May_Jun_2015,
                                 Jul_Aug_2015, Sep_Oct_2015, Nov_Dec_2015)
            # print("2015finish")
            if (self.data_time[i].year == 2016):
                Jan_Feb_time_2016, Mar_Apr_time_2016, May_Jun_time_2016, Jul_Aug_time_2016, Sep_Oct_time_2016, Nov_Dec_time_2016, Jan_Feb_2016, Mar_Apr_2016, May_Jun_2016, Jul_Aug_2016, Sep_Oct_2016, Nov_Dec_2016 = \
                    splitDataSet(2016, self.data_time[i], self.datas[i], Jan_Feb_time_2016, Mar_Apr_time_2016, May_Jun_time_2016, Jul_Aug_time_2016,
                                 Sep_Oct_time_2016, Nov_Dec_time_2016, Jan_Feb_2016, Mar_Apr_2016, May_Jun_2016,
                                 Jul_Aug_2016, Sep_Oct_2016, Nov_Dec_2016)
            # print("2016finish")
            if (self.data_time[i].year == 2017):
                Jan_Feb_time_2017, Mar_Apr_time_2017, May_Jun_time_2017, Jul_Aug_time_2017, Sep_Oct_time_2017, Nov_Dec_time_2017, Jan_Feb_2017, Mar_Apr_2017, May_Jun_2017, Jul_Aug_2017, Sep_Oct_2017, Nov_Dec_2017 = \
                    splitDataSet(2017, self.data_time[i], self.datas[i], Jan_Feb_time_2017, Mar_Apr_time_2017, May_Jun_time_2017, Jul_Aug_time_2017,
                                 Sep_Oct_time_2017, Nov_Dec_time_2017, Jan_Feb_2017, Mar_Apr_2017, May_Jun_2017,
                                 Jul_Aug_2017, Sep_Oct_2017, Nov_Dec_2017)
            # print("2017finish")
            if (self.data_time[i].year == 2018):
                Jan_Feb_time_2018, Mar_Apr_time_2018, May_Jun_time_2018, Jul_Aug_time_2018, Sep_Oct_time_2018, Nov_Dec_time_2018, Jan_Feb_2018, Mar_Apr_2018, May_Jun_2018, Jul_Aug_2018, Sep_Oct_2018, Nov_Dec_2018 = \
                    splitDataSet(2018, self.data_time[i], self.datas[i], Jan_Feb_time_2018, Mar_Apr_time_2018, May_Jun_time_2018, Jul_Aug_time_2018,
                                 Sep_Oct_time_2018, Nov_Dec_time_2018, Jan_Feb_2018, Mar_Apr_2018, May_Jun_2018,
                                 Jul_Aug_2018, Sep_Oct_2018, Nov_Dec_2018)
            # print("2018finish")
            if (self.data_time[i].year == 2019):
                Jan_Feb_time_2019, Mar_Apr_time_2019, May_Jun_time_2019, Jul_Aug_time_2019, Sep_Oct_time_2019, Nov_Dec_time_2019, Jan_Feb_2019, Mar_Apr_2019, May_Jun_2019, Jul_Aug_2019, Sep_Oct_2019, Nov_Dec_2019 = \
                    splitDataSet(2019, self.data_time[i], self.datas[i], Jan_Feb_time_2019, Mar_Apr_time_2019, May_Jun_time_2019, Jul_Aug_time_2019,
                                 Sep_Oct_time_2019, Nov_Dec_time_2019, Jan_Feb_2019, Mar_Apr_2019, May_Jun_2019,
                                 Jul_Aug_2019, Sep_Oct_2019, Nov_Dec_2019)
            # print("2019finish")
            if (self.data_time[i].year == 2020):
                Jan_Feb_time_2020, Mar_Apr_time_2020, May_Jun_time_2020, Jul_Aug_time_2020, Sep_Oct_time_2020, Nov_Dec_time_2020, Jan_Feb_2020, Mar_Apr_2020, May_Jun_2020, Jul_Aug_2020, Sep_Oct_2020, Nov_Dec_2020 = \
                    splitDataSet(2020, self.data_time[i], self.datas[i], Jan_Feb_time_2020, Mar_Apr_time_2020, May_Jun_time_2020, Jul_Aug_time_2020,
                                 Sep_Oct_time_2020, Nov_Dec_time_2020, Jan_Feb_2020, Mar_Apr_2020, May_Jun_2020,
                                 Jul_Aug_2020, Sep_Oct_2020, Nov_Dec_2020)
            # print("ddd")

        self.train_1_fold = np.array(Jan_Feb_2010 + Mar_Apr_2010 + May_Jun_2010 + Sep_Oct_2010 +\
                       Jan_Feb_2011 + Mar_Apr_2011 + May_Jun_2011 + Sep_Oct_2011 +\
                       Jan_Feb_2012 + Mar_Apr_2012 + May_Jun_2012 + Sep_Oct_2012 +\
                       Jan_Feb_2013 + Mar_Apr_2013 + May_Jun_2013 + Sep_Oct_2013 +\
                       Jan_Feb_2014 + Mar_Apr_2014 + May_Jun_2014 + Sep_Oct_2014 +\
                       Jan_Feb_2015 + Mar_Apr_2015 + May_Jun_2015 + Sep_Oct_2015 +\
                       Jan_Feb_2016 + Mar_Apr_2016 + May_Jun_2016 + Sep_Oct_2016 +\
                       Jan_Feb_2017 + Mar_Apr_2017 + May_Jun_2017 +  Sep_Oct_2017 +\
                       Jan_Feb_2018 + Mar_Apr_2018 + May_Jun_2018 + Sep_Oct_2018 +\
                       Jan_Feb_2019 + Mar_Apr_2019 + May_Jun_2019 + Sep_Oct_2019 +\
                       Jan_Feb_2020 + Mar_Apr_2020 + May_Jun_2020 + Sep_Oct_2020, dtype=np.float32)
        self.train_1_fold_time = Jan_Feb_time_2010 + Mar_Apr_time_2010 + May_Jun_time_2010 + Jul_Aug_time_2010 + Sep_Oct_time_2010 +\
                            Jan_Feb_time_2011 + Mar_Apr_time_2011 + May_Jun_time_2011 + Sep_Oct_time_2011 +\
                            Jan_Feb_time_2012 + Mar_Apr_time_2012 + May_Jun_time_2012 + Sep_Oct_time_2012 +\
                            Jan_Feb_time_2013 + Mar_Apr_time_2013 + May_Jun_time_2013 + Sep_Oct_time_2013 +\
                            Jan_Feb_time_2014 + Mar_Apr_time_2014 + May_Jun_time_2014 + Sep_Oct_time_2014 +\
                            Jan_Feb_time_2015 + Mar_Apr_time_2015 + May_Jun_time_2015 + Sep_Oct_time_2015 +\
                            Jan_Feb_time_2016 + Mar_Apr_time_2016 + May_Jun_time_2016 + Sep_Oct_time_2016 +\
                            Jan_Feb_time_2017 + Mar_Apr_time_2017 + May_Jun_time_2017 + Sep_Oct_time_2017 +\
                            Jan_Feb_time_2018 + Mar_Apr_time_2018 + May_Jun_time_2018 + Sep_Oct_time_2018 +\
                            Jan_Feb_time_2019 + Mar_Apr_time_2019 + May_Jun_time_2019 + Sep_Oct_time_2019 +\
                            Jan_Feb_time_2020 + Mar_Apr_time_2020 + May_Jun_time_2020 + Sep_Oct_time_2020

        self.val_1_fold = np.array(Jul_Aug_2010 + Jul_Aug_2011 + Jul_Aug_2012 + Jul_Aug_2013 + Jul_Aug_2014 + Jul_Aug_2015 + Jul_Aug_2016 + Jul_Aug_2017 + Jul_Aug_2018 + Jul_Aug_2019 + Jul_Aug_2020 ,dtype=np.float32)
        self.val_1_fold_time = Jul_Aug_time_2011 + Jul_Aug_time_2012 + Jul_Aug_time_2013 + Jul_Aug_time_2014 + Jul_Aug_time_2015 + Jul_Aug_time_2016 + Jul_Aug_time_2017 + Jul_Aug_time_2018 + Jul_Aug_time_2019 + Jul_Aug_time_2020

        self.test_1_fold = np.array(Nov_Dec_2010 + Nov_Dec_2011 + Nov_Dec_2012 + Nov_Dec_2013 + Nov_Dec_2014 + Nov_Dec_2015 + Nov_Dec_2016 + Nov_Dec_2017 + Nov_Dec_2018 + Nov_Dec_2019 + Nov_Dec_2020,dtype=np.float32)
        self.test_1_fold_time = Nov_Dec_time_2010 + Nov_Dec_time_2011 + Nov_Dec_time_2012 + Nov_Dec_time_2013 + Nov_Dec_time_2014 + Nov_Dec_time_2015 + Nov_Dec_time_2016 + Nov_Dec_time_2017 + Nov_Dec_time_2018 + Nov_Dec_time_2019 + Nov_Dec_time_2020
        return self.train_1_fold, self.val_1_fold, self.test_1_fold, self.train_1_fold_time, self.val_1_fold_time, self.test_1_fold_time

    # 归一化处理
    def normalize(self):
        # z-score归一化
        self.split()

        self.train_x=self.train_1_fold[:,0:]
        self.train_y=self.train_1_fold[:,0]

        self.val_x=self.val_1_fold[:,0:]
        self.val_y=self.val_1_fold[:,0]

        self.test_x=self.test_1_fold[:,0:]
        self.test_y=self.test_1_fold[:,0]
        # print(self.train_x)
        # print("----------------------------------------")



    def processing(self, delta, timestep):
        self.normalize()
        self.new_train_x,self.new_train_y,self.new_val_x,self.new_val_y,self.new_test_x,self.new_test_y=[],[],[],[],[],[]
        for i in range(len(self.train_y)-timestep-delta):
            new_x=self.train_x[i:i+timestep]
            new_y=self.train_y[i+timestep+delta]
            self.new_train_x.append(new_x)
            self.new_train_y.append(new_y)

        for i in range(len(self.val_y)-timestep-delta):
            new_x=self.val_x[i:i+timestep]
            new_y=self.val_y[i+timestep+delta]
            self.new_val_x.append(new_x)
            self.new_val_y.append(new_y)

        for i in range(len(self.test_y)-timestep-delta):
            new_x=self.test_x[i:i+timestep]
            new_y=self.test_y[i+timestep+delta]
            self.new_test_x.append(new_x)
            self.new_test_y.append(new_y)

        self.new_train_x=np.vstack(self.new_train_x).reshape(-1,timestep,INPUT_SIZE)
        self.new_train_y=np.vstack(self.new_train_y).reshape(-1,out_shape)

        self.new_val_x=np.vstack(self.new_val_x).reshape(-1,timestep,INPUT_SIZE)
        self.new_val_y=np.vstack(self.new_val_y).reshape(-1,out_shape)

        self.new_test_x=np.vstack(self.new_test_x).reshape(-1,timestep,INPUT_SIZE)
        self.new_test_y=np.vstack(self.new_test_y).reshape(-1,out_shape)


        return self.new_train_x,self.new_train_y,self.new_val_x,self.new_val_y,self.new_test_x,self.new_test_y

class CustomDataset(ds):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

class ConstructModel(object):
    def __init__(self, configure_maps):
        self.__configure_maps = configure_maps

    def model(self):
        lookback_len = self.__configure_maps['lookback_len']
        dim = self.__configure_maps['dim']
        depth = self.__configure_maps['depth']
        heads = self.__configure_maps['heads']
        dim_head = self.__configure_maps['dim_head']
        lr = self.__configure_maps['lr']
        model = iTransformer(
            num_variates=1,
            lookback_len=lookback_len,  # or the lookback length in the paper
            dim=dim,  # model dimensions
            depth=depth,  # depth
            heads=heads,  # attention heads
            dim_head=dim_head,  # head dimension
            # pred_length=(12, 24, 36, 48),  # can be one prediction, or many
            pred_length=(1),
            num_tokens_per_variate=1,
            # experimental setting that projects each variate to more than one token. the idea is that the network can learn to divide up into time tokens for more granular attention across time. thanks to flash attention, you should be able to accommodate long sequence lengths just fine
            use_reversible_instance_norm=True
            # use reversible instance normalization, proposed here https://openreview.net/forum?id=cGDAkQo1C0p . may be redundant given the layernorms within iTransformer (and whatever else attention learns emergently on the first layer, prior to the first layernorm). if i come across some time, i'll gather up all the statistics across variates, project them, and condition the transformer a bit further. that makes more sense
        )

        criterion = torch.nn.MSELoss()
        optimizer = optim.RMSprop(model.parameters(), lr=lr, alpha=0.99, eps=1e-18, weight_decay=0)
        # step_size每2个epoch后将学习率乘以0.1       step_size表示的是n个epoch执行学习率衰减，gamma表示学习率乘以gamma的值
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)  #
        return model, lookback_len, dim, depth, heads, dim_head, lr, criterion, optimizer, scheduler

class TrainModel(object):
    def __init__(self, config):
        self.__conf = config

    def train(self, name, delta, timestep):
        batch_size = self.__conf['batch_size']
        max_epochs = self.__conf['max_epochs']
        datas = DataSolve(name)
        train_x, train_y, val_x, val_y, test_x, test_y = datas.processing(delta, timestep)
        train_x, train_y, val_x, val_y, test_x, test_y = torch.from_numpy(train_x), torch.from_numpy(train_y), torch.from_numpy(val_x), torch.from_numpy(val_y), torch.from_numpy(test_x), torch.from_numpy(test_y)
        # 将train和test捆绑
        train_set = CustomDataset(train_x, train_y)
        val_set = CustomDataset(val_x, val_y)
        test_set = CustomDataset(test_x, test_y)

        train_loader = DataLoader(train_set, batch_size=self.__conf['batch_size'], num_workers=8, pin_memory=True)
        val_loader = DataLoader(val_set, batch_size=self.__conf['batch_size'], num_workers=8, pin_memory=True)
        test_loader = DataLoader(test_set, batch_size=self.__conf['batch_size'], num_workers=8, pin_memory=True)

        constructor = ConstructModel(self.__conf)
        model, lookback_len, dim, depth, heads, dim_head, lr, criterion, optimizer, scheduler  = constructor.model()

        train_losses = []
        val_losses = []
        test_losses = []
        best_val_loss = float('inf')
        early_stop_patience = 4
        patience_counter = 0

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)

        save_path = './model'

        for epoch in range(self.__conf['max_epochs']):
            model.train()
            train_loss = 0.0
            for train_x, train_y in train_loader:
                train_x = train_x.to(device)
                train_y = train_y.to(device)
                optimizer.zero_grad()  # 清空过往梯度
                outputs = model(train_x)
                loss = criterion(outputs[1], train_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            # scheduler.step()
            train_losses.append(train_loss / len(train_loader))
            model.eval()
            val_loss = 0.0

            with torch.no_grad():
                for val_x, val_y in val_loader:
                    val_x = val_x.to(device)
                    val_y = val_y.to(device)
                    outputs = model(val_x)
                    loss = criterion(outputs[1], val_y)
                    val_loss += loss.item()
            val_avg_losses = val_loss / len(val_loader)

            print(f"Epoch {epoch + 1}, Train Loss: {train_losses[-1]}, Val Loss: {val_avg_losses}")

            if val_avg_losses < best_val_loss:
                best_val_loss = val_avg_losses
                torch.save(model.state_dict(), os.path.join(save_path, 'best_model_' + 'timestep_' + str(timestep) + '_delta_' + str(delta) + '.pth'))
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stop_patience:
                    print("Early stopping triggered!")
                    break
            # if(epoch+1)%2 == 0:
            scheduler.step(val_avg_losses)

        model.load_state_dict(torch.load(os.path.join(save_path, 'best_model_' + 'timestep_' + str(timestep) + '_delta_' + str(delta) + '.pth')))
        model.eval()

        test_preds = []
        test_true = []
        with torch.no_grad():
            for test_x, test_y in test_loader:
                test_x = test_x.to(device)
                test_true.append(test_y)
                outputs = model(test_x)
                test_preds.append(outputs[1])

        # test_preds = np.concatenate(test_preds.cpu().numpy())
        test_preds_tocpu = []
        for i in test_preds:
            test_preds_tocpu.append(i.cpu().numpy())
        test_preds = np.concatenate(test_preds_tocpu)
        # print(f'test:{test_preds}')
        utc_now = datetime.utcnow()
        beijing_time = utc_now.replace(tzinfo=pytz.utc).astimezone(beijing_tz)
        time_end = beijing_time.strftime('%Y-%m-%d %H:%M:%S')
        print("结束时间是：" + time_end)

        test_true = torch.cat(test_true, dim=0).tolist()
        test_preds = test_preds.squeeze(1)

        pd.DataFrame(test_true).to_csv("./CSV_Different_delta/y_true_lookback"+ str(timestep)+str(delta)+".csv",
                                    index=False, header=False)
        pd.DataFrame(test_preds).to_csv("./CSV_Different_delta/y_pred_lookback"+ str(timestep)+str(delta)+".csv",
                                    index=False, header=False)
        return test_true, test_preds, batch_size, max_epochs, lookback_len, dim, depth, heads, dim_head, lr

class Main(object):
    timestep_set = [30, 60, 90, 120]
    # timestep_set = [60, 90, 120]
    for timestep in timestep_set:
        std_file_name = "./transformer_train_Logs/" + formatted_beijing_time + "_timestep" + str(
            timestep) + "_transformer.txt"
        # sys.stdout = open(std_file_name, "w+", buffering=1)
        sys.stdout = Logger(std_file_name)
        config = {
            'lookback_len':timestep,
            'dim':64,
            'depth':4,
            'heads':4,
            'dim_head':64,
            'lr':1e-4,
            'max_epochs':20,
            'batch_size': 64,
        }

        delta_list = [1, 5, 10, 15, 20, 25, 30, 35, 40]
        # delta_list = [30]
        for delta in delta_list:
            print("delta length:  " + str(delta))
            utc_now = datetime.utcnow()
            beijing_time = utc_now.replace(tzinfo=pytz.utc).astimezone(beijing_tz)
            time_start = beijing_time.strftime('%Y-%m-%d %H:%M:%S')
            print("开始时间是：" + time_start)

            file_name= FILE_PATH
            trainer = TrainModel(config)
            y_true, y_pred, batch_size, epochs, lookback_len, dim, depth, heads, dim_head, lr = trainer.train(
                file_name, delta, timestep)
            # print(y_true)

            print(MEAN)
            print(STANDARD)
            y_true_standard = (y_true * STANDARD + MEAN) * 1e-8
            y_pred_standard = (y_pred * STANDARD + MEAN) * 1e-8
            pd.DataFrame(y_true_standard).to_csv(
                "./CSV_Different_delta/y_true2_standard" + str(timestep) + "_horizon" + str(
                    delta) + ".csv",
                index=False, header=False)
            pd.DataFrame(y_pred_standard).to_csv(
                "./CSV_Different_delta/y_pred2_standard" + str(timestep) + "_horizon" + str(
                    delta) + ".csv",
                index=False, header=False)
            print(y_pred_standard)
            utc_now = datetime.utcnow()
            beijing_time = utc_now.replace(tzinfo=pytz.utc).astimezone(beijing_tz)
            time_end = beijing_time.strftime('%Y-%m-%d %H:%M:%S')
            print("结束时间是：" + time_end)

            # # 下面画出收盘价走势
            # fig, ax = plt.subplots(figsize=(16, 6))
            # # ax.plot(testY2,color='blue')
            # # ax.plot(testPredict2_2,color='orange')
            #
            # # Visualising the results 使用Matplotlib将预测股价和实际股价的结果可视化。
            # plt.plot(y_true_standard, color='blue', label='REAL XRS-B Irradiance')
            # plt.plot(y_pred_standard, color='red', label='PREDICT XRS-B Irradiance')
            # plt.title('TEST CLOSE PRICE')
            # plt.xlabel('Time')
            # plt.ylabel('XRS-B Irradiance [W/m2]')
            # plt.gca().xaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f minute'))
            # plt.legend()
            # plt.show()

            # 回归评价指标
            # calculate MSE 均方误差
            mse = mean_squared_error(y_true, y_pred)
            # calculate RMSE 均方根误差
            rmse = sqrt(mean_squared_error(y_true,y_pred))
            # calculate MAE 平均绝对误差
            mae = mean_absolute_error(y_true,y_pred)
            # calculate R square
            r_square = r2_score(y_true,y_pred)
            # calculate R
            R = computeCorrelation(y_true,y_pred)
            # calculate mape
            mape = MAPE(y_true,y_pred)
            print('均方误差mse: %.6f' % mse)
            print('均方根误差rmse: %.6f' % rmse)
            print('平均绝对误差mae: %.6f' % mae)
            print('R_square: %.6f' % r_square)
            print('mape: %.6f' % mape)
            print('R: %.6f' % R)
            print(y_pred_standard)
            # 回归评价指标
            # calculate MSE 均方误差
            mse_standard = mean_squared_error(y_true_standard, y_pred_standard)
            # calculate RMSE 均方根误差
            rmse_standard = sqrt(mean_squared_error(y_true_standard, y_pred_standard))
            # calculate MAE 平均绝对误差
            mae_standard = mean_absolute_error(y_true_standard, y_pred_standard)
            # calculate R square
            r_square_standard = r2_score(y_true_standard, y_pred_standard)
            # calculate R
            R_standard = computeCorrelation(y_true_standard, y_pred_standard)
            # calculate mape
            mape_standard = MAPE(y_true_standard, y_pred_standard)
            print('均方误差mse: %.6f' % mse_standard)
            print('均方根误差rmse: %.6f' % rmse_standard)
            print('平均绝对误差mae: %.6f' % mae_standard)
            print('R_square: %.6f' % r_square_standard)
            print('mape: %.6f' % mape_standard)
            print('R: %.6f' % R_standard)

            data = [[timestep, batch_size, epochs, lookback_len, dim, depth, heads, dim_head, lr, mse, rmse, mae, r_square, R, mape, delta]]
            data_standard = [[timestep, batch_size, epochs, lookback_len, dim, depth, heads, dim_head, lr, mse_standard, rmse_standard, mae_standard, r_square_standard, R_standard, mape_standard, delta]]

            with open('./CSV_Different_delta/result.csv', 'a', newline='') as file:
                writer = csv.writer(file)
                for row in data:
                    writer.writerow(row)

            with open('./CSV_Different_delta/result_standard.csv', 'a', newline='') as file:
                writer = csv.writer(file)
                for row in data_standard:
                    writer.writerow(row)

if __name__ == '__main__':
    Main()





