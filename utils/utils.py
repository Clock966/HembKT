# -*- coding: UTF-8 -*-

import os
import numpy as np
import logging


def pad_lst(lst, fill_value):
    """Pad list to same length"""
    if isinstance(lst[0], list):
        max_len = max(map(len, lst))
        new_lst = []
        for l in lst:
            new_lst.append(l + [fill_value] * (max_len - len(l)))
        return np.array(new_lst)
    else:
        return np.array(lst)


def check_dir(file_path):
    """Check and create directory if not exists"""
    dir_path = os.path.dirname(file_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)


def get_time():
    """Get current time string"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def format_arg_str(args, exclude_lst=None):
    """Format arguments to string"""
    if exclude_lst is None:
        exclude_lst = []
    arg_str = ""
    for key, value in vars(args).items():
        if key not in exclude_lst:
            arg_str += key + "=" + str(value) + ", "
    return arg_str


def format_metric(metric_dict):
    """Format metrics dictionary to string"""
    if isinstance(metric_dict, tuple):
        metric_dict = metric_dict[0]
    
    metric_str = ""
    for key, value in metric_dict.items():
        if isinstance(value, (int, float)):
            metric_str += key + "=" + "%.4f" % value + ", "
        else:
            metric_str += key + "=" + str(value) + ", "
    return metric_str.rstrip(", ")


def non_increasing(list_):
    """Check if list is non-increasing"""
    for i in range(len(list_) - 1):
        if list_[i] < list_[i + 1]:
            return False
    return True
