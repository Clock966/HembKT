# -*- coding: UTF-8 -*-

import os
import sys
import time
import pickle
import logging
import argparse
import numpy as np
import torch
from utils import utils
from utils.corpus_loader import load_corpus

def parse_global_args(parser):
    parser.add_argument('--gpu', type=str, default='0', help='Set CUDA_VISIBLE_DEVICES')
    parser.add_argument('--model_name', type=str, default='HembKT')
    parser.add_argument('--verbose', type=int, default=logging.INFO, help='Logging Level')
    parser.add_argument('--log_file', type=str, default='')
    parser.add_argument('--random_seed', type=int, default=2019)
    parser.add_argument('--load', type=int, default=0)
    parser.add_argument('--train', type=int, default=1)
    parser.add_argument('--regenerate', type=int, default=0)
    parser.add_argument('--fold', type=int, default=0)
    return parser


def main(args):
    logging.info('-' * 45 + ' BEGIN: ' + utils.get_time() + ' ' + '-' * 45)
    exclude = ['check_epoch', 'log_file', 'model_path', 'path', 'pin_memory', 'regenerate', 'sep', 'train', 'verbose']
    logging.info(utils.format_arg_str(args, exclude_lst=exclude))

    torch.manual_seed(args.random_seed)
    torch.cuda.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    logging.info("# cuda devices: {}".format(torch.cuda.device_count()))

    corpus = load_corpus(args)
    model = model_name(args, corpus)
    logging.info(model)
    model.actions_before_train()
    if torch.cuda.device_count() > 0:
        model = model.cuda()
    model.apply(model.init_weights)
    runner = runner_name(args)

    if args.load > 0:
        model.load_model()
    if args.train > 0:
        runner.train(model, corpus)
    logging.info('\nTest After Training: ' + runner.print_res(model, corpus))

    model.actions_after_train()
    logging.info(os.linesep + '-' * 45 + ' END: ' + utils.get_time() + ' ' + '-' * 45)


if __name__ == '__main__':
    init_parser = argparse.ArgumentParser(description='HembKT Model')
    init_parser.add_argument('--model_name', type=str, default='HembKT', help='Choose a model to run.')
    init_args, init_extras = init_parser.parse_known_args()
    
    try:
        model_name = eval('{0}.{0}'.format(init_args.model_name))
        reader_name = eval('{0}.{0}'.format(model_name.reader))
        runner_name = eval('{0}.{0}'.format(model_name.runner))
    except:
        from models.HembKT import HembKT
        from helpers.DataReader import AssistReader as DataReader
        from helpers.KTRunner import HembKTRunner as KTRunner
        model_name = HembKT
        reader_name = DataReader
        runner_name = KTRunner

    parser = argparse.ArgumentParser(description='HembKT Training')
    parser = parse_global_args(parser)
    parser = reader_name.parse_data_args(parser)
    parser = runner_name.parse_runner_args(parser)
    parser = model_name.parse_model_args(parser)
    args, extras = parser.parse_known_args()
    args.model_name = init_args.model_name
    
    log_args = [init_args.model_name, args.dataset if hasattr(args, 'dataset') else 'assist09', str(args.random_seed)]
    for arg in ['lr', 'l2', 'fold'] + model_name.extra_log_args:
        if hasattr(args, arg):
            log_args.append(arg + '=' + str(eval('args.' + arg)))
    
    log_file_name = '__'.join(log_args).replace(' ', '__')
    if args.log_file == '':
        args.log_file = './log/{}/{}.txt'.format(init_args.model_name, log_file_name)
    if not hasattr(args, 'model_path') or args.model_path == '':
        args.model_path = './model/{}/{}.pt'.format(init_args.model_name, log_file_name)

    utils.check_dir(args.log_file)
    logging.basicConfig(filename=args.log_file, level=args.verbose)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(init_args)

    main(args)
