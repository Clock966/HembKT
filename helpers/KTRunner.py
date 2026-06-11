# -*- coding: UTF-8 -*-

import logging
import torch
import numpy as np
from time import time
from tqdm import tqdm
import gc
import copy
import os
from utils import utils


class HembKTRunner:
    """Training runner for HembKT model"""
    
    @staticmethod
    def parse_runner_args(parser):
        parser.add_argument('--epoch', type=int, default=50,
                            help='Number of epochs.')
        parser.add_argument('--lr', type=float, default=5e-3,
                            help='Learning rate.')
        parser.add_argument('--batch_size', type=int, default=32,
                            help='Batch size during training.')
        parser.add_argument('--eval_batch_size', type=int, default=32,
                            help='Batch size during testing.')
        parser.add_argument('--dropout', type=float, default=0.2,
                            help='Dropout probability for each deep layer')
        parser.add_argument('--l2', type=float, default=0.,
                            help='Weight of l2_regularize in loss.')
        parser.add_argument('--optimizer', type=str, default='Adamw',
                            help='optimizer: GD, Adam, Adagrad, Adadelta, Adamw')
        parser.add_argument('--metric', type=str, default='auc, accuracy, rmse, f1, mae, recall, precision',
                            help='metrics')
        return parser

    def __init__(self, args):
        self.optimizer_name = args.optimizer
        self.learning_rate = args.lr
        self.name = args.model_name
        self.max_step = str(args.max_step) if hasattr(args, 'max_step') else '200'
        self.epoch = args.epoch
        self.batch_size = args.batch_size
        self.eval_batch_size = args.eval_batch_size
        self.l2 = args.l2
        self.metrics = [m.strip() for m in args.metric.strip().lower().split(',')]
        self.time = None
        self.embedding_size = 256
        self.dataset = args.dataset if hasattr(args, 'dataset') else 'assist09'

        self.test_results = {m: [] for m in self.metrics}
        self.test_results['loss'] = []
        self.stat = {'predict': [], 'label': []}

    def _check_time(self, start=False):
        if self.time is None or start:
            self.time = [time()] * 2
            return self.time[0]
        tmp_time = self.time[1]
        self.time[1] = time()
        return self.time[1] - tmp_time

    def _build_optimizer(self, model):
        optimizer_name = self.optimizer_name.lower()
        if optimizer_name == 'gd':
            logging.info("Optimizer: GD")
            optimizer = torch.optim.SGD(model.customize_parameters(), lr=self.learning_rate, weight_decay=self.l2)
        elif optimizer_name == 'adagrad':
            logging.info("Optimizer: Adagrad")
            optimizer = torch.optim.Adagrad(model.customize_parameters(), lr=self.learning_rate, weight_decay=self.l2)
        elif optimizer_name == 'adadelta':
            logging.info("Optimizer: Adadelta")
            optimizer = torch.optim.Adadelta(model.customize_parameters(), lr=self.learning_rate, weight_decay=self.l2)
        elif optimizer_name == 'adam':
            logging.info("Optimizer: Adam")
            optimizer = torch.optim.Adam(model.customize_parameters(), lr=self.learning_rate, weight_decay=self.l2)
        elif optimizer_name == 'adamw':
            logging.info("Optimizer: Adamw")
            optimizer = torch.optim.AdamW(model.customize_parameters(), lr=self.learning_rate, weight_decay=self.l2)
        else:
            raise ValueError("Unknown Optimizer: " + self.optimizer_name)
        return optimizer

    def predict(self, model, corpus, set_name):
        model.eval()
        predictions, labels = [], []
        
        if corpus.data_df.get(set_name) is None or len(corpus.data_df[set_name]) == 0:
            return np.array([]), np.array([])
        
        batches = model.prepare_batches(corpus, corpus.data_df[set_name], self.eval_batch_size, phase=set_name)
        for batch in tqdm(batches, leave=False, ncols=100, mininterval=1, desc='Predict'):
            batch = model.batch_to_gpu(batch)
            outdict = model(batch)
            prediction, label = outdict['prediction'], outdict['label']
            predictions.extend(prediction.detach().cpu().data.numpy())
            labels.extend(label.detach().cpu().data.numpy())
        return np.array(predictions), np.array(labels)

    def fit(self, model, corpus, epoch_train_data, epoch=-1):
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)

        model.train()
        loss_lst = []
        batches = model.prepare_batches(corpus, epoch_train_data, self.batch_size, phase='train')
        for batch in tqdm(batches, leave=False, ncols=100, mininterval=1, desc='Epoch %5d' % epoch):
            batch = model.batch_to_gpu(batch)
            model.optimizer.zero_grad()
            output_dict = model(batch)
            loss = model.loss(batch, output_dict)
            loss.backward()
            model.optimizer.step()
            loss_lst.append(loss.detach().cpu().data.numpy())
        model.eval()
        return np.mean(loss_lst) if loss_lst else 0.0

    def train(self, model, corpus):
        if corpus.data_df.get('train') is None:
            logging.error("No training data available")
            return
        
        self._check_time(start=True)

        try:
            for epoch in range(self.epoch):
                gc.collect()
                self._check_time()
                epoch_train_data = copy.deepcopy(corpus.data_df['train'])
                epoch_train_data = epoch_train_data.sample(frac=1).reset_index(drop=True)
                loss = self.fit(model, corpus, epoch_train_data, epoch=epoch + 1)
                del epoch_train_data
                training_time = self._check_time()

                test_result, predictions, labels = self.evaluate(model, corpus, 'test')
                testing_time = self._check_time()

                for metric in self.metrics:
                    if metric in test_result:
                        self.test_results[metric].append(test_result[metric])
                self.test_results['loss'].append(loss)

                logging.info("Epoch {:<3} loss={:<.8f} [{:<.1f} s]\t test=({}) [{:<.1f} s] ".format(
                    epoch + 1, loss, training_time,
                    utils.format_metric(test_result), testing_time))

        except KeyboardInterrupt:
            logging.info("Early stop manually")

    def evaluate(self, model, corpus, set_name):
        predictions, labels = self.predict(model, corpus, set_name)
        if len(predictions) == 0:
            return {m: 0.0 for m in self.metrics}, np.array([]), np.array([])
        return model.pred_evaluate_method(predictions, labels, self.metrics), predictions, labels

    def print_res(self, model, corpus):
        result = self.evaluate(model, corpus, 'test')
        res_dict = result[0]
        res_str = utils.format_metric(res_dict)
        return res_str


# 别名
KTRunner = HembKTRunner
