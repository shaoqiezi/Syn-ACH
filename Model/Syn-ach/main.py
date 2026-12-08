import numpy as np
import pandas as pd
import torch
import torch.utils.data as Data
from model import BioEncoder, SynACH, HgnnEncoder, Decoder
from sklearn.model_selection import KFold
import os
import sys
import argparse

sys.path.append('..')
from drug_util import GraphDataset, collate
from utils import metrics_graph, set_seed_all, construct_node_features_with_degree
from process_data import getData

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def parse_args():
    parser = argparse.ArgumentParser(description="Drug Synergy Prediction")
    parser.add_argument('--dataset', type=str, default='ONEIL', help='Dataset name: ALMANAC or ONEIL')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--cv_modes', type=int, nargs='+', default=[1, 2, 3], help='List of CV modes to run')
    parser.add_argument('--epochs', type=int, default=300, help='Maximum number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--l2', type=float, default=1e-4, help='L2 Regularization (weight decay)')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for drug pairs')
    return parser.parse_args()


def load_data(dataset):
    cline_fea, drug_fea, drug_smiles_fea, gene_data, synergy = getData(dataset)
    cline_fea = torch.from_numpy(cline_fea).to(device)
    drug_smiles_fea = torch.from_numpy(drug_smiles_fea).to(device)

    threshold = 30
    for row in synergy:
        row[3] = 1 if row[3] >= threshold else 0

    return drug_fea, cline_fea, synergy, drug_smiles_fea

def data_split(synergy, rd_seed=0):
    synergy_pos = pd.DataFrame([i for i in synergy if i[3] == 1])
    synergy_neg = pd.DataFrame([i for i in synergy if i[3] == 0])


    train_size = 0.9
    synergy_cv_pos, synergy_test_pos = np.split(np.array(synergy_pos.sample(frac=1, random_state=rd_seed)),
                                                [int(train_size * len(synergy_pos))])
    synergy_cv_neg, synergy_test_neg = np.split(np.array(synergy_neg.sample(frac=1, random_state=rd_seed)),
                                                [int(train_size * len(synergy_neg))])
    synergy_cv_data = np.concatenate((np.array(synergy_cv_neg), np.array(synergy_cv_pos)), axis=0)
    synergy_test = np.concatenate((np.array(synergy_test_neg), np.array(synergy_test_pos)), axis=0)
    np.random.shuffle(synergy_cv_data)
    np.random.shuffle(synergy_test)

    test_label = torch.from_numpy(np.array(synergy_test[:, 3], dtype='float32')).to(device)
    test_ind = torch.from_numpy(synergy_test).to(device)
    return synergy_cv_data, test_ind, test_label




def train(drug_fea_set, cline_fea_set, drug_fp_set, synergy_adj, index, label, batch_size):
    model.train()
    loss_train = 0.0
    true_ls, pre_ls = [], []

    num_pairs = len(index)
    drug = next(iter(drug_fea_set))
    cline = next(iter(cline_fea_set))
    drug_fp = next(iter(drug_fp_set))

    permutation = torch.randperm(num_pairs)
    actual_processed_pairs = 0

    for i in range(0, num_pairs, batch_size):
        indices = permutation[i: i + batch_size]
        if len(indices) == 1:
            continue

        optimizer.zero_grad()
        batch_index = index[indices]
        batch_label = label[indices]

        pred = model(drug.x, drug.edge_index, drug.batch, cline[0], drug_fp[0], synergy_adj,
                     batch_index[:, 0], batch_index[:, 1], batch_index[:, 2])

        loss = loss_func(pred, batch_label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        loss_train += loss.item() * len(batch_label)
        true_ls += batch_label.cpu().detach().numpy().tolist()
        pre_ls += pred.cpu().detach().numpy().tolist()
        actual_processed_pairs += len(batch_label)

    loss_train = loss_train / actual_processed_pairs if actual_processed_pairs > 0 else 0
    auc_train, aupr_train, f1_train, acc_train = metrics_graph(true_ls, pre_ls)
    return [auc_train, aupr_train, f1_train, acc_train], loss_train


def test(drug_fea_set, cline_fea_set, drug_fp_set, synergy_adj, index, label, batch_size):
    model.eval()
    loss_test = 0.0
    true_ls, pre_ls = [], []

    num_pairs = len(index)
    drug = next(iter(drug_fea_set))
    cline = next(iter(cline_fea_set))
    drug_fp = next(iter(drug_fp_set))

    with torch.no_grad():
        for i in range(0, num_pairs, batch_size):
            batch_index = index[i: i + batch_size]
            batch_label = label[i: i + batch_size]

            pred = model(drug.x, drug.edge_index, drug.batch, cline[0], drug_fp[0], synergy_adj,
                         batch_index[:, 0], batch_index[:, 1], batch_index[:, 2])

            loss = loss_func(pred, batch_label)

            loss_test += loss.item() * len(batch_label)
            true_ls += batch_label.cpu().detach().numpy().tolist()
            pre_ls += pred.cpu().detach().numpy().tolist()

    loss_test = loss_test / num_pairs
    auc_test, aupr_test, f1_test, acc_test = metrics_graph(true_ls, pre_ls)
    return [auc_test, aupr_test, f1_test, acc_test], loss_test, np.array(pre_ls)


if __name__ == '__main__':
    args = parse_args()

    os.makedirs('result', exist_ok=True)

    for cv_mode in args.cv_modes:
        path = 'result/' + args.dataset + '_' + str(cv_mode) + '_'
        file = open(path + 'result.txt', 'w')
        set_seed_all(args.seed)

        drug_feature, cline_feature, synergy_data, drug_fingerprint = load_data(args.dataset)

        drug_set = Data.DataLoader(dataset=GraphDataset(graphs_dict=drug_feature),
                                   collate_fn=collate, batch_size=len(drug_feature), shuffle=False)
        cline_set = Data.DataLoader(dataset=Data.TensorDataset(cline_feature),
                                    batch_size=len(cline_feature), shuffle=False)
        drug_fp_set = Data.DataLoader(dataset=Data.TensorDataset(drug_fingerprint),
                                      batch_size=len(drug_fingerprint), shuffle=False)

        synergy_cv, index_test, label_test = data_split(synergy_data)

        np.savetxt(path + 'test_y_true.txt', index_test.cpu().numpy()[:, 3])

        if cv_mode == 1:
            cv_data = synergy_cv
        elif cv_mode == 2:
            cv_data = np.unique(synergy_cv[:, 2])
        else:
            cv_data = np.unique(np.vstack([synergy_cv[:, 0], synergy_cv[:, 1]]), axis=1).T

        val_metrics_all = []  # 存储 5 个 fold 在验证集上的指标
        test_metrics_all = []  # 存储 5 个 fold 在测试集上的指标
        fold_num = 0
        kf = KFold(n_splits=5, shuffle=True, random_state=args.seed)

        for train_index, validation_index in kf.split(cv_data):
            if cv_mode == 1:
                synergy_train, synergy_validation = cv_data[train_index], cv_data[validation_index]
            elif cv_mode == 2:
                train_name, test_name = cv_data[train_index], cv_data[validation_index]
                train_mask = np.isin(synergy_cv[:, 2], train_name)
                synergy_train = synergy_cv[train_mask]
                synergy_validation = synergy_cv[~train_mask]
            else:
                pair_train, pair_validation = cv_data[train_index], cv_data[validation_index]
                train_set = set(map(tuple, pair_train))
                train_mask = np.array([tuple(row[:2]) in train_set for row in synergy_cv])
                synergy_train = synergy_cv[train_mask]
                synergy_validation = synergy_cv[~train_mask]

            np.savetxt(path + 'val_' + str(fold_num) + '_true.txt', synergy_validation[:, 3])
            label_train = torch.from_numpy(np.array(synergy_train[:, 3], dtype='float32')).to(device)
            label_validation = torch.from_numpy(np.array(synergy_validation[:, 3], dtype='float32')).to(device)
            index_train = torch.from_numpy(synergy_train).to(device)
            index_validation = torch.from_numpy(synergy_validation).to(device)

            # construct hyper_synergy_graph_set
            edge_data = synergy_train[synergy_train[:, 3] == 1, 0:3]
            synergy_edge = edge_data.reshape(1, -1)
            index_num = np.expand_dims(np.arange(len(edge_data)), axis=-1)
            synergy_num = np.concatenate((index_num, index_num, index_num), axis=1)
            synergy_num = np.array(synergy_num).reshape(1, -1)
            synergy_graph = np.concatenate((synergy_edge, synergy_num), axis=0)
            synergy_graph = torch.from_numpy(synergy_graph).type(torch.LongTensor).to(device)

            # 【修改】从数据中自动获取当前数据集的药物数量，并传给 SynACH
            current_drug_num = len(drug_feature)

            model = SynACH(BioEncoder(dim_drug=78, dim_cellline=cline_feature.shape[-1], output=256),
                                      HgnnEncoder(dim_drugfp=167, dim_cellline=cline_feature.shape[-1],
                                                  out_channels=256),
                                      Decoder(in_channels=1024),
                                      drug_num=current_drug_num).to(device)  # <--- 传到这里
            loss_func = torch.nn.BCELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)

            best_metric = [0, 0, 0, 0]
            best_epoch = 0
            best_model_name = path + f'best_model_fold{fold_num}.pth'




            for epoch in range(args.epochs):
                model.train()
                train_metric, train_loss = train(drug_set, cline_set, drug_fp_set, synergy_graph,
                                                 index_train, label_train, args.batch_size)
                val_metric, val_loss, _ = test(drug_set, cline_set, drug_fp_set, synergy_graph,
                                               index_validation, label_validation, args.batch_size)

                if epoch % 20 == 0:
                    print('Epoch: {:05d}, loss_train: {:.6f}, AUC: {:.6f}, AUPR: {:.6f}, F1: {:.6f}, ACC: {:.6f}'
                          .format(epoch, train_loss, train_metric[0], train_metric[1], train_metric[2],
                                  train_metric[3]))
                    print('Epoch: {:05d}, loss_val: {:.6f}, AUC: {:.6f}, AUPR: {:.6f}, F1: {:.6f}, ACC: {:.6f}'
                          .format(epoch, val_loss, val_metric[0], val_metric[1], val_metric[2], val_metric[3]))

                # 仅保留最佳模型的保存逻辑
                if val_metric[0] > best_metric[0]:
                    best_metric = val_metric
                    best_epoch = epoch
                    torch.save(model.state_dict(), best_model_name)

            print(
                'The best results on validation set, Epoch: {:05d}, AUC: {:.6f}, AUPR: {:.6f}, F1: {:.6f}, ACC: {:.6f}'
                .format(best_epoch, best_metric[0], best_metric[1], best_metric[2], best_metric[3]))

            # 读取最佳模型进行测试
            model.load_state_dict(torch.load(best_model_name))

            val_metric, _, y_val_pred = test(drug_set, cline_set, drug_fp_set, synergy_graph, index_validation,
                                             label_validation,
                                             args.batch_size)
            test_metric, _, y_test_pred = test(drug_set, cline_set, drug_fp_set, synergy_graph, index_test, label_test,
                                               args.batch_size)

            np.savetxt(path + 'val_' + str(fold_num) + '_pred.txt', y_val_pred)
            np.savetxt(path + 'test_' + str(fold_num) + '_pred.txt', y_test_pred)

            file.write('val_metric:')
            for item in val_metric:
                file.write(str(item) + '\t')
            file.write('\ntest_metric:')
            for item in test_metric:
                file.write(str(item) + '\t')
            file.write('\n')
            file.flush()

            # 将当前 fold 的指标加入列表
            val_metrics_all.append(val_metric)
            test_metrics_all.append(test_metric)
            fold_num = fold_num + 1
        # 转换为 numpy 数组，shape 为 (5, 4)，代表 5 个 fold，每个 fold 4 个指标 (AUC, AUPR, F1, ACC)
        test_metrics_arr = np.array(test_metrics_all)
        val_metrics_arr = np.array(val_metrics_all)

        # 分别计算均值 (Mean) 和标准差 (Std)
        test_mean = np.mean(test_metrics_arr, axis=0)
        test_std = np.std(test_metrics_arr, axis=0)

        val_mean = np.mean(val_metrics_arr, axis=0)
        val_std = np.std(val_metrics_arr, axis=0)

        # 1. 打印并记录 10% 独立测试集的结果 (Mean ± Std)
        test_res_str = (
            f"\n{'=' * 20} Final Independent Test Set Results {'=' * 20}\n"
            f"AUC:  {test_mean[0]:.4f} ± {test_std[0]:.4f}\n"
            f"AUPR: {test_mean[1]:.4f} ± {test_std[1]:.4f}\n"
            f"F1:   {test_mean[2]:.4f} ± {test_std[2]:.4f}\n"
            f"ACC:  {test_mean[3]:.4f} ± {test_std[3]:.4f}\n"
        )
        print(test_res_str)
        file.write(test_res_str)

        # 2. 打印并记录 5折交叉验证 (验证折) 的结果 (Mean ± Std)
        val_res_str = (
            f"{'=' * 20} 5-Fold Cross-Validation (Validation Folds) {'=' * 20}\n"
            f"AUC:  {val_mean[0]:.4f} ± {val_std[0]:.4f}\n"
            f"AUPR: {val_mean[1]:.4f} ± {val_std[1]:.4f}\n"
            f"F1:   {val_mean[2]:.4f} ± {val_std[2]:.4f}\n"
            f"ACC:  {val_mean[3]:.4f} ± {val_std[3]:.4f}\n"
            f"{'=' * 60}\n"
        )
        print(val_res_str)
        file.write(val_res_str)

        file.close()