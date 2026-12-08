import torch
import torch.nn as nn
from torch_geometric.nn import HypergraphConv, GINConv
import sys
from torch_geometric.utils import to_dense_batch

sys.path.append('..')
from utils import reset



class HgnnEncoder(torch.nn.Module):
    def __init__(self, dim_drugfp, dim_cellline, out_channels):
        super(HgnnEncoder, self).__init__()
        self.conv1 = HypergraphConv(out_channels, out_channels)
        self.batch1 = nn.BatchNorm1d(out_channels)
        self.conv2 = HypergraphConv(out_channels, out_channels)
        self.batch2 = nn.BatchNorm1d(out_channels)
        self.conv3 = HypergraphConv(out_channels, out_channels)
        self.act = nn.ReLU()
        self.xlin = nn.Linear(dim_drugfp, out_channels)
        self.ylin = nn.Linear(dim_cellline, out_channels)

    def forward(self, x, y, edge):
        x = self.xlin(x)
        y = self.ylin(y)
        z = torch.cat((x, y), dim=0)
        z = self.batch1(self.act(self.conv1(z, edge)))
        z = self.batch2(self.act(self.conv2(z, edge)))
        z = self.act(self.conv3(z, edge))
        return z




class BioEncoder(nn.Module):
    def __init__(self, dim_drug, dim_cellline, output):
        super(BioEncoder, self).__init__()

        # --- 定义 GIN 第一层的内部 MLP ---
        # 结构通常为: Linear -> BatchNorm -> ReLU -> Linear
        nn1 = nn.Sequential(
            nn.Linear(dim_drug, output),
            nn.BatchNorm1d(output),
            nn.ReLU(),
            nn.Linear(output, output)
        )
        # train_eps=True 允许模型自适应学习中心节点和邻居节点的权重比例
        self.conv1 = GINConv(nn1, train_eps=True)
        self.batch_conv1 = nn.BatchNorm1d(output)

        # --- 定义 GIN 第二层的内部 MLP ---
        nn2 = nn.Sequential(
            nn.Linear(output, output),
            nn.BatchNorm1d(output),
            nn.ReLU(),
            nn.Linear(output, output)
        )
        self.conv2 = GINConv(nn2, train_eps=True)
        self.batch_conv2 = nn.BatchNorm1d(output)

        # --- 细胞系特征提取不变 ---
        self.fc_cell1 = nn.Linear(dim_cellline, output)
        self.batch_cell1 = nn.BatchNorm1d(output)
        self.fc_cell2 = nn.Linear(output, output)

        self.reset_para()
        self.act = nn.ReLU()

    def reset_para(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        return

    # 注意：我删掉了原本没用到的 ibatch 参数
    def forward(self, drug_feature, drug_adj, gexpr_data):
        # 第一层 GIN
        x_drug = self.conv1(drug_feature, drug_adj)
        x_drug = self.batch_conv1(self.act(x_drug))

        # 第二层 GIN
        x_drug = self.conv2(x_drug, drug_adj)
        x_drug = self.batch_conv2(self.act(x_drug))

        # 细胞系处理
        x_cellline = torch.tanh(self.fc_cell1(gexpr_data))
        x_cellline = self.batch_cell1(x_cellline)
        x_cellline = self.act(self.fc_cell2(x_cellline))

        return x_drug, x_cellline


class AtomCrossAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads=4):
        super(AtomCrossAttention, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(embed_dim=hidden_dim,
                                                    num_heads=num_heads,
                                                    batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x_A, mask_A, x_B, mask_B):
        pad_mask_A = ~mask_A
        pad_mask_B = ~mask_B

        attn_out_A, attn_weights_A = self.multihead_attn(
            query=x_A, key=x_B, value=x_B, key_padding_mask=pad_mask_B)

        attn_out_B, attn_weights_B = self.multihead_attn(
            query=x_B, key=x_A, value=x_A, key_padding_mask=pad_mask_A)

        x_A_interacted = self.norm1(x_A + attn_out_A)
        x_B_interacted = self.norm2(x_B + attn_out_B)

        return x_A_interacted, x_B_interacted, attn_weights_A, attn_weights_B


class Decoder(torch.nn.Module):
    def __init__(self, in_channels):
        super(Decoder, self).__init__()
        self.fc1 = nn.Linear(in_channels, in_channels // 2)
        self.batch1 = nn.BatchNorm1d(in_channels // 2)
        self.fc2 = nn.Linear(in_channels // 2, in_channels // 4)
        self.batch2 = nn.BatchNorm1d(in_channels // 4)
        self.fc3 = nn.Linear(in_channels // 4, 1)

        self.reset_parameters()
        self.drop_out = nn.Dropout(0.4)
        self.act = nn.Tanh()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, h1):
        h = self.act(self.fc1(h1))
        h = self.batch1(h)
        h = self.drop_out(h)
        h = self.act(self.fc2(h))
        h = self.batch2(h)
        h = self.drop_out(h)
        h = self.fc3(h)
        return torch.sigmoid(h.squeeze(dim=1))


class SynACH(torch.nn.Module):
    # 【修改2】在初始化中增加 drug_num 参数
    def __init__(self, bio_encoder, graph_encoder, decoder, drug_num):
        super(SynACH, self).__init__()
        self.bio_encoder = bio_encoder
        self.graph_encoder = graph_encoder
        self.decoder = decoder
        self.drug_num = drug_num  # 【修改3】将其作为类的属性保存下来

        self.cross_attn = AtomCrossAttention(256, 4)
        self.ln_d_micro = nn.LayerNorm(256)
        self.ln_d_macro = nn.LayerNorm(256)
        self.ln_c_micro = nn.LayerNorm(256)
        self.ln_c_macro = nn.LayerNorm(256)
        self.reset_parameters()

    def reset_parameters(self):
        reset(self.bio_encoder)
        reset(self.graph_encoder)
        reset(self.decoder)
        reset(self.cross_attn)
        reset(self.ln_c_macro)
        reset(self.ln_c_micro)
        reset(self.ln_d_macro)
        reset(self.ln_d_micro)

    def forward(self, drug_feature, drug_adj, ibatch, gexpr_data, drug_fp, adj, druga_id, drugb_id, cellline_id, return_attn=False):
        all_node_feats, cline_emb_mol = self.bio_encoder(drug_feature, drug_adj, gexpr_data)
        graph_embed = self.graph_encoder(drug_fp, gexpr_data, adj)

        all_dense_feats, all_masks = to_dense_batch(all_node_feats, ibatch)

        idx_A = druga_id
        idx_B = drugb_id
        cline_index = cellline_id - self.drug_num

        dense_A = all_dense_feats[idx_A]
        mask_A = all_masks[idx_A]

        dense_B = all_dense_feats[idx_B]
        mask_B = all_masks[idx_B]


        interact_A, interact_B, attn_weights_A, attn_weights_B = self.cross_attn(dense_A, mask_A, dense_B, mask_B)

        interact_A = interact_A * mask_A.unsqueeze(-1)
        interact_B = interact_B * mask_B.unsqueeze(-1)

        sum_A = interact_A.sum(dim=1)
        count_A = mask_A.sum(dim=1, keepdim=True).clamp(min=1)
        pooled_A = sum_A / count_A

        sum_B = interact_B.sum(dim=1)
        count_B = mask_B.sum(dim=1, keepdim=True).clamp(min=1)
        pooled_B = sum_B / count_B




        drug_micro_emb = self.ln_d_micro(pooled_A + pooled_B)
        drug_macro_emb = self.ln_d_macro(graph_embed[druga_id, :] + graph_embed[drugb_id, :])
        cline_micro_emb = self.ln_c_micro(cline_emb_mol[cline_index, :])
        cline_macro_emb = self.ln_c_macro(graph_embed[cellline_id, :])

        drug_embedding = torch.concat((drug_micro_emb, drug_macro_emb), 1)
        cline_embedding = torch.concat((cline_micro_emb, cline_macro_emb), 1)



        h_graph = torch.concat((drug_embedding, cline_embedding), 1)

        res = self.decoder(h_graph)

        # 【根据需求决定返回内容】
        if return_attn:
            # 只在做 case study 的时候返回权重
            return res, attn_weights_A, attn_weights_B
        else:
            # 正常训练/测试时，只返回预测结果，完全不影响你的 main 函数
            return res
