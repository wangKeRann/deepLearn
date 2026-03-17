import torch
import torch.nn as nn
import torch.nn.functional as F

class IntraModalGraph(nn.Module):
    def __init__(self, in_dim=128, num_nodes=8):
        super(IntraModalGraph, self).__init__()
        self.num_nodes = num_nodes
        self.node_dim = in_dim // num_nodes
        self.qkv = nn.Linear(self.node_dim, self.node_dim * 3)
        self.proj = nn.Linear(in_dim, in_dim)
        self.norm = nn.LayerNorm(in_dim)
    def forward(self, x):
        b, c = x.size()
        nodes = x.view(b, self.num_nodes, self.node_dim)
        qkv = self.qkv(nodes).chunk(3, dim=-1)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * (self.node_dim ** -0.5)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).view(b, c)
        return self.norm(x + self.proj(out))
class DynamicGNNFusion(nn.Module):
    def __init__(self, feature_dim=128):
        super().__init__()
        self.global_query = nn.Parameter(torch.randn(1, 1, feature_dim))
        self.key_proj = nn.Linear(feature_dim, feature_dim)
        self.gamma = nn.Parameter(torch.zeros(1))
    def forward(self, f_v, f_c, f_a):
        batch_size = f_v.size(0)
        h = torch.stack([f_v, f_c, f_a], dim=1) 
        valid_mask = (torch.norm(h, dim=-1) > 1e-5).float() # [batch, 3]

        # 2. 图注意力机制 (Graph Attention)：主节点向三个模态节点发送 Query
        Q = self.global_query.expand(batch_size, -1, -1) # [batch, 1, 128]
        K = self.key_proj(h) # [batch, 3, 128]
        
        # 计算各模态的重要性得分 (Importance Scores)
        scores = torch.bmm(Q, K.transpose(1, 2)) / (128 ** 0.5) # [batch, 1, 3]

        # 3. 容错物理切断：如果模态已死，将其重要性得分强制降为负无穷
        scores = scores.masked_fill(valid_mask.unsqueeze(1) == 0, -1e9)

        # 4. 转化为百分比权重 (Importance Weights)
        importance_weights = torch.sigmoid(scores)
        
        # 训练时加入权重的随机抖动，增强鲁棒性防止过拟合
        if self.training:
            weight_mask = (torch.rand_like(importance_weights) > 0.1).float()
            importance_weights = importance_weights * weight_mask
            sum_weights = importance_weights.sum(dim=-1, keepdim=True) + 1e-8
            importance_weights = importance_weights / sum_weights

        # 5. 自适应特征重加权 (Adaptive Feature Reweighting)
        # 核心改变：绝不进行跨模态混合！而是用算出的权重去缩放独立特征。
        # h_weighted 形状依然是 [batch, 3, 128]
        h_weighted = h + self.gamma * (h * importance_weights.transpose(1, 2))

        # 6. 终极防线：绝对零模态斩杀
        # 彻底掐死因为 LayerNorm 或者偏置项产生的幽灵复活特征
        h_final = h_weighted * valid_mask.unsqueeze(-1)

        # 返回的是经过 GNN 动态评估重要性后，但依然保持物理独立性的特征！
        return h_final[:, 0], h_final[:, 1], h_final[:, 2]

class NetworkFlowModel(nn.Module):
    def __init__(self, num_classes=5): 
        super(NetworkFlowModel, self).__init__()
        
        def conv_block(in_ch, out_ch, kernel):
            return nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel, padding=kernel//2),
                nn.InstanceNorm1d(out_ch),
                nn.ReLU(),
                nn.MaxPool1d(4),
                nn.Dropout(0.2)
            )

        self.vib_net = nn.Sequential(
            conv_block(4, 32, 15),
            conv_block(32, 64, 3),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(64, 128)
        )
        
        self.cur_net = nn.Sequential(
            conv_block(3, 32, 5),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(32, 128)
        )
        
        self.aud_net = nn.Sequential(
            conv_block(1, 32, 31),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(32, 128)
        )

        self.vib_micro = IntraModalGraph(128)
        self.cur_micro = IntraModalGraph(128)
        self.aud_micro = IntraModalGraph(128)
        
        # 独立辅助分类器
        self.aux_classifier_v = nn.Linear(128, num_classes)
        self.aux_classifier_c = nn.Linear(128, num_classes)
        self.aux_classifier_a = nn.Linear(128, num_classes)
        
        # 重要性感知图融合
        self.gnn_fusion = DynamicGNNFusion(128)
        
        self.classifier = nn.Sequential(
            nn.Linear(128 * 3 + 14, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, vib, cur, audio, temp):
        # 1. 模拟工业环境中的通信丢失
        if self.training:
            if torch.rand(1).item() < 0.2: vib = torch.zeros_like(vib)
            if torch.rand(1).item() < 0.2: cur = torch.zeros_like(cur)
            if torch.rand(1).item() < 0.2: audio = torch.zeros_like(audio)
            if torch.rand(1).item() < 0.2: temp = torch.zeros_like(temp)

        # 2. 局部特征提取
        ev = self.vib_micro(self.vib_net(vib))
        ec = self.cur_micro(self.cur_net(cur))
        ea = self.aud_micro(self.aud_net(audio))
        
        # 3. 源头斩杀：确保纯 0 输入产生纯 0 特征
        if vib.abs().max() < 1e-6: ev = torch.zeros_like(ev)
        if cur.abs().max() < 1e-6: ec = torch.zeros_like(ec)
        if audio.abs().max() < 1e-6: ea = torch.zeros_like(ea)

        # 4. 辅助任务：逼迫各模态具备独立作战能力
        if self.training:
            logits_v = self.aux_classifier_v(ev)
            logits_c = self.aux_classifier_c(ec)
            logits_a = self.aux_classifier_a(ea)
        
        # 5. 重要性感知 GNN 动态加权（隔离式图网络）
        fv, fc, fa = self.gnn_fusion(ev, ec, ea)
        
        # 6. 计算低频物理特征以补充全局诊断常识
        with torch.no_grad():
            v_rms = torch.sqrt(torch.mean(vib**2, dim=2) + 1e-8)
            c_rms = torch.sqrt(torch.mean(cur**2, dim=2) + 1e-8)
            a_rms = torch.sqrt(torch.mean(audio**2, dim=2) + 1e-8)
            v_max = torch.max(torch.abs(vib), dim=2)[0]
            ref_info = torch.cat([v_rms, v_max, c_rms, a_rms, temp], dim=1)
        
        # 7. 晚期拼接与最终分类
        feat = torch.cat([fv, fc, fa, ref_info], dim=1)
        final_logits = self.classifier(feat)
        
        if self.training:
            return final_logits, logits_v, logits_c, logits_a
        else:
            return final_logits