import torch
import torch.nn as nn
import torch.nn.functional as F

class TypedMeanSAGELayer(nn.Module):
    def __init__(self,node_types,relation_specs,hidden_dim,dropout):
        super().__init__(); self.node_types=list(node_types); self.relation_specs=list(relation_specs)
        self.message_maps=nn.ModuleList([nn.Linear(hidden_dim,hidden_dim,bias=False) for _ in self.relation_specs])
        self.self_maps=nn.ModuleDict({nt:nn.Linear(hidden_dim,hidden_dim) for nt in self.node_types})
        self.norms=nn.ModuleDict({nt:nn.LayerNorm(hidden_dim) for nt in self.node_types}); self.dropout=nn.Dropout(dropout)
    def forward(self,x_dict,edge_index_dict,node_counts):
        relation_sum={nt:torch.zeros_like(x_dict[nt]) for nt in self.node_types}
        relation_presence={nt:torch.zeros((node_counts[nt],1),dtype=x_dict[nt].dtype,device=x_dict[nt].device) for nt in self.node_types}
        for spec,mapping in zip(self.relation_specs,self.message_maps):
            edge=edge_index_dict[spec["key"]]
            if edge.numel()==0: continue
            st,dt=spec["src"],spec["dst"]; si,di=edge[0],edge[1]
            messages=mapping(x_dict[st][si]); agg=torch.zeros_like(x_dict[dt]).index_add(0,di,messages)
            degree=torch.bincount(di,minlength=node_counts[dt]).to(agg.dtype).unsqueeze(-1)
            agg=agg/degree.clamp_min(1.0); relation_sum[dt]+=agg; relation_presence[dt]+=(degree>0).to(agg.dtype)
        out={}
        for nt in self.node_types:
            rel=relation_sum[nt]/relation_presence[nt].clamp_min(1.0)
            update=self.self_maps[nt](x_dict[nt])+rel
            out[nt]=self.norms[nt](x_dict[nt]+self.dropout(F.gelu(update)))
        return out

class BGLCRelationalGraphSAGE(nn.Module):
    def __init__(self,node_counts,feature_dims,relation_specs,hidden_dim=64,num_layers=2,dropout=0.5):
        super().__init__(); self.node_types=list(node_counts); self.node_counts=dict(node_counts)
        if "Drug" not in feature_dims: raise ValueError("Drug molecular features required")
        self.id_embeddings=nn.ModuleDict({nt:nn.Embedding(n,hidden_dim) for nt,n in node_counts.items() if nt!="Drug"})
        for emb in self.id_embeddings.values(): nn.init.xavier_uniform_(emb.weight)
        self.feature_projections=nn.ModuleDict({nt:nn.Linear(dim,hidden_dim) for nt,dim in feature_dims.items()})
        self.input_norms=nn.ModuleDict({nt:nn.LayerNorm(hidden_dim) for nt in self.node_types})
        self.layers=nn.ModuleList([TypedMeanSAGELayer(self.node_types,relation_specs,hidden_dim,dropout) for _ in range(num_layers)])
        self.decoder=nn.Bilinear(hidden_dim,hidden_dim,1)
        self.dropout=nn.Dropout(dropout)
    def encode(self,features,edge_index_dict):
        x={}; device=next(self.parameters()).device
        for nt in self.node_types:
            if nt=="Drug": h=self.feature_projections["Drug"](features["Drug"])
            else:
                idx=torch.arange(self.node_counts[nt],device=device); h=self.id_embeddings[nt](idx)
                if nt in self.feature_projections: h=h+self.feature_projections[nt](features[nt])
            x[nt]=self.input_norms[nt](F.gelu(h))
        for layer in self.layers: x=layer(x,edge_index_dict,self.node_counts)
        return x
    def score_pairs(self,embeddings,edge_pairs):
        return self.decoder(embeddings["Drug"][edge_pairs[0]],embeddings["Target"][edge_pairs[1]]).squeeze(-1)
