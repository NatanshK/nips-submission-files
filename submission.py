import torch
import torch.nn as nn
import torch.nn.functional as F
from braindecode.models import EEGNeX

# DSU block definition (from your training script)
class DSU1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilations=(1,2,4), dropout=0.1, use_se=False):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.dilations = tuple(dilations)
        self.use_se = use_se
        self.branches = nn.ModuleList()
        for d in self.dilations:
            pad = d * (kernel_size - 1) // 2
            dw = nn.Conv1d(in_ch, in_ch, kernel_size, padding=pad, dilation=d, groups=in_ch, bias=False)
            pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
            self.branches.append(nn.Sequential(dw, pw, nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True)))
        self.fuse = nn.Sequential(
            nn.Conv1d(out_ch * len(self.dilations), out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        self.res_proj = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm1d(out_ch))
            if in_ch != out_ch else None
        )
        if use_se:
            mid = max(4, out_ch//8)
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Conv1d(out_ch, mid, 1),
                nn.ReLU(),
                nn.Conv1d(mid, out_ch, 1),
                nn.Sigmoid()
            )
        else:
            self.se = None
    
    def forward(self, x):
        outs = [b(x) for b in self.branches]
        xcat = torch.cat(outs, dim=1)
        fused = self.fuse(xcat)
        if self.se is not None:
            fused = fused * self.se(fused)
        res = x if self.res_proj is None else self.res_proj(x)
        return F.relu(fused + res)


# DSU + BiGRU model definition (from your training script)
class DSU_BiGRU_Model(nn.Module):
    def __init__(self, in_ch=12, chs=(32,64,128), rnn_hidden=64, drops=0.3, dilations=(1,2,4), use_se=True):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv1d(in_ch, chs[0], kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(chs[0]),
            nn.ReLU(inplace=True)
        )
        self.dsu1 = DSU1D(chs[0], chs[0], kernel_size=3, dilations=dilations, dropout=0.05, use_se=use_se)
        self.pool1 = nn.MaxPool1d(2)
        self.dsu2 = DSU1D(chs[0], chs[1], kernel_size=3, dilations=dilations, dropout=0.1, use_se=use_se)
        self.pool2 = nn.MaxPool1d(2)
        self.dsu3 = DSU1D(chs[1], chs[2], kernel_size=3, dilations=dilations, dropout=0.15, use_se=use_se)
        self.pool3 = nn.MaxPool1d(2)
        self.rnn = nn.GRU(
            input_size=chs[2],
            hidden_size=rnn_hidden,
            num_layers=1,
            bidirectional=True,
            batch_first=True
        )
        self.global_pool = lambda x: x.mean(dim=1)
        self.head = nn.Sequential(
            nn.Linear(rnn_hidden*2, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(drops),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(drops),
            nn.Linear(64, 1)
        )
    
    def forward(self, x):
        # x: (B, C, T)
        x = self.initial(x)
        x = self.dsu1(x)
        x = self.pool1(x)
        x = self.dsu2(x)
        x = self.pool2(x)
        x = self.dsu3(x)
        x = self.pool3(x)   # (B, chs[2], T')
        x = x.permute(0, 2, 1)  # (B, T', ch)
        x, _ = self.rnn(x)      # (B, T', 2*h)
        x = self.global_pool(x) # (B, 2*h)
        return self.head(x).squeeze(1)


# Wrapper model to ensure correct output shape
class SubmissionModelWrapper(nn.Module):
    """
    Wrapper to ensure output is always (batch_size, 1, 1) shape
    as expected by the evaluation script: y_pred.detach().cpu().numpy()[0][0]
    """
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
    
    def forward(self, x):
        # Get prediction from base model
        out = self.base_model(x)
        
        # Ensure output shape is (batch_size, 1, 1)
        if out.dim() == 1:
            # Shape is (batch_size,) -> (batch_size, 1, 1)
            out = out.unsqueeze(-1).unsqueeze(-1)
        elif out.dim() == 2:
            # Shape is (batch_size, 1) -> (batch_size, 1, 1)
            out = out.unsqueeze(-1)
        elif out.dim() == 3:
            # Already (batch_size, 1, 1) or (batch_size, x, y)
            pass
        
        return out


class Submission:
    def __init__(self, SFREQ, DEVICE):
        self.sfreq = SFREQ
        self.device = DEVICE

    def get_model_challenge_1(self):
        # Initialize model with same parameters as training
        # Note: Input channels should be 129 based on the challenge format
        base_model = DSU_BiGRU_Model(
            in_ch=129,  # Challenge uses 129 channels
            chs=(64, 128, 256),
            rnn_hidden=128,
            drops=0.3,
            dilations=(1, 2, 4),
            use_se=True
        )
        
        # Load weights from checkpoint
        checkpoint = torch.load(
            "/app/input/res/sub_dsu/dsu_bigrumodel.pt",
            map_location=self.device
        )
        
        # Handle different checkpoint formats
        if 'model_state' in checkpoint:
            base_model.load_state_dict(checkpoint['model_state'])
        else:
            base_model.load_state_dict(checkpoint)
        
        # Wrap model to ensure correct output shape
        model_challenge1 = SubmissionModelWrapper(base_model).to(self.device)
        
        return model_challenge1

    def get_model_challenge_2(self):
        model_challenge2 = EEGNeX(
            n_chans=129, n_outputs=1, n_times=int(2 * self.sfreq)
        ).to(self.device)
        # model_challenge2.load_state_dict(torch.load("/app/input/res/weights_challenge_2.pt", map_location=self.device))
        return model_challenge2