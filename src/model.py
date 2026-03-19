## Define models and layer.
## Generate models
from .type import *
import copy
import random

# Set default random seed for reproducibility
random.seed(42)

class Layer:
    # Class variable to store precision distribution ratios
    # Format: {model_name: {'W16A16': ratio, 'W4A4': ratio, 'SKIP': ratio}}
    _precision_ratios = {}
    _random_seed = 42  # Default random seed
    
    @classmethod
    def set_random_seed(cls, seed=42):
        """
        Set random seed for precision distribution
        
        Args:
            seed: Random seed value (default: 42)
        """
        cls._random_seed = seed
        random.seed(seed)
    
    @classmethod
    def set_precision_ratios(cls, model_name, w16a16_ratio=1, w4a4_ratio=0, skip_ratio=0):
        """
        Set precision distribution ratios for MoE layers (GATE, MOE_FC, ACT, AGGREGATE)
        
        Args:
            model_name: Model name (e.g., "MixtralMoE", "PhiMoE")
            w16a16_ratio: Ratio for W16A16 precision (default: 1.0)
            w4a4_ratio: Ratio for W4A4 precision (default: 0.0)
            skip_ratio: Ratio for SKIP (0 precision, default: 0.0)
        
        Note: Ratios should sum to 1.0. If not, they will be normalized.
        """
        total = w16a16_ratio + w4a4_ratio + skip_ratio
        if total > 0:
            cls._precision_ratios[model_name] = {
                'W16A16': w16a16_ratio / total,
                'W4A4': w4a4_ratio / total,
                'SKIP': skip_ratio / total
            }
        else:
            # Default: all W16A16
            cls._precision_ratios[model_name] = {
                'W16A16': 1.0,
                'W4A4': 0.0,
                'SKIP': 0.0
            }
    
    @classmethod
    def _get_precision_by_ratio(cls, model_name):
        """
        Get precision based on configured ratios for the model
        
        Returns:
            DataType: W16A16, W4A4, or SKIP
        """
        if model_name not in cls._precision_ratios:
            # If not configured, use default ratios from set_precision_ratios default parameters
            # This allows default parameter values to take effect automatically
            cls.set_precision_ratios(model_name)  # Use default parameters
        
        ratios = cls._precision_ratios[model_name]
        rand = random.random()
        
        if rand < ratios['W16A16']:
            return DataType.W16A16
        elif rand < ratios['W16A16'] + ratios['W4A4']:
            return DataType.W4A4
        else:
            return DataType.SKIP

    def __init__(self, stage, name, type, has_weight, dtype, m, n, k, numOp, model_name=None):
        self.stage = stage
        self.name = name
        self.type = type
        self.has_weight = has_weight
        self.m = m
        self.n = n
        self.k = k
        self.numOp = numOp
        self.model_name = model_name  # Save model name for later use
        
        # Determine dtype for MoE layers. If no ratio is configured, default remains W16A16.
        if model_name in ["MixtralMoE", "PhiMoE", "DeepseekMoE"] and \
           type in [LayerType.GATE, LayerType.MOE_FC, LayerType.ACT, LayerType.AGGREGATE]:
            if model_name in self._precision_ratios:
                self.dtype = self._get_precision_by_ratio(model_name)
            else:
                self.dtype = dtype
        elif model_name == "DeepseekMoE" and (name in ["dense_ffn1", "dense_ffn2"] or
                                              name.startswith("dense_ffn1_") or
                                              name.startswith("dense_ffn2_")):
            if model_name in self._precision_ratios:
                self.dtype = self._get_precision_by_ratio(model_name)
            else:
                self.dtype = dtype
        else:
            # Otherwise use the passed dtype
            self.dtype = dtype

        # FP16:2 bytes, INT8:1 byte
        # SKIP: 0 bytes (layer is skipped)
        self.dbyte = 2
        if self.dtype == DataType.W8A8:
            self.dbyte = 1
        elif self.dtype == DataType.W4A4:
            self.dbyte = 1/2
        elif self.dtype == DataType.W3A3:
            self.dbyte = 3/8
        elif self.dtype == DataType.W2A2:
            self.dbyte = 1/4
        elif self.dtype == DataType.W6A6:
            self.dbyte = 3/4
        elif self.dtype == DataType.SKIP:
            self.dbyte = 0
        # Optional per-layer byte overrides for mixed-precision studies.
        # If None, fallback to dtype-derived self.dbyte.
        self.weight_dbyte = None
        self.activation_dbyte = None
        self.output_dbyte = None
        self.compute_dbyte = None
        self.bound = 'compute'
        self.exec_time = 0
        self.energy = 0
        assert isinstance(type, LayerType), "Not support layer type"
        assert isinstance(self.dtype, DataType), "Not support data type"

    def get_weight_dbyte(self):
        return self.dbyte if self.weight_dbyte is None else self.weight_dbyte

    def get_activation_dbyte(self):
        return self.dbyte if self.activation_dbyte is None else self.activation_dbyte

    def get_output_dbyte(self):
        return self.dbyte if self.output_dbyte is None else self.output_dbyte

    def get_compute_dbyte(self):
        return self.dbyte if self.compute_dbyte is None else self.compute_dbyte

    def get_weight_size(self):
        """Calculate the parameter size of the layer (in bytes)"""
        # If layer is skipped, return 0 weight size
        if self.dtype == DataType.SKIP:
            return 0
        
        if not self.has_weight:
            return 0
        
        # Only calculate weight size for specific layers: MOE_FC and dense_ffn layers
        if self.type == LayerType.MOE_FC:
            weight_dbyte = self.get_weight_dbyte()
            # Weight matrix size: k * n * dbyte
            weight_size = self.k * self.n * weight_dbyte
            # If there is a bias term, add bias size: n * dbyte
            bias_size = self.n * weight_dbyte
            return (weight_size + bias_size)             #compensator:Int3: x1.03835  Int2: x1.0575
        elif self.type == LayerType.FC and (self.name in ['dense_ffn1', 'dense_ffn2'] or 
                                            self.name.startswith('dense_ffn1_') or 
                                            self.name.startswith('dense_ffn2_')):
            weight_dbyte = self.get_weight_dbyte()
            # Weight matrix size: k * n * dbyte
            weight_size = self.k * self.n * weight_dbyte
            # If there is a bias term, add bias size: n * dbyte
            bias_size = self.n * weight_dbyte
            return (weight_size + bias_size)      #compensator:Int3: x1.01  Int2: x1.015
        #elif self.type == LayerType.NORM:
            # Normalization layers usually have scale and shift parameters
            #return 2 * self.n * self.dbyte
        else:
            return 0

    def get_infos(self):
        return self.m, self.n, self.k, self.numOp, self.dbyte

    def get_flops(self):
        # If layer is skipped, return 0 FLOPS
        if self.dtype == DataType.SKIP:
            return 0
        
        if self.type == LayerType.SOFTMAX:
            return 5 * self.m * self.n * self.numOp
        elif self.type == LayerType.ACT:
            if 'relu' in self.name:
                return 1 * self.m * self.n * self.numOp
            elif 'glu' in self.name:
                return 9 * self.m * self.n * self.numOp
            else:
                return 8 * self.m * self.n * self.numOp
        elif self.type == LayerType.NORM:
            return 5 * self.m * self.n * self.numOp
        elif self.type in [LayerType.FC, LayerType.MATMUL]:
            return 2 * self.m * self.n * self.k * self.numOp
        elif self.type in [LayerType.G2G, LayerType.X2G]:
            return 0
            #  MoE
        elif self.type == LayerType.GATE:
            #  routing 
            return 2 * self.m * self.n * self.k * self.numOp
        elif self.type == LayerType.MOE_FC:
            return 2 * self.m * self.n * self.k * self.numOp
        elif self.type == LayerType.AGGREGATE:
            # aggregate
            return self.m * self.n * self.numOp
        else:
            assert 0, "In Function \"get_flops\": Not support layer type"

    def get_size(self):
        # If layer is skipped, return 0 for all sizes
        if self.dtype == DataType.SKIP:
            return 0, 0, 0
        act_dbyte = self.get_activation_dbyte()
        weight_dbyte = self.get_weight_dbyte()
        out_dbyte = self.get_output_dbyte()
        
        in1 = self.numOp * self.m * self.k * act_dbyte
        in2 = self.numOp * self.n * self.k * weight_dbyte
        out = self.numOp * self.m * self.n * out_dbyte

        if self.type in [
                LayerType.SOFTMAX, LayerType.ACT, LayerType.G2G, LayerType.X2G
        ]:
            in1 = self.numOp * self.m * self.n * act_dbyte
            in2 = 0
            out = self.numOp * self.m * self.n * out_dbyte

            # For SwiGLU and GeGLU
            if 'glu' in self.name:
                in2 = in1

        elif self.type == LayerType.NORM:
            in1 = self.numOp * self.m * self.n * act_dbyte
            in2 = in1
            out = self.numOp * self.m * self.n * out_dbyte

        elif self.type == LayerType.AGGREGATE:
            # k stores top-k for AGGREGATE.
            topk = max(1, int(self.k))
            # expert outputs + routing weights -> aggregated output
            in1 = self.numOp * self.m * self.n * topk * act_dbyte
            in2 = self.numOp * self.m * topk * act_dbyte
            out = self.numOp * self.m * self.n * out_dbyte

        return in1, in2, out


class Transformer:
    def __init__(self, modelinfos, tensor_parallel=8):
        self.sum_decoder = []
        self.gen_decoder = []
        self.name = modelinfos['name']
        self.ndec = modelinfos['ndec']
        self.num_heads = modelinfos['num_heads']
        self.hdim = modelinfos['hdim']
        self.ff_scale = modelinfos['ff_scale']
        self.dtype = modelinfos['dtype']
        self.dhead = int(self.hdim / self.num_heads)
        self.tp = tensor_parallel
        # TODO(model-ext): Register new MoE families here and define defaults
        # (routed expert count/top-k). If not added here, the model runs dense FFN path.
        if self.name == "MixtralMoE":
            self.moe_experts = modelinfos.get('moe_experts', 8)  # Default 8 experts
            self.moe_topk = modelinfos.get('moe_topk', 1)          # By default, only top-1 is activated
            self.use_moe = True
        elif self.name == "PhiMoE":
            self.moe_experts = modelinfos.get('moe_experts', 16)  # Default 16 experts
            self.moe_topk = modelinfos.get('moe_topk', 1)          
            self.use_moe = True
        elif self.name == "DeepseekMoE":
            # DeepseekMoE: 64 routed experts, select top-6 each time
            # 2 shared experts are fixed on GPU (handled by dense_ffn1 and dense_ffn2 layers)
            self.moe_experts = modelinfos.get('moe_experts', 64)  # 64 routed experts
            self.moe_topk = modelinfos.get('moe_topk', 6)          # Select top-6 routed experts
            self.use_moe = True
        else:
            self.use_moe = False


    def build(self, batch, lin, lout, attn_on_hetero=False, moe_dense_ffn_mode='auto'):
        self.sum_decoder = []
        self.gen_decoder = []
        assert moe_dense_ffn_mode in ['auto', 'on', 'off'], \
            "moe_dense_ffn_mode must be one of: auto, on, off"
        if moe_dense_ffn_mode == 'on':
            include_moe_dense_ffn = True
        elif moe_dense_ffn_mode == 'off':
            include_moe_dense_ffn = False
        else:
            # Auto keeps shared dense experts only for models that define them.
            include_moe_dense_ffn = self.name == "DeepseekMoE"

        # Summarization block
        self.sum_decoder.append(
            Layer('sum', 'qkv', LayerType.FC, True, self.dtype,
                  batch*lin, 3*int(self.hdim/self.tp), self.hdim, 1, self.name)
        )
        if attn_on_hetero:
            self.sum_decoder.append(
                Layer('sum', 'comm_x2g', LayerType.X2G, False, self.dtype,
                      batch*lin, 2*int(self.hdim/self.tp), 1, 1)
            )
        self.sum_decoder.append(
            Layer('sum', 'score', LayerType.MATMUL, False, self.dtype,
                  lin, lin, self.dhead, int(self.num_heads/self.tp)*batch)
        )
        self.sum_decoder.append(
            Layer('sum', 'softmax', LayerType.SOFTMAX, False, self.dtype,
                  lin, lin, 1, int(self.num_heads/self.tp)*batch)
        )
        self.sum_decoder.append(
            Layer('sum', 'context', LayerType.MATMUL, False, self.dtype,
                  lin, self.dhead, lin, int(self.num_heads/self.tp)*batch)
        )
        self.sum_decoder.append(
            Layer('sum', 'proj', LayerType.FC, True, self.dtype,
                  batch*lin, self.hdim, int(self.hdim/self.tp), 1)
        )
        self.sum_decoder.append(
            Layer('sum', 'comm_g2g', LayerType.G2G, False, self.dtype,
                  batch*lin, self.hdim, 1, 1)
        )
        self.sum_decoder.append(
            Layer('sum', 'norm1', LayerType.NORM, False, self.dtype,
                  batch*lin, self.hdim, 1, 1)
        )
        # MoE Section
        if self.use_moe:
            # TODO(model-ext): If a new MoE uses a different block layout
            # (e.g., shared experts, different gating/activation),
            # modify both summarization and generation MoE blocks consistently.
            
            # gating layer
            self.sum_decoder.append(
                Layer('sum', 'gating', LayerType.GATE, True, self.dtype,
                      batch*lin, self.moe_experts, self.hdim, 1, self.name)
            )
            # Build MOE_FC layer only for top-k experts
            # For DeepseekMoE, MOE_FC layers use fixed ff_scale = 11/16
            moe_ff_scale = (11/16) if self.name == "DeepseekMoE" else self.ff_scale
            for e in range(self.moe_topk):
                self.sum_decoder.append(
                    Layer('sum', f'moe_fc1_{e}', LayerType.MOE_FC, True, self.dtype,
                          batch*lin, moe_ff_scale*self.hdim, self.hdim, 1, self.name)
                )
                self.sum_decoder.append(
                        Layer('sum', 'SwiGLU', LayerType.ACT, False, self.dtype,
                              batch*lin, moe_ff_scale*int(self.hdim/self.tp), 1, 1, self.name)
                    )
                # Expert down projection (ff_scale*hdim -> hdim)
                self.sum_decoder.append(
                    Layer('sum', f'moe_fc2_{e}', LayerType.MOE_FC, True, self.dtype,
                          batch*lin, self.hdim, moe_ff_scale*self.hdim, 1, self.name)
                )
            # aggregate layer
            self.sum_decoder.append(
                Layer('sum', 'moe_aggregate', LayerType.AGGREGATE, False, self.dtype,
                      batch*lin, self.hdim, self.moe_topk, 1, self.name)
            )
            # Optional residual/shared dense FFN path in MoE blocks.
            if include_moe_dense_ffn:
                if self.name == "DeepseekMoE":
                    # DeepseekMoE: 2 complete dense FFNs (shared experts), each with 2 FC layers + activation
                    # First dense FFN (shared expert 1)
                    self.sum_decoder.append(
                        Layer('sum', 'dense_ffn1_1', LayerType.FC, True, self.dtype,
                              batch*lin, self.hdim * self.ff_scale, self.hdim, 1, self.name)
                    )
                    self.sum_decoder.append(
                        Layer('sum', 'SwiGLU_1', LayerType.ACT, False, self.dtype,
                              batch*lin, self.ff_scale*int(self.hdim/self.tp), 1, 1, self.name)
                    )
                    self.sum_decoder.append(
                        Layer('sum', 'dense_ffn1_2', LayerType.FC, True, self.dtype,
                              batch*lin, self.hdim, self.hdim * self.ff_scale, 1, self.name)
                    )
                    # Second dense FFN (shared expert 2)
                    self.sum_decoder.append(
                        Layer('sum', 'dense_ffn2_1', LayerType.FC, True, self.dtype,
                              batch*lin, self.hdim * self.ff_scale, self.hdim, 1, self.name)
                    )
                    self.sum_decoder.append(
                        Layer('sum', 'SwiGLU_2', LayerType.ACT, False, self.dtype,
                              batch*lin, self.ff_scale*int(self.hdim/self.tp), 1, 1, self.name)
                    )
                    self.sum_decoder.append(
                        Layer('sum', 'dense_ffn2_2', LayerType.FC, True, self.dtype,
                              batch*lin, self.hdim, self.hdim * self.ff_scale, 1, self.name)
                    )
                else:
                    # Other MoE models (MixtralMoE, PhiMoE): single dense FFN
                    self.sum_decoder.append(
                        Layer('sum', 'dense_ffn1', LayerType.FC, True, self.dtype,
                              batch*lin, self.hdim * self.ff_scale, self.hdim, 1, self.name)
                    )
                    self.sum_decoder.append(
                        Layer('sum', 'SwiGLU', LayerType.ACT, False, self.dtype,
                              batch*lin, self.ff_scale*int(self.hdim/self.tp), 1, 1, self.name)
                    )
                    self.sum_decoder.append(
                        Layer('sum', 'dense_ffn2', LayerType.FC, True, self.dtype,
                              batch*lin, self.hdim, self.hdim * self.ff_scale, 1, self.name)
                    )
            
            
        else:
            # Dense FFN (Non-MoE case)
            if 'LLAMA' in self.name:
                self.sum_decoder.append(
                    Layer('sum', 'ff1', LayerType.FC, True, self.dtype,
                          batch*lin, self.ff_scale*int(self.hdim/self.tp), self.hdim, 1)
                )
                self.sum_decoder.append(
                    Layer('sum', 'ff2', LayerType.FC, True, self.dtype,
                          batch*lin, self.ff_scale*int(self.hdim/self.tp), self.hdim, 1)
                )
                self.sum_decoder.append(
                    Layer('sum', 'glu', LayerType.ACT, False, self.dtype,
                          batch*lin, self.ff_scale*int(self.hdim/self.tp), 1, 1)
                )
                self.sum_decoder.append(
                    Layer('sum', 'ff3', LayerType.FC, True, self.dtype,
                          batch*lin, self.hdim, self.ff_scale*int(self.hdim/self.tp), 1)
                )
            else:
                self.sum_decoder.append(
                    Layer('sum', 'ff1', LayerType.FC, True, self.dtype,
                          batch*lin, self.ff_scale*int(self.hdim/self.tp), self.hdim, 1)
                )
                if 'OPT' in self.name:
                    self.sum_decoder.append(
                        Layer('sum', 'relu', LayerType.ACT, False, self.dtype,
                              batch*lin, self.ff_scale*int(self.hdim/self.tp), 1, 1)
                    )
                else:
                    self.sum_decoder.append(
                        Layer('sum', 'gelu', LayerType.ACT, False, self.dtype,
                              batch*lin, self.ff_scale*int(self.hdim/self.tp), 1, 1)
                    )
                self.sum_decoder.append(
                    Layer('sum', 'ff2', LayerType.FC, True, self.dtype,
                          batch*lin, self.hdim, self.ff_scale*int(self.hdim/self.tp), 1)
                )
        self.sum_decoder.append(
            Layer('sum', 'comm_g2g', LayerType.G2G, False, self.dtype,
                  batch*lin, self.hdim, 1, 1)
        )
        self.sum_decoder.append(
            Layer('sum', 'norm2', LayerType.NORM, False, self.dtype,
                  batch*lin, self.hdim, 1, 1)
        )

        # Generation block
        for stage in range(1, lout):
            decoder = []
            decoder.append(
                Layer('gen', 'qkv', LayerType.FC, True, self.dtype,
                      batch, 3*int(self.hdim/self.tp), self.hdim, 1, self.name)
            )
            if attn_on_hetero:
                decoder.append(
                    Layer('gen', 'comm_x2g', LayerType.X2G, False, self.dtype,
                          batch, 3*int(self.hdim/self.tp), 1, 1)
                )
            decoder.append(
                Layer('gen', 'score', LayerType.MATMUL, False, self.dtype,
                      1, lin+stage, self.dhead, int(self.num_heads/self.tp)*batch)
            )
            decoder.append(
                Layer('gen', 'softmax', LayerType.SOFTMAX, False, self.dtype,
                      1, lin+stage, 1, int(self.num_heads/self.tp)*batch)
            )
            decoder.append(
                Layer('gen', 'context', LayerType.MATMUL, False, self.dtype,
                      1, self.dhead, lin+stage, int(self.num_heads/self.tp)*batch)
            )
            if attn_on_hetero:
                decoder.append(
                    Layer('gen', 'comm_x2g', LayerType.X2G, False, self.dtype,
                          1, self.dhead, 1, int(self.num_heads/self.tp)*batch)
                )
            decoder.append(
                Layer('gen', 'proj', LayerType.FC, True, self.dtype,
                      batch, self.hdim, int(self.hdim/self.tp), 1)
            )
            decoder.append(
                Layer('gen', 'comm_g2g', LayerType.G2G, False, self.dtype,
                      batch, self.hdim, 1, 1)
            )
            decoder.append(
                Layer('gen', 'norm1', LayerType.NORM, False, self.dtype,
                      batch, self.hdim, 1, 1)
            )
            if self.use_moe:
                decoder.append(
                    Layer('gen', 'gating', LayerType.GATE, True, self.dtype,
                          batch, self.moe_experts, self.hdim, 1, self.name)
                )
                # For DeepseekMoE, MOE_FC layers use fixed ff_scale = 11/16
                moe_ff_scale = (11/16) if self.name == "DeepseekMoE" else self.ff_scale
                for e in range(self.moe_topk):
                    decoder.append(
                        Layer('gen', f'moe_fc1_{e}', LayerType.MOE_FC, True, self.dtype,
                              batch, moe_ff_scale*self.hdim, self.hdim, 1, self.name)
                    )
                    decoder.append(
                            Layer('gen', 'SwiGLU', LayerType.ACT, False, self.dtype,
                                  batch, moe_ff_scale*int(self.hdim/self.tp), 1, 1, self.name)
                        )
                    # Expert down projection
                    decoder.append(
                        Layer('gen', f'moe_fc2_{e}', LayerType.MOE_FC, True, self.dtype,
                              batch, self.hdim, moe_ff_scale*self.hdim, 1, self.name)
                    )
                decoder.append(
                    Layer('gen', 'moe_aggregate', LayerType.AGGREGATE, False, self.dtype,
                          batch, self.hdim, self.moe_topk, 1, self.name)
                )
                # Optional residual/shared dense FFN path in MoE blocks.
                # TODO(model-ext): Keep this generation path aligned with the
                # summarization MoE branch above when adding new model variants.
                if include_moe_dense_ffn:
                    if self.name == "DeepseekMoE":
                        # DeepseekMoE: 2 complete dense FFNs (shared experts), each with 2 FC layers + activation
                        # First dense FFN (shared expert 1)
                        decoder.append(
                            Layer('gen', 'dense_ffn1_1', LayerType.FC, True, self.dtype,
                                  batch, self.hdim * self.ff_scale, self.hdim, 1, self.name)
                        )
                        decoder.append(
                            Layer('gen', 'SwiGLU_1', LayerType.ACT, False, self.dtype,
                                  batch, self.ff_scale*int(self.hdim/self.tp), 1, 1, self.name)
                        )
                        decoder.append(
                            Layer('gen', 'dense_ffn1_2', LayerType.FC, True, self.dtype,
                                  batch, self.hdim, self.hdim * self.ff_scale, 1, self.name)
                        )
                        # Second dense FFN (shared expert 2)
                        decoder.append(
                            Layer('gen', 'dense_ffn2_1', LayerType.FC, True, self.dtype,
                                  batch, self.hdim * self.ff_scale, self.hdim, 1, self.name)
                        )
                        decoder.append(
                            Layer('gen', 'SwiGLU_2', LayerType.ACT, False, self.dtype,
                                  batch, self.ff_scale*int(self.hdim/self.tp), 1, 1, self.name)
                        )
                        decoder.append(
                            Layer('gen', 'dense_ffn2_2', LayerType.FC, True, self.dtype,
                                  batch, self.hdim, self.hdim * self.ff_scale, 1, self.name)
                        )
                    else:
                        # Other MoE models (MixtralMoE, PhiMoE): single dense FFN
                        decoder.append(
                            Layer('gen', 'dense_ffn1', LayerType.FC, True, self.dtype,
                                  batch, self.hdim * self.ff_scale, self.hdim, 1, self.name)
                        )
                        decoder.append(
                            Layer('gen', 'SwiGLU', LayerType.ACT, False, self.dtype,
                                  batch, self.ff_scale*int(self.hdim/self.tp), 1, 1, self.name)
                        )
                        decoder.append(
                            Layer('gen', 'dense_ffn2', LayerType.FC, True, self.dtype,
                                  batch, self.hdim, self.hdim * self.ff_scale, 1, self.name)
                        )
                
                
                
            else:
                if 'LLAMA' in self.name:
                    decoder.append(
                        Layer('gen', 'ff1', LayerType.FC, True, self.dtype,
                              batch, self.ff_scale*int(self.hdim/self.tp), self.hdim, 1)
                    )
                    decoder.append(
                        Layer('gen', 'ff2', LayerType.FC, True, self.dtype,
                              batch, self.ff_scale*int(self.hdim/self.tp), self.hdim, 1)
                    )
                    decoder.append(
                        Layer('gen', 'glu', LayerType.ACT, False, self.dtype,
                              batch, self.ff_scale*int(self.hdim/self.tp), 1, 1)
                    )
                    decoder.append(
                        Layer('gen', 'ff3', LayerType.FC, True, self.dtype,
                              batch, self.hdim, self.ff_scale*int(self.hdim/self.tp), 1)
                    )
                else:
                    decoder.append(
                        Layer('gen', 'ff1', LayerType.FC, True, self.dtype,
                              batch, self.ff_scale*int(self.hdim/self.tp), self.hdim, 1)
                    )
                    if 'OPT' in self.name:
                        decoder.append(
                            Layer('gen', 'relu', LayerType.ACT, False, self.dtype,
                                  batch, self.ff_scale*int(self.hdim/self.tp), 1, 1)
                        )
                    else:
                        decoder.append(
                            Layer('gen', 'gelu', LayerType.ACT, False, self.dtype,
                                  batch, self.ff_scale*int(self.hdim/self.tp), 1, 1)
                        )
                    decoder.append(
                        Layer('gen', 'ff2', LayerType.FC, True, self.dtype,
                              batch, self.hdim, self.ff_scale*int(self.hdim/self.tp), 1)
                    )
            decoder.append(
                Layer('gen', 'comm_g2g', LayerType.G2G, False, self.dtype,
                      batch, self.hdim, 1, 1)
            )
            decoder.append(
                Layer('gen', 'norm2', LayerType.NORM, False, self.dtype,
                      batch, self.hdim, 1, 1)
            )
            self.gen_decoder.append(copy.deepcopy(decoder))
