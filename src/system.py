from .type import *
from .model import *
from .devices import *
from .config import *
import random
import re
import hashlib
RAMPATH = "./ramulator2"
RAMLOG = "./ramulator.out"

OPB_PRINT = False


class System:

    def __init__(self,
                 gpu_config,
                 modelinfos=None,
                 hetero_name: DeviceType = DeviceType.NONE,
                 hetero_config=None):
        scaling_factor = SCALING_FACTOR
        self.hetero_name = hetero_name
        self.GPU = xPU(DeviceType.GPU, gpu_config, scaling_factor)
        self.AttDevice = self.GPU
        if self.hetero_name == DeviceType.PIM:
            self.AttDevice = PIM(hetero_config, scaling_factor)

        elif self.hetero_name == DeviceType.CPU:
            self.AttDevice = xPU(DeviceType.CPU, hetero_config, scaling_factor)

        self.devices = {'GPU': self.GPU, 'Acc': self.AttDevice}

        self.model_set = 0
        if modelinfos is not None:
            self.model = Transformer(modelinfos,
                                     tensor_parallel=self.GPU.num_xpu)
            self.model_set = 1

        self.scaling_factor = scaling_factor

    def set_model(self, modelinfos):
        self.model = Transformer(modelinfos, tensor_parallel=self.GPU.num_xpu)
        self.model_set = 1

    def set_accelerator(self, modelinfos, name: DeviceType, config):
        self.hetero_name = name
        if self.hetero_name == DeviceType.PIM:
            ramulator = Ramulator(modelinfos, "ramulator2", "ramulator.out")
            self.devices['Acc'] = PIM(config,
                                      self.scaling_factor,
                                      ramulator)

        elif self.hetero_name == DeviceType.CPU:
            self.devices['Acc'] = xPU(DeviceType.CPU, config,
                                      self.scaling_factor)

    # Set all device to GPU
    def set_xpu(self, config):
        self.hetero_name = DeviceType.NONE
        self.GPU = xPU(DeviceType.GPU, config, self.scaling_factor)
        self.devices['GPU'] = self.GPU
        self.devices['Acc'] = self.GPU
        self.model.tp = self.GPU.num_xpu

    def _update_layer_dtype(self, layer, dtype):
        """Update layer's dtype and recalculate dbyte based on the new dtype"""
        layer.dtype = dtype
        # Recalculate dbyte based on dtype (same logic as in Layer.__init__)
        layer.dbyte = 2  # Default: FP16
        if dtype == DataType.W8A8:
            layer.dbyte = 1
        elif dtype == DataType.W4A4:
            layer.dbyte = 1/2
        elif dtype == DataType.W3A3:
            layer.dbyte = 3/8
        elif dtype == DataType.W2A2:
            layer.dbyte = 1/4
        elif dtype == DataType.W6A6:
            layer.dbyte = 3/4
        elif dtype == DataType.W16A16:
            layer.dbyte = 2
        elif dtype == DataType.W16A8:
            layer.dbyte = 2  # Weight is 16-bit, activation is 8-bit
        elif dtype == DataType.W8A16:
            layer.dbyte = 1  # Weight is 8-bit, activation is 16-bit
        elif dtype == DataType.SKIP:
            layer.dbyte = 0  # Skip layer (0 precision)

    def simulate(self,
                 batch_size,
                 lin,
                 lout,
                 perfs=None,
                 pipe=False,
                 parallel_ff=False,
                 attn_on_ndp=False,
                 power_constraint=False,
                 num_reqs=0,
                 gpu_fc_ratio=1.0,    # Ratio of dense_ffn FC layers assigned to GPU in PIM mode
                 pim_fc_dtype=DataType.W16A16,
                 enable_gen_weight_load_time=False,  # Default off: avoid per-token weight streaming inflation
                 gpu_moe_experts=-1,  # Number of experts pinned on GPU after prefill (-1: auto)
                 ndp_expert_wbit_budget=None,  # Weight-only quantization budget (2/3 bits) for NDP MOE_FC
                 baseline_mode='cameo',
                 monde_gpu_expert_ratio=0.06,
                 hobbit_hit_rate=0.55,
                 hobbit_miss_fp16_ratio=0.67,
                 hobbit_miss_int4_ratio=0.30,
                 hobbit_miss_skip_ratio=0.03,
                 moe_dense_ffn_mode='auto',
                 hide_moe_pe_latency=True):

        def add_infos(name, infos, time, energy, bound):
            new_name = name
            if new_name in infos.keys():
                infos[new_name]["time"] += time
                infos[new_name]["energy"] = [
                    eng + energy[i]
                    for i, eng in enumerate(infos[new_name]["energy"])
                ]
            else:
                infos[new_name] = {
                    "time": time,
                    "energy": energy,
                    "bound": bound
                }

        def acc_time(type, exec_times, exec_time):
            if type in exec_times.keys():
                exec_times[type] += exec_time
            else:
                exec_times[type] = exec_time

        def acc_energy(type, energies, energy):
            if type in energies.keys():
                energy_ = energies[type]
                energies[type] = [
                    energy_[i] + energy[i] for i in range(len(energy_))
                ]
            else:
                energies[type] = energy

        def _opb_print(layer, stage_name):
            # Check if off_traffic attribute exists and is non-zero
            # Some layers (e.g., communication layers, PIM-processed layers) may not have this attribute
            if OPB_PRINT and hasattr(layer, 'off_traffic') and layer.off_traffic != 0:
                opb = layer.get_flops() / layer.off_traffic
                tflops = layer.get_flops(
                ) / exec_time / 1000 / 1000 / 1000 / 1000
                print("{},{},{},{},{},{}".format(stage_name, batch_size, lin,
                                                 layer.name, opb, tflops))

        def _pipeline(layers, level=False):
            qkv_time, prj_time, score_time, context_time, x2g_time, softmax_time = 0, 0, 0, 0, 0, 0
            for layer in layers:
                if layer.name in ["qkv"]:
                    qkv_time += layer.exec_time
                elif layer.name in ["proj"]:
                    prj_time += layer.exec_time
                elif layer.name in ["comm_x2g"]:
                    x2g_time += layer.exec_time
                elif layer.name in ["score"]:
                    score_time += layer.exec_time
                elif layer.name in ["context"]:
                    context_time += layer.exec_time
                elif layer.name in ["softmax"]:
                    softmax_time += layer.exec_time

            minimum_ratio = 1 / (self.model.num_heads / self.GPU.num_xpu)
            if level == False:
                #softmax_time = 0
                attn_time = score_time + context_time + softmax_time
                if attn_time > x2g_time:
                    x2g_time *= minimum_ratio
                else:
                    x2g_time -= attn_time * (1 - minimum_ratio)

            else:
                #softmax_time = 0
                fc_time = qkv_time + prj_time
                attn_time = score_time + context_time + softmax_time
                if attn_time > fc_time:
                    qkv_time *= minimum_ratio
                    prj_time *= minimum_ratio

                    if attn_time > x2g_time:
                        x2g_time *= minimum_ratio
                    else:
                        x2g_time -= attn_time * (1 - minimum_ratio)
                else:
                    if fc_time > x2g_time:
                        x2g_time *= minimum_ratio
                        qkv_time -= attn_time * (1 - minimum_ratio) * (3 / 4)
                        prj_time -= attn_time * (1 - minimum_ratio) * (1 / 4)
                    else:
                        x2g_time -= attn_time * (1 - minimum_ratio)
                        qkv_time *= minimum_ratio
                        prj_time *= minimum_ratio
            softmax_time = 0

            for layer in layers:
                if layer.name in ["qkv"]:
                    layer.exec_time = qkv_time
                elif layer.name in ["proj"]:
                    layer.exec_time = prj_time
                elif layer.name in ["comm_x2g"]:
                    # for 2 comm_x2g layers
                    layer.exec_time = x2g_time / 2
                elif layer.name in ["softmax"]:
                    layer.exec_time = softmax_time

        def _ff_parallel(layers):
            bw_scale = self.devices['Acc'].peak_memory_bandwidth / self.devices[
                'GPU'].peak_memory_bandwidth
            for layer in layers:
                # Skip SKIP layers (dbyte = 0) - they have no execution time and would cause division by zero
                if layer.dtype == DataType.SKIP or layer.dbyte == 0:
                    continue
                
                # Check for feedforward layers: 
                # 1. Regular FF layers (name contains "ff")
                # 2. MOE_FC layers
                # 3. All FC layers (qkv, proj, dense_ffn, etc.) that are on PIM
                # Note: FC layers on PIM can run in parallel with GPU attention layers
                if "ff" in layer.name or layer.type == LayerType.MOE_FC or layer.type == LayerType.FC:
                    if layer.bound == "compute":
                        attn_flops = self.devices[
                            'GPU'].peak_memory_bandwidth / layer.dbyte * 2 * bw_scale
                        ratio = self.devices['GPU'].peak_flops / (
                            self.devices['GPU'].peak_flops + attn_flops)
                        layer.exec_time *= ratio

                    elif layer.bound == "memory":
                        attn_eff_bw = self.devices[
                            'GPU'].peak_memory_bandwidth * bw_scale / bs
                        ratio = self.devices['GPU'].peak_memory_bandwidth / (
                            self.devices['GPU'].peak_memory_bandwidth +
                            attn_eff_bw)
                        layer.exec_time *= ratio

        def _extract_expert_idx(layer_name):
            match = re.search(r'_(\d+)$', layer_name)
            if not match:
                return None
            return int(match.group(1))

        def _snapshot_pre_moe_parallel(layers):
            # Keep device-side execution stats before MoE critical-path trimming.
            for layer in layers:
                layer.pre_moe_parallel_exec_time = layer.exec_time
                layer.pre_moe_parallel_energy = layer.energy
                if hasattr(layer, 'device_breakdown_time_s'):
                    layer.pre_moe_parallel_device_breakdown_time_s = dict(
                        layer.device_breakdown_time_s)
                if hasattr(layer, 'device_breakdown_energy_pj'):
                    layer.pre_moe_parallel_device_breakdown_energy_pj = dict(
                        layer.device_breakdown_energy_pj)

        def _clear_device_breakdown_overrides(layer):
            attrs = [
                'device_breakdown_time_s',
                'device_breakdown_energy_pj',
                'pre_moe_parallel_device_breakdown_time_s',
                'pre_moe_parallel_device_breakdown_energy_pj'
            ]
            for attr in attrs:
                if hasattr(layer, attr):
                    delattr(layer, attr)

        def _energy_to_list(energy):
            if isinstance(energy, list):
                return energy
            if isinstance(energy, tuple):
                return list(energy)
            return [float(energy)]

        def _apply_moe_parallel(layers):
            # Top-k experts are executed in parallel during one MoE step.
            expert_layers = {}
            current_expert = None
            for layer in layers:
                if layer.type == LayerType.MOE_FC:
                    expert_idx = _extract_expert_idx(layer.name)
                    if expert_idx is None:
                        continue
                    current_expert = expert_idx
                    if expert_idx not in expert_layers:
                        expert_layers[expert_idx] = []
                    expert_layers[expert_idx].append(layer)
                elif layer.type == LayerType.ACT and current_expert is not None and \
                        'swiglu' in layer.name.lower():
                    expert_layers[current_expert].append(layer)
                elif layer.type in [LayerType.GATE, LayerType.AGGREGATE]:
                    current_expert = None

            if len(expert_layers) <= 1:
                return

            expert_times = {
                idx: sum(layer.exec_time for layer in layers_)
                for idx, layers_ in expert_layers.items()
            }
            slowest_idx = max(expert_times.items(), key=lambda x: x[1])[0]
            for idx, layers_ in expert_layers.items():
                if idx == slowest_idx:
                    continue
                for layer in layers_:
                    # Keep critical-path latency accounting under the
                    # "only slowest expert contributes" approximation.
                    # Energy is intentionally kept, since hidden experts still execute.
                    layer.exec_time = 0

        def _collect_moe_stats(layers):
            stats = {
                'gate_time': 0,
                'moe_fc_time': 0,
                'moe_fc_layers': [],
                'pim_fc_time': 0,
                'pim_fc_layers': [],
                'moe_act_time': 0,
                'moe_act_layers': [],
                'aggregate_time': 0,
                'total_weight_size': 0,
                'total_moe_time': 0
            }
            for layer in layers:
                if layer.type == LayerType.GATE:
                    stats['gate_time'] += layer.exec_time
                elif layer.type == LayerType.MOE_FC:
                    device_name = getattr(layer, 'exec_device', 'GPU')
                    stats['moe_fc_time'] += layer.exec_time
                    stats['total_moe_time'] += layer.exec_time
                    stats['total_weight_size'] += layer.get_weight_size()
                    stats['moe_fc_layers'].append({
                        'name': layer.name,
                        'time': layer.exec_time,
                        'weight_size': layer.get_weight_size(),
                        'dtype': layer.dtype.name,
                        'dbyte': layer.dbyte,
                        'device': device_name
                    })
                elif layer.type == LayerType.AGGREGATE:
                    stats['aggregate_time'] += layer.exec_time
                elif layer.type == LayerType.FC and 'dense_ffn' in layer.name and \
                        getattr(layer, 'exec_device', 'GPU') == 'PIM':
                    stats['pim_fc_time'] += layer.exec_time
                    stats['total_moe_time'] += layer.exec_time
                    stats['total_weight_size'] += layer.get_weight_size()
                    stats['pim_fc_layers'].append({
                        'name': layer.name,
                        'time': layer.exec_time,
                        'weight_size': layer.get_weight_size(),
                        'dtype': layer.dtype.name,
                        'dbyte': layer.dbyte
                    })
                elif layer.type == LayerType.ACT and \
                        ('glu' in layer.name.lower() or 'moe' in layer.name.lower()):
                    stats['moe_act_time'] += layer.exec_time
                    stats['moe_act_layers'].append({
                        'name': layer.name,
                        'time': layer.exec_time,
                        'dtype': layer.dtype.name
                    })
            return stats

        ndp_expert_wbyte = None
        if ndp_expert_wbit_budget is not None:
            assert ndp_expert_wbit_budget in [2, 3], \
                "ndp_expert_wbit_budget must be 2 or 3"
            ndp_expert_wbyte = ndp_expert_wbit_budget / 8.0

        def _reset_layer_byte_overrides(layer):
            layer.weight_dbyte = None
            layer.activation_dbyte = None
            layer.output_dbyte = None
            layer.compute_dbyte = None

        def _apply_ndp_moe_weight_quant(layer):
            if ndp_expert_wbyte is None:
                _reset_layer_byte_overrides(layer)
                return
            # CAMEO weight-only quantization:
            # keep activations/output at FP16 while quantizing expert weights.
            layer.weight_dbyte = ndp_expert_wbyte
            layer.activation_dbyte = 2
            layer.output_dbyte = 2
            layer.compute_dbyte = ndp_expert_wbyte

        baseline_mode = baseline_mode.lower()
        assert baseline_mode in ['cameo', 'monde', 'hobbit'], \
            "baseline_mode must be one of: cameo, monde, hobbit"
        moe_dense_ffn_mode = moe_dense_ffn_mode.lower()
        assert moe_dense_ffn_mode in ['auto', 'on', 'off'], \
            "moe_dense_ffn_mode must be one of: auto, on, off"
        assert 0.0 <= monde_gpu_expert_ratio <= 1.0, \
            "monde_gpu_expert_ratio must be in [0, 1]"
        assert 0.0 <= hobbit_hit_rate <= 1.0, \
            "hobbit_hit_rate must be in [0, 1]"
        assert 0.0 <= hobbit_miss_fp16_ratio <= 1.0 and \
               0.0 <= hobbit_miss_int4_ratio <= 1.0 and \
               0.0 <= hobbit_miss_skip_ratio <= 1.0, \
            "hobbit miss precision ratios must be in [0, 1]"

        miss_ratio_sum = hobbit_miss_fp16_ratio + \
            hobbit_miss_int4_ratio + hobbit_miss_skip_ratio
        if miss_ratio_sum > 0:
            hobbit_miss_fp16_ratio /= miss_ratio_sum
            hobbit_miss_int4_ratio /= miss_ratio_sum
            hobbit_miss_skip_ratio /= miss_ratio_sum

        if baseline_mode in ['monde', 'hobbit']:
            # Baseline default: NDP expert compute in FP16 (no extra quantization).
            ndp_expert_wbyte = None

        def _stable_prob(key):
            digest = hashlib.md5(key.encode('utf-8')).hexdigest()
            return int(digest[:8], 16) / float(16**8 - 1)

        def _is_moe_fc_on_gpu(layer_key):
            if baseline_mode == 'hobbit':
                return True
            if baseline_mode == 'monde':
                return _stable_prob(f"monde:{layer_key}") < monde_gpu_expert_ratio
            if not is_pim_exec_mode:
                return True
            return _stable_prob(f"cameo:{layer_key}") < cameo_gpu_expert_ratio

        def _apply_hobbit_moe_precision(layer, layer_key):
            if baseline_mode != 'hobbit':
                _reset_layer_byte_overrides(layer)
                return
            # Hobbit: among misses, 67% FP16 / 30% INT4 / 3% SKIP.
            # Convert to overall active-expert distribution using miss ratio.
            overall_skip = (1 - hobbit_hit_rate) * hobbit_miss_skip_ratio
            overall_int4 = (1 - hobbit_hit_rate) * hobbit_miss_int4_ratio
            r = _stable_prob(f"hobbit:{layer_key}")
            if r < overall_skip:
                self._update_layer_dtype(layer, DataType.SKIP)
            elif r < overall_skip + overall_int4:
                self._update_layer_dtype(layer, DataType.W4A4)
            else:
                self._update_layer_dtype(layer, DataType.W16A16)
            _reset_layer_byte_overrides(layer)
        # Model parallel execution of MOE experts on PIM    
        # def _moe_parallel(layers):
        #     # Model parallel execution of MOE experts on PIM
        #     # Collect all MOE_FC layers grouped by expert index
        #     import re
        #     import math
        #     moe_layers_by_expert = {}
        #     for layer in layers:
        #         if layer.type == LayerType.MOE_FC and 'moe_fc' in layer.name:
        #             # Extract expert index from layer name (e.g., 'moe_fc1_0' -> 0)
        #             match = re.search(r'moe_fc\d+_(\d+)', layer.name)
        #             if match:
        #                 expert_idx = int(match.group(1))
        #                 if expert_idx not in moe_layers_by_expert:
        #                     moe_layers_by_expert[expert_idx] = []
        #                 moe_layers_by_expert[expert_idx].append(layer)
            
        #     # If we have multiple experts, they can execute in parallel on PIM
        #     # But there are resource constraints:
        #     # 1. Memory bandwidth competition: more experts share the same bandwidth
        #     # 2. Parallelism limit: num_attacc units may limit max parallel experts
        #     num_experts = len(moe_layers_by_expert)
        #     if num_experts > 1:
        #         # Get PIM configuration for parallelism limit
        #         num_attacc = self.devices['Acc'].num_attacc if hasattr(self.devices['Acc'], 'num_attacc') else 1
                
        #         # Effective parallelism: number of experts that can truly run in parallel
        #         effective_parallelism = min(num_experts, num_attacc)
                
        #         # Calculate total time for each expert (before adjustments)
        #         expert_times = {}
        #         for expert_idx, expert_layers in moe_layers_by_expert.items():
        #             expert_time = sum(layer.exec_time for layer in expert_layers)
        #             expert_times[expert_idx] = expert_time
                
        #         # Model resource competition based on whether experts are memory-bound
        #         # For memory-bound experts, bandwidth competition increases execution time
        #         # For compute-bound experts, parallel execution is efficient
        #         avg_expert_time = sum(expert_times.values()) / len(expert_times)
                
        #         # Heuristic: if experts are similar size, they're likely memory-bound when many
        #         # Estimate memory-boundness: check if any layer has low ops_per_byte
        #         is_memory_bound = False
        #         for expert_layers in moe_layers_by_expert.values():
        #             for layer in expert_layers:
        #                 m, n, k, numOp, dbyte = layer.get_infos()
        #                 data_size = sum(layer.get_size())
        #                 flops = layer.get_flops()
        #                 ops_per_byte = flops / data_size if data_size > 0 else float('inf')
        #                 if ops_per_byte < 10:  # Memory-bound heuristic
        #                     is_memory_bound = True
        #                     break
        #             if is_memory_bound:
        #                 break
                
        #         # Adjust for parallel execution with resource competition
        #         if effective_parallelism < num_experts:
        #             # Need multiple batches to execute all experts
        #             num_batches = math.ceil(num_experts / effective_parallelism)
        #             # Each batch takes max(experts in batch) time
        #             max_expert_time = max(expert_times.values())
        #             total_time = max_expert_time * num_batches
                    
        #             # If memory-bound, bandwidth competition within each batch increases time
        #             if is_memory_bound:
        #                 # Bandwidth competition: each expert gets 1/effective_parallelism of bandwidth
        #                 # Time scales approximately linearly with effective_parallelism
        #                 total_time *= effective_parallelism
        #         else:
        #             # All experts can run in parallel
        #             max_expert_time = max(expert_times.values())
        #             total_time = max_expert_time
                    
        #             # If memory-bound, bandwidth competition increases time
        #             if is_memory_bound:
        #                 # Bandwidth competition: each expert gets 1/num_experts of bandwidth
        #                 total_time *= num_experts
                
        #         # Adjust layer times so that total accumulated time equals total_time
        #         # Find the slowest expert (will contribute to total time)
        #         slowest_expert_idx = max(expert_times.items(), key=lambda x: x[1])[0]
        #         slowest_expert_time = expert_times[slowest_expert_idx]
                
        #         # Set all other experts' layers to 0 (they run in parallel)
        #         for expert_idx, expert_layers in moe_layers_by_expert.items():
        #             if expert_idx != slowest_expert_idx:
        #                 for layer in expert_layers:
        #                     layer.exec_time = 0.0
                
        #         # Scale slowest expert's layers to match total_time
        #         if slowest_expert_time > 0:
        #             scale_factor = total_time / slowest_expert_time
        #             for layer in moe_layers_by_expert[slowest_expert_idx]:
        #                 layer.exec_time *= scale_factor
        # End of Model parallel execution of MOE experts on PIM
        assert self.model_set, "Need to set_model"
        attn_on_hetero = False
        if self.hetero_name == DeviceType.CPU:
            attn_on_hetero = True
        elif self.hetero_name == DeviceType.PIM:
            attn_on_hetero = attn_on_ndp
        self.model.build(batch_size, lin, lout, attn_on_hetero, moe_dense_ffn_mode=moe_dense_ffn_mode)
        second_batch_size = num_reqs % batch_size
        num_batches = 1
        target_bs = [batch_size]
        if num_reqs > 0:
            num_batches = int(num_reqs / batch_size)
            if second_batch_size > 0:
                target_bs = [batch_size, second_batch_size]

        s_flops = 0
        g_flops = 0

        gen_energies = {}

        unit_energy = {
            'g_all': 0,
            'g_offmem': 0,
            'g_l2': 0,
            'g_l1': 0,
            'g_reg': 0,
            'g_alu': 0,
            'g_comm': 0
        }

        perf_all = []
        energy_all = []
        e2e_total_energy_nj = 0.0
        
        is_pim_mode = self.hetero_name == DeviceType.PIM
        is_monde_mode = baseline_mode == 'monde'
        is_hobbit_mode = baseline_mode == 'hobbit'
        is_pim_exec_mode = is_pim_mode and not is_hobbit_mode
        attn_on_acc = (self.hetero_name == DeviceType.CPU) or \
            (is_pim_exec_mode and attn_on_ndp)
        s_decoder_first = self.model.sum_decoder
        g_decoder_first = self.model.gen_decoder

        breakdown_components = [
            'qkv', 'proj', 'matmul', 'softmax', 'dense_ffn', 'moe_fc',
            'gate', 'aggregate', 'act', 'norm', 'comm', 'fc_other', 'other'
        ]

        def _new_device_breakdown():
            stats = {'total_time_s': 0.0, 'total_energy_pj': 0.0}
            for comp in breakdown_components:
                stats[f'{comp}_time_s'] = 0.0
                stats[f'{comp}_energy_pj'] = 0.0
            return stats

        def _new_stage_device_breakdown():
            return {
                'prefill': {
                    'GPU': _new_device_breakdown(),
                    'NDP': _new_device_breakdown()
                },
                'decoding': {
                    'GPU': _new_device_breakdown(),
                    'NDP': _new_device_breakdown()
                }
            }

        def _layer_to_component(layer):
            lname = layer.name.lower()
            if layer.type == LayerType.FC:
                if 'qkv' in lname:
                    return 'qkv'
                if 'proj' in lname:
                    return 'proj'
                if 'dense_ffn' in lname or lname in ['ff1', 'ff2', 'ff3']:
                    return 'dense_ffn'
                return 'fc_other'
            if layer.type == LayerType.MOE_FC:
                return 'moe_fc'
            if layer.type == LayerType.MATMUL:
                return 'matmul'
            if layer.type == LayerType.SOFTMAX:
                return 'softmax'
            if layer.type == LayerType.GATE:
                return 'gate'
            if layer.type == LayerType.AGGREGATE:
                return 'aggregate'
            if layer.type == LayerType.ACT:
                return 'act'
            if layer.type == LayerType.NORM:
                return 'norm'
            if layer.type in [LayerType.G2G, LayerType.X2G]:
                return 'comm'
            return 'other'

        def _layer_to_device_bucket(layer):
            exec_device = getattr(layer, 'exec_device', 'GPU')
            if exec_device == 'GPU':
                return 'GPU'
            if exec_device == 'PIM' and is_pim_exec_mode:
                return 'NDP'
            return None

        def _collect_device_breakdown(layers):
            stats = {
                'GPU': _new_device_breakdown(),
                'NDP': _new_device_breakdown()
            }
            for layer in layers:
                split_time = getattr(
                    layer,
                    'pre_moe_parallel_device_breakdown_time_s',
                    getattr(layer, 'device_breakdown_time_s', None))
                split_energy = getattr(
                    layer,
                    'pre_moe_parallel_device_breakdown_energy_pj',
                    getattr(layer, 'device_breakdown_energy_pj', None))
                if split_time is not None and split_energy is not None:
                    comp = _layer_to_component(layer)
                    for dev in ['GPU', 'NDP']:
                        time_s = split_time.get(dev, 0.0)
                        energy_pj = split_energy.get(dev, 0.0)
                        if time_s == 0 and energy_pj == 0:
                            continue
                        stats[dev]['total_time_s'] += time_s
                        stats[dev]['total_energy_pj'] += energy_pj
                        stats[dev][f'{comp}_time_s'] += time_s
                        stats[dev][f'{comp}_energy_pj'] += energy_pj
                    continue

                dev = _layer_to_device_bucket(layer)
                if dev is None:
                    continue
                comp = _layer_to_component(layer)
                # Use pre-parallel snapshot for per-device breakdown so values
                # are not hidden by cross-device MoE critical-path trimming.
                time_s = getattr(layer, 'pre_moe_parallel_exec_time', layer.exec_time)
                energy_val = getattr(layer, 'pre_moe_parallel_energy', layer.energy)
                if isinstance(energy_val, (list, tuple)):
                    energy = list(energy_val)
                else:
                    energy = [energy_val]
                energy_pj = sum(energy)
                stats[dev]['total_time_s'] += time_s
                stats[dev]['total_energy_pj'] += energy_pj
                stats[dev][f'{comp}_time_s'] += time_s
                stats[dev][f'{comp}_energy_pj'] += energy_pj
            return stats

        def _accumulate_breakdown(dst, src, stage_name, scale):
            for dev in ['GPU', 'NDP']:
                for key, value in src[dev].items():
                    dst[stage_name][dev][key] += value * scale

        detailed_stage_totals = _new_stage_device_breakdown()

        # Pre-compute dense_ffn placement. In non-PIM mode, all FC stays on GPU.
        dense_ffn_layers_info = []
        for l_idx, layer in enumerate(s_decoder_first):
            if layer.type == LayerType.FC and 'dense_ffn' in layer.name:
                dense_ffn_layers_info.append(('sum', l_idx, layer.name))
        for gen_stage, decoder_block in enumerate(g_decoder_first):
            for l_idx, layer in enumerate(decoder_block):
                if layer.type == LayerType.FC and 'dense_ffn' in layer.name:
                    dense_ffn_layers_info.append((gen_stage, l_idx, layer.name))

        if is_pim_exec_mode and len(dense_ffn_layers_info) > 0:
            num_gpu_fc = max(1, int(len(dense_ffn_layers_info) * gpu_fc_ratio))
            random.seed(42)
            gpu_fc_indices = random.sample(
                range(len(dense_ffn_layers_info)),
                min(num_gpu_fc, len(dense_ffn_layers_info)))
            gpu_fc_layers_set = {dense_ffn_layers_info[i] for i in gpu_fc_indices}
        else:
            gpu_fc_layers_set = set(dense_ffn_layers_info)

        # Pre-compute MOE_FC placement.
        moe_fc_layers_info = []
        for l_idx, layer in enumerate(s_decoder_first):
            if layer.type == LayerType.MOE_FC:
                moe_fc_layers_info.append(('sum', l_idx, layer.name))
        for gen_stage, decoder_block in enumerate(g_decoder_first):
            for l_idx, layer in enumerate(decoder_block):
                if layer.type == LayerType.MOE_FC:
                    moe_fc_layers_info.append((gen_stage, l_idx, layer.name))

        total_moe_experts = self.model.moe_experts if hasattr(self.model, 'moe_experts') else 0
        moe_topk = self.model.moe_topk if hasattr(self.model, 'moe_topk') else 0
        if baseline_mode == 'hobbit':
            gpu_moe_experts_effective = total_moe_experts
        elif baseline_mode == 'monde':
            gpu_moe_experts_effective = 0
        elif gpu_moe_experts < 0:
            # TODO(model-ext): Add default GPU-resident expert policy for new MoE models here.
            # Keep this aligned with your paper assumptions (fixed hot experts vs heuristic).
            if self.model.name == "MixtralMoE":
                # Mixtral 8x7B: fixed four hot experts per layer on GPU.
                gpu_moe_experts_effective = 4
            elif self.model.name == "MixtralMoE-8x22B":
                gpu_moe_experts_effective = 2
            else:
                gpu_moe_experts_effective = 0
        else:
            gpu_moe_experts_effective = gpu_moe_experts
        if total_moe_experts > 0:
            gpu_moe_experts_effective = max(
                0, min(gpu_moe_experts_effective, total_moe_experts))
        else:
            gpu_moe_experts_effective = 0

        if total_moe_experts > 0:
            cameo_gpu_expert_ratio = gpu_moe_experts_effective / total_moe_experts
        elif not is_pim_exec_mode:
            cameo_gpu_expert_ratio = 1.0
        else:
            cameo_gpu_expert_ratio = 0.0

        one_expert_size = 0
        fc1_layer = next((layer for layer in s_decoder_first
                          if layer.type == LayerType.MOE_FC and
                          layer.name.startswith("moe_fc1_")), None)
        fc2_layer = next((layer for layer in s_decoder_first
                          if layer.type == LayerType.MOE_FC and
                          layer.name.startswith("moe_fc2_")), None)
        if fc1_layer is not None and fc2_layer is not None:
            # Transfer is modeled in FP16 precision.
            dbyte = 2
            one_expert_size = (fc1_layer.k * fc1_layer.n + fc1_layer.n +
                               fc2_layer.k * fc2_layer.n + fc2_layer.n) * dbyte

        monde_transfer_experts_per_token = moe_topk * monde_gpu_expert_ratio
        hobbit_transfer_experts_per_token = moe_topk * (1 - hobbit_hit_rate)

        # One-time expert migration between prefill and decode.
        expert_transfer_time = 0
        expert_transfer_energy_pj = 0
        if baseline_mode == 'cameo' and is_pim_exec_mode and \
                gpu_moe_experts_effective > 0 and one_expert_size > 0:
            total_expert_size = one_expert_size * \
                gpu_moe_experts_effective * self.model.ndec
            transfer_bw = self.devices['Acc'].max_interface_bandwidth / 2
            if transfer_bw > 0:
                expert_transfer_time = total_expert_size / transfer_bw
            expert_transfer_energy_pj = total_expert_size * (
                self.devices['GPU'].energy_table['comm'] +
                self.devices['Acc'].energy_table['comm'])

        decode_expert_transfer_time_total = 0
        decode_expert_transfer_time_exposed_total = 0
        decode_expert_transfer_energy_total_pj = 0
        
        for itr, bs in enumerate(target_bs):
            time = 0
            wrt_io_busy = 0
            itr_scale = num_batches if itr == 0 else 1
            s_decoder = self.model.sum_decoder
            g_decoder = self.model.gen_decoder
            decode_step_expert_transfer_time = 0
            decode_step_expert_transfer_energy_pj = 0
            if one_expert_size > 0 and (lout - 1) > 0:
                if is_monde_mode and is_pim_exec_mode and moe_topk > 0:
                    total_expert_size_decode = one_expert_size * \
                        monde_transfer_experts_per_token * (lout - 1) * bs
                    transfer_bw = self.devices['Acc'].max_interface_bandwidth / 2
                    if transfer_bw > 0:
                        decode_step_expert_transfer_time = total_expert_size_decode / transfer_bw
                    decode_step_expert_transfer_energy_pj = total_expert_size_decode * (
                        self.devices['GPU'].energy_table['comm'] +
                        self.devices['Acc'].energy_table['comm'])
                elif is_hobbit_mode and moe_topk > 0:
                    total_expert_size_decode = one_expert_size * \
                        hobbit_transfer_experts_per_token * (lout - 1) * bs
                    transfer_bw = self.devices['GPU'].max_interface_bandwidth / 2
                    if transfer_bw > 0:
                        decode_step_expert_transfer_time = total_expert_size_decode / transfer_bw
                    decode_step_expert_transfer_energy_pj = total_expert_size_decode * \
                        self.devices['GPU'].energy_table['comm']
            decode_expert_transfer_time_total += decode_step_expert_transfer_time * itr_scale
            decode_expert_transfer_energy_total_pj += \
                decode_step_expert_transfer_energy_pj * itr_scale

            ## Summarization stage
            # MoE statistics for summarization stage
            s_moe_stats = {
                'gate_time': 0,
                'moe_fc_time': 0,
                'moe_fc_layers': [],
                'pim_fc_time': 0,  # FC layers computed on PIM
                'pim_fc_layers': [],  # FC layers computed on PIM
                'moe_act_time': 0,
                'moe_act_layers': [],
                'aggregate_time': 0,
                'total_weight_size': 0,
                'total_moe_time': 0  # Only includes PIM FC and MOE_FC layers
            }
            
            for l_idx, layer in enumerate(s_decoder):
                _clear_device_breakdown_overrides(layer)
                # Get execution time and energy
                # Determine device assignment based on layer type and gpu_fc_ratio (same logic as generation)
                if layer.type == LayerType.FC:
                    # Only dense_ffn FC layers are assigned to GPU or PIM based on gpu_fc_ratio
                    # Other FC layers (qkv, proj, etc.) are always assigned to GPU
                    if 'dense_ffn' in layer.name:
                        # dense_ffn layers: assign to GPU or PIM based on gpu_fc_ratio
                        # Use layer position (stage_type, layer_idx, layer_name) to identify which layers go to GPU
                        layer_key = ('sum', l_idx, layer.name)
                        if layer_key in gpu_fc_layers_set:
                            exec_time, energy = self.devices['GPU'].get_time_and_energy(
                                layer, include_weight_load_time=True)
                            layer.exec_device = 'GPU'
                        else:
                            # dense_ffn FC layer assigned to PIM: update dtype if pim_fc_dtype is specified
                            if pim_fc_dtype is not None:
                                self._update_layer_dtype(layer, pim_fc_dtype)
                            exec_time, energy = self.devices['Acc'].get_time_and_energy(layer)
                            layer.exec_device = 'PIM' if is_pim_exec_mode else 'GPU'
                            # Track PIM FC layers for MoE statistics
                            s_moe_stats['pim_fc_time'] += exec_time
                            s_moe_stats['total_moe_time'] += exec_time
                            s_moe_stats['pim_fc_layers'].append({
                                'name': layer.name,
                                'time': exec_time,
                                'weight_size': layer.get_weight_size(),
                                'dtype': layer.dtype.name,
                                'dbyte': layer.dbyte
                            })
                            s_moe_stats['total_weight_size'] += layer.get_weight_size()
                    else:
                        # Other FC layers (qkv, proj, etc.) are always assigned to GPU
                        exec_time, energy = self.devices['GPU'].get_time_and_energy(
                            layer, include_weight_load_time=True)
                        layer.exec_device = 'GPU'
                elif layer.type == LayerType.MOE_FC:
                    # MOE_FC layers: fixed expert placement after prefill.
                    layer_key = ('sum', l_idx, layer.name)
                    if is_monde_mode and is_pim_exec_mode:
                        # MoNDE prefill models expected split across devices.
                        p_gpu = max(0.0, min(1.0, monde_gpu_expert_ratio))
                        _reset_layer_byte_overrides(layer)
                        gpu_exec_time, gpu_energy = self.devices['GPU'].get_time_and_energy(
                            layer, include_weight_load_time=True)
                        _apply_ndp_moe_weight_quant(layer)
                        ndp_exec_time, ndp_energy = self.devices['Acc'].get_time_and_energy(layer)

                        gpu_work_time = p_gpu * gpu_exec_time
                        ndp_work_time = (1 - p_gpu) * ndp_exec_time
                        exec_time = max(gpu_work_time, ndp_work_time)

                        gpu_energy_list = _energy_to_list(gpu_energy)
                        ndp_energy_list = _energy_to_list(ndp_energy)
                        max_len = max(len(gpu_energy_list), len(ndp_energy_list))
                        gpu_energy_list += [0.0] * (max_len - len(gpu_energy_list))
                        ndp_energy_list += [0.0] * (max_len - len(ndp_energy_list))
                        energy = [
                            p_gpu * g_e + (1 - p_gpu) * n_e
                            for g_e, n_e in zip(gpu_energy_list, ndp_energy_list)
                        ]

                        layer.exec_device = 'MIXED'
                        layer.device_breakdown_time_s = {
                            'GPU': gpu_work_time,
                            'NDP': ndp_work_time
                        }
                        layer.device_breakdown_energy_pj = {
                            'GPU': p_gpu * sum(gpu_energy_list),
                            'NDP': (1 - p_gpu) * sum(ndp_energy_list)
                        }
                        tracked_device = 'MIXED'
                    elif _is_moe_fc_on_gpu(layer_key):
                        _reset_layer_byte_overrides(layer)
                        exec_time, energy = self.devices['GPU'].get_time_and_energy(
                            layer, include_weight_load_time=True)
                        layer.exec_device = 'GPU'
                        tracked_device = 'GPU'
                    else:
                        if is_pim_exec_mode:
                            _apply_ndp_moe_weight_quant(layer)
                            exec_time, energy = self.devices['Acc'].get_time_and_energy(layer)
                            layer.exec_device = 'PIM'
                        else:
                            _reset_layer_byte_overrides(layer)
                            exec_time, energy = self.devices['GPU'].get_time_and_energy(
                                layer, include_weight_load_time=True)
                            layer.exec_device = 'GPU'
                        tracked_device = layer.exec_device

                    s_moe_stats['moe_fc_time'] += exec_time
                    s_moe_stats['total_moe_time'] += exec_time
                    s_moe_stats['moe_fc_layers'].append({
                        'name': layer.name,
                        'time': exec_time,
                        'weight_size': layer.get_weight_size(),
                        'dtype': layer.dtype.name,
                        'dbyte': layer.dbyte,
                        'device': tracked_device
                    })
                    s_moe_stats['total_weight_size'] += layer.get_weight_size()
                elif layer.type in [
                        LayerType.MATMUL, LayerType.SOFTMAX, LayerType.X2G
                ]:
                    if attn_on_acc:
                        exec_time, energy = self.devices['Acc'].get_time_and_energy(layer)
                        layer.exec_device = 'PIM' if is_pim_exec_mode else 'CPU'
                    else:
                        exec_time, energy = self.devices['GPU'].get_time_and_energy(
                            layer, include_weight_load_time=True)
                        layer.exec_device = 'GPU'
                    # Track MoE-related layers
                    if layer.type == LayerType.AGGREGATE:
                        s_moe_stats['aggregate_time'] += exec_time
                else:
                    # Other layers (GATE, ACT, NORM, G2G, etc.) are assigned to GPU
                    exec_time, energy = self.devices['GPU'].get_time_and_energy(
                        layer, include_weight_load_time=True)
                    layer.exec_device = 'GPU'
                    # Track MoE-related layers
                    if layer.type == LayerType.GATE:
                        s_moe_stats['gate_time'] += exec_time
                    elif layer.type == LayerType.ACT:
                        s_moe_stats['moe_act_time'] += exec_time
                        s_moe_stats['moe_act_layers'].append({
                            'name': layer.name,
                            'time': exec_time
                        })

                # Time to transfer KV matrices to memory (PCIe bandwidth)
                if layer.type == LayerType.X2G:
                    exec_time += max(wrt_io_busy - time, 0)
                    wrt_io_busy = time + exec_time
                
                layer.exec_time = exec_time
                layer.energy = energy

                # For FLOPS calculation, use appropriate device count
                if layer.type == LayerType.MOE_FC:
                    # MOE_FC layers: check if assigned to GPU or PIM
                    layer_key = ('sum', l_idx, layer.name)
                    if _is_moe_fc_on_gpu(layer_key):
                        # GPU MOE_FC layer
                        s_flops += layer.get_flops() * self.devices['GPU'].num_xpu
                    else:
                        # PIM MOE_FC layer
                        s_flops += layer.get_flops() * self.devices['GPU'].num_xpu  # Using GPU count as fallback
                elif layer.type in [LayerType.MATMUL, LayerType.SOFTMAX, LayerType.AGGREGATE] or \
                   (layer.type == LayerType.FC and 'dense_ffn' in layer.name and 
                    ('sum', l_idx, layer.name) not in gpu_fc_layers_set):
                    # PIM layers: use PIM device count (if available) or GPU count as fallback
                    s_flops += layer.get_flops() * self.devices['GPU'].num_xpu  # Using GPU count as fallback
                else:
                    s_flops += layer.get_flops() * self.devices['GPU'].num_xpu
                
                time += exec_time
                _opb_print(layer, 'sum')

            _snapshot_pre_moe_parallel(s_decoder)
            _apply_moe_parallel(s_decoder)
            s_moe_stats = _collect_moe_stats(s_decoder)
            prefill_breakdown = _collect_device_breakdown(s_decoder)
            _accumulate_breakdown(detailed_stage_totals, prefill_breakdown,
                                  'prefill', itr_scale)

            ## Add expert transfer time to this batch's time (one-time transfer already calculated above)
            # Note: expert_transfer_time is calculated once outside the loop for entire inference
            if expert_transfer_time > 0 and itr == 0:
                # Only add to time for the first batch, as this is a one-time transfer
                time += expert_transfer_time

            ## Generation stage
            # MoE statistics - track all MoE-related layers
            moe_stats = {
                'gate_time': 0,
                'moe_fc_time': 0,
                'moe_fc_layers': [],
                'pim_fc_time': 0,  # FC layers computed on PIM
                'pim_fc_layers': [],  # FC layers computed on PIM
                'moe_act_time': 0,
                'moe_act_layers': [],
                'aggregate_time': 0,
                'total_weight_size': 0,
                'total_moe_time': 0  # Only includes PIM FC and MOE_FC layers
            }
            
            for gen_stage, decoder_block in enumerate(g_decoder):
                for l_idx, layer in enumerate(decoder_block):
                    _clear_device_breakdown_overrides(layer)
                    # Get execution time and energy
                    # Determine device assignment based on layer type and gpu_fc_ratio
                    if layer.type == LayerType.FC:
                        # Only dense_ffn FC layers are assigned to GPU or PIM based on gpu_fc_ratio
                        # Other FC layers (qkv, proj, etc.) are always assigned to GPU
                        if 'dense_ffn' in layer.name:
                            # dense_ffn layers: assign to GPU or PIM based on gpu_fc_ratio
                            # Use layer position (stage, idx) and name to identify which layers go to GPU
                            layer_key = (gen_stage, l_idx, layer.name)
                            if layer_key in gpu_fc_layers_set:
                                exec_time, energy = self.devices['GPU'].get_time_and_energy(
                                    layer, include_weight_load_time=enable_gen_weight_load_time)
                                layer.exec_device = 'GPU'
                            else:
                                # dense_ffn FC layer assigned to PIM: update dtype if pim_fc_dtype is specified
                                if pim_fc_dtype is not None:
                                    self._update_layer_dtype(layer, pim_fc_dtype)
                                exec_time, energy = self.devices['Acc'].get_time_and_energy(layer)
                                layer.exec_device = 'PIM' if is_pim_exec_mode else 'GPU'
                                # Track PIM FC layers for MoE statistics
                                moe_stats['pim_fc_time'] += exec_time
                                moe_stats['total_moe_time'] += exec_time  # Include in total MoE time
                                moe_stats['pim_fc_layers'].append({
                                    'name': layer.name,
                                    'time': exec_time,
                                    'weight_size': layer.get_weight_size(),
                                    'dtype': layer.dtype.name,
                                    'dbyte': layer.dbyte
                                })
                                moe_stats['total_weight_size'] += layer.get_weight_size()
                        else:
                            # Other FC layers (qkv, proj, etc.) are always assigned to GPU
                            exec_time, energy = self.devices['GPU'].get_time_and_energy(
                                layer, include_weight_load_time=enable_gen_weight_load_time)
                            layer.exec_device = 'GPU'
                    elif layer.type == LayerType.MOE_FC:
                        # MOE_FC layers: fixed expert placement after prefill.
                        layer_key = (gen_stage, l_idx, layer.name)
                        if _is_moe_fc_on_gpu(layer_key):
                            _apply_hobbit_moe_precision(layer, f"{gen_stage}:{l_idx}:{layer.name}")
                            exec_time, energy = self.devices['GPU'].get_time_and_energy(
                                layer, include_weight_load_time=enable_gen_weight_load_time)
                            layer.exec_device = 'GPU'
                            moe_stats['moe_fc_time'] += exec_time
                            moe_stats['total_moe_time'] += exec_time
                            moe_stats['moe_fc_layers'].append({
                                'name': layer.name,
                                'time': exec_time,
                                'weight_size': layer.get_weight_size(),
                                'dtype': layer.dtype.name,
                                'dbyte': layer.dbyte,
                                'device': 'GPU'
                            })
                            moe_stats['total_weight_size'] += layer.get_weight_size()
                        else:
                            if is_pim_exec_mode:
                                _apply_ndp_moe_weight_quant(layer)
                                exec_time, energy = self.devices['Acc'].get_time_and_energy(layer)
                                layer.exec_device = 'PIM'
                            else:
                                _reset_layer_byte_overrides(layer)
                                exec_time, energy = self.devices['GPU'].get_time_and_energy(
                                    layer, include_weight_load_time=enable_gen_weight_load_time)
                                layer.exec_device = 'GPU'
                            moe_stats['moe_fc_time'] += exec_time
                            moe_stats['total_moe_time'] += exec_time
                            moe_stats['moe_fc_layers'].append({
                                'name': layer.name,
                                'time': exec_time,
                                'weight_size': layer.get_weight_size(),
                                'dtype': layer.dtype.name,
                                'dbyte': layer.dbyte,
                                'device': layer.exec_device
                            })
                            moe_stats['total_weight_size'] += layer.get_weight_size()
                    elif layer.type in [
                            LayerType.MATMUL, LayerType.SOFTMAX, LayerType.X2G
                    ]:
                        if attn_on_acc:
                            exec_time, energy = self.devices[
                                'Acc'].get_time_and_energy(layer)
                            layer.exec_device = 'PIM' if is_pim_exec_mode else 'CPU'
                        else:
                            exec_time, energy = self.devices[
                                'GPU'].get_time_and_energy(
                                    layer,
                                    include_weight_load_time=enable_gen_weight_load_time)
                            layer.exec_device = 'GPU'
                    else:
                        exec_time, energy = self.devices[
                            'GPU'].get_time_and_energy(layer, include_weight_load_time=enable_gen_weight_load_time)
                        layer.exec_device = 'GPU'
                    layer.exec_time = exec_time
                    layer.energy = energy
                    g_flops += layer.get_flops() * self.devices['GPU'].num_xpu
                    time += exec_time
                    
                    # Track MoE-related layers
                    if layer.type == LayerType.GATE:
                        moe_stats['gate_time'] += exec_time
                        # Don't add to total_moe_time (only PIM FC and MOE_FC)
                    elif layer.type == LayerType.AGGREGATE:
                        moe_stats['aggregate_time'] += exec_time
                        # Don't add to total_moe_time (only PIM FC and MOE_FC)
                    elif layer.type == LayerType.ACT and ('glu' in layer.name.lower() or 'moe' in layer.name.lower()):
                        # Track activation layers that are part of MoE (SwiGLU)
                        # SwiGLU layers are typically between MOE_FC layers
                        moe_stats['moe_act_time'] += exec_time
                        # Don't add to total_moe_time (only PIM FC and MOE_FC)
                        moe_stats['moe_act_layers'].append({
                            'name': layer.name,
                            'time': exec_time,
                            'dtype': layer.dtype.name
                        })
                    
                    if gen_stage == 0:
                        _opb_print(layer, 'gen')

                    # energy
                    energy_type = layer.type
                    if layer.type == LayerType.MOE_FC:
                        energy_type = LayerType.FC
                    elif layer.type in [LayerType.GATE, LayerType.AGGREGATE]:
                        energy_type = LayerType.ACT

                    if energy_type in gen_energies:
                        gen_energies[energy_type]['mem'] += layer.energy[0]
                        gen_energies[energy_type]['comp'] += sum(
                            layer.energy[1:5])
                        gen_energies[energy_type]['comm'] += layer.energy[5]
                    else:
                        gen_energies[energy_type] = {}
                        gen_energies[energy_type]['mem'] = layer.energy[0]
                        gen_energies[energy_type]['comp'] = sum(
                            layer.energy[1:5])
                        gen_energies[energy_type]['comm'] = layer.energy[5]

                    unit_energy['g_all'] += sum(layer.energy)
                    unit_energy['g_offmem'] += layer.energy[0]
                    unit_energy['g_l2'] += layer.energy[1]
                    unit_energy['g_l1'] += layer.energy[2]
                    unit_energy['g_reg'] += layer.energy[3]
                    unit_energy['g_alu'] += layer.energy[4]
                    unit_energy['g_comm'] += layer.energy[5]

                # pipeline
                if is_pim_exec_mode and attn_on_ndp:
                    _pipeline(decoder_block, pipe)
                if is_pim_exec_mode and parallel_ff:
                    _ff_parallel(decoder_block)
                _snapshot_pre_moe_parallel(decoder_block)
                _apply_moe_parallel(decoder_block)

            flat_g_layers = []
            for decoder_block in g_decoder:
                flat_g_layers.extend(decoder_block)
            moe_stats = _collect_moe_stats(flat_g_layers)
            decoding_breakdown = _collect_device_breakdown(flat_g_layers)
            _accumulate_breakdown(detailed_stage_totals, decoding_breakdown,
                                  'decoding', itr_scale)

            # End-to-end energy for this simulated run:
            # prefill energy + total decode energy (all generated tokens), later scaled to all decoders.
            s_stage_energy_pj = sum(sum(layer.energy) for layer in s_decoder)
            g_stage_energy_pj = sum(
                sum(layer.energy) for decoder_block in g_decoder for layer in decoder_block
            )
            stage_e2e_energy_nj = (
                (s_stage_energy_pj + g_stage_energy_pj) * self.model.ndec / 1000
            )
            if decode_step_expert_transfer_energy_pj > 0:
                stage_e2e_energy_nj += decode_step_expert_transfer_energy_pj * \
                    self.model.ndec / 1000
            if itr == 0:
                e2e_total_energy_nj += stage_e2e_energy_nj * num_batches
            else:
                e2e_total_energy_nj += stage_e2e_energy_nj

            s_perf = {
                'all': 0,
                'matmul': 0,
                'fc': 0,
                'comm': 0,
                'softmax': 0,
                'act': 0,
                'norm': 0
            }
            for layer in s_decoder:
                exec_time = layer.exec_time
                if layer.type == LayerType.FC:
                    s_perf['all'] += exec_time
                    s_perf['fc'] += exec_time
                elif layer.type == LayerType.MATMUL:
                    s_perf['all'] += exec_time
                    s_perf['matmul'] += exec_time
                elif layer.type == LayerType.G2G:
                    s_perf['all'] += exec_time
                    s_perf['comm'] += exec_time
                elif layer.type == LayerType.SOFTMAX:
                    s_perf['all'] += exec_time
                    s_perf['softmax'] += exec_time
                elif layer.type == LayerType.ACT:
                    s_perf['all'] += exec_time
                    s_perf['act'] += exec_time
                elif layer.type == LayerType.NORM:
                    s_perf['all'] += exec_time
                    s_perf['norm'] += exec_time
                elif layer.type in [LayerType.MOE_FC, LayerType.GATE, LayerType.AGGREGATE, LayerType.X2G]:
                    # MoE-related layers: also add to s_perf['all'] to include in total time
                    s_perf['all'] += exec_time
                    if layer.type == LayerType.MOE_FC:
                        s_perf['fc'] += exec_time
            
            # Note: expert_transfer_time will be added separately after scaling by ndec
            # because it's a one-time transfer, not per-layer

            g_perf = {
                'all': 0,
                'matmul': 0,
                'fc': 0,
                'comm': 0,
                'etc': 0,
                'qkv': 0,
                'prj': 0,
                'ff': 0,
                'g2g': 0,
                'x2g': 0,
                'softmax': 0,
                'act': 0,
                'norm': 0
            }
            decode_step_expert_compute_time = 0

            for gen_stage, decoder_block in enumerate(g_decoder):
                for l_idx, layer in enumerate(decoder_block):
                    exec_time = layer.exec_time
                    g_perf['all'] += exec_time
                    if layer.type == LayerType.FC:
                        g_perf['fc'] += exec_time
                        if 'ff' in layer.name:
                            g_perf['ff'] += exec_time
                        elif 'qkv' in layer.name:
                            g_perf['qkv'] += exec_time
                        elif 'proj' in layer.name:
                            g_perf['prj'] += exec_time
                    elif layer.type == LayerType.MATMUL:
                        g_perf['matmul'] += exec_time
                    elif layer.type == LayerType.MOE_FC:
                        g_perf['fc'] += exec_time
                        g_perf['ff'] += exec_time
                        decode_step_expert_compute_time += exec_time
                    elif layer.type in [LayerType.G2G, LayerType.X2G]:
                        g_perf['comm'] += exec_time
                        if 'x2g' in layer.name:
                            g_perf['x2g'] += exec_time
                        elif 'g2g' in layer.name:
                            g_perf['g2g'] += exec_time
                    elif layer.type in [LayerType.ACT, LayerType.NORM]:
                        g_perf['etc'] += exec_time
                        if layer.type == LayerType.ACT:
                            g_perf['act'] += exec_time
                            if 'swiglu' in layer.name.lower():
                                decode_step_expert_compute_time += exec_time
                        elif layer.type == LayerType.NORM:
                            g_perf['norm'] += exec_time
                    elif layer.type == LayerType.SOFTMAX:
                        g_perf['softmax'] += exec_time

            effective_decode_transfer_time = decode_step_expert_transfer_time
            if hide_moe_pe_latency and baseline_mode in ['monde', 'hobbit']:
                effective_decode_transfer_time = max(
                    0.0,
                    decode_step_expert_transfer_time - decode_step_expert_compute_time
                )
            decode_expert_transfer_time_exposed_total += \
                effective_decode_transfer_time * itr_scale

            if effective_decode_transfer_time > 0:
                g_perf['all'] += effective_decode_transfer_time
                g_perf['comm'] += effective_decode_transfer_time
                g_perf['x2g'] += effective_decode_transfer_time

            g_perf = {k: v / (lout - 1) for k, v in g_perf.items()}
            
            # Print MoE statistics summary (simplified)
            # Combine summarization and generation stage MoE statistics
            total_moe_time = s_moe_stats['total_moe_time'] + moe_stats['total_moe_time']
            
            if total_moe_time > 0 or moe_stats['total_moe_time'] > 0 or s_moe_stats['total_moe_time'] > 0:
                # Combine statistics from both stages
                total_moe_fc_time_sum = sum(fc['time'] for fc in s_moe_stats['moe_fc_layers'])
                total_moe_fc_time_gen = sum(fc['time'] for fc in moe_stats['moe_fc_layers'])
                total_moe_fc_time = total_moe_fc_time_sum + total_moe_fc_time_gen
                
                total_pim_fc_time_sum = sum(fc['time'] for fc in s_moe_stats['pim_fc_layers'])
                total_pim_fc_time_gen = sum(fc['time'] for fc in moe_stats['pim_fc_layers'])
                total_pim_fc_time = total_pim_fc_time_sum + total_pim_fc_time_gen
                
                total_moe_fc_weight_sum = sum(fc['weight_size'] for fc in s_moe_stats['moe_fc_layers'])
                total_moe_fc_weight_gen = sum(fc['weight_size'] for fc in moe_stats['moe_fc_layers'])
                total_moe_fc_weight = total_moe_fc_weight_sum + total_moe_fc_weight_gen
                
                total_pim_fc_weight_sum = sum(fc['weight_size'] for fc in s_moe_stats['pim_fc_layers'])
                total_pim_fc_weight_gen = sum(fc['weight_size'] for fc in moe_stats['pim_fc_layers'])
                total_pim_fc_weight = total_pim_fc_weight_sum + total_pim_fc_weight_gen
                total_weight_size = total_moe_fc_weight + total_pim_fc_weight
                
                # Calculate number of experts: each expert has 2 MOE_FC layers (fc1 and fc2)
                # For generation stage, divide by lout since each token has its own layers
                num_experts = len(moe_stats['moe_fc_layers']) // 2
                if hasattr(self.model, 'moe_topk'):
                    # Better: use actual moe_topk from model config
                    num_experts_per_token = self.model.moe_topk
                else:
                    # Fallback: estimate from layer count (might be inaccurate for generation stage)
                    num_experts_per_token = num_experts
                
                # Get dtype strings (prefer generation stage if available, otherwise summarization)
                moe_fc_dtype_str = moe_stats['moe_fc_layers'][0]['dtype'] if moe_stats['moe_fc_layers'] else (s_moe_stats['moe_fc_layers'][0]['dtype'] if s_moe_stats['moe_fc_layers'] else 'N/A')
                pim_fc_dtype_str = moe_stats['pim_fc_layers'][0]['dtype'] if moe_stats['pim_fc_layers'] else (s_moe_stats['pim_fc_layers'][0]['dtype'] if s_moe_stats['pim_fc_layers'] else 'N/A')
                
                # Calculate MoE time ratio
                # g_perf['all'] is normalized per token, so multiply by (lout-1) to get total generation time
                total_gen_time = g_perf['all'] * (lout - 1)
                # total_moe_time now includes both summarization and generation stages
                moe_time_normalized = moe_stats['total_moe_time'] / (lout - 1) if (lout - 1) > 0 else 0  # Per token MoE time (generation only)
                moe_ratio_gen = (moe_stats['total_moe_time'] / total_gen_time * 100) if total_gen_time > 0 else 0
                
                # Calculate ratio including summarization stage
                total_inference_time = s_perf['all'] + total_gen_time
                moe_ratio_total = (total_moe_time / total_inference_time * 100) if total_inference_time > 0 else 0
                
                # Combine gate, activation, and aggregate times
                total_gate_time = s_moe_stats['gate_time'] + moe_stats['gate_time']
                total_moe_act_time = s_moe_stats['moe_act_time'] + moe_stats['moe_act_time']
                total_aggregate_time = s_moe_stats['aggregate_time'] + moe_stats['aggregate_time']
                
                print("\n" + "="*70)
                print(f"[MoE Summary] {num_experts_per_token} experts/token, "
                      f"{len(s_moe_stats['moe_fc_layers']) + len(moe_stats['moe_fc_layers'])} MOE_FC layers (dtype={moe_fc_dtype_str}), "
                      f"{len(s_moe_stats['pim_fc_layers']) + len(moe_stats['pim_fc_layers'])} PIM FC layers (dtype={pim_fc_dtype_str})")
                if is_pim_exec_mode and ndp_expert_wbit_budget is not None:
                    print(f"NDP MOE_FC quantization: W{ndp_expert_wbit_budget}A16 (weight-only)")
                print("="*70)
                print(f"Gate: {total_gate_time*1000:.4f}ms (sum: {s_moe_stats['gate_time']*1000:.4f}ms, gen: {moe_stats['gate_time']*1000:.4f}ms) | "
                      f"MOE_FC: {total_moe_fc_time*1000:.4f}ms (sum: {total_moe_fc_time_sum*1000:.4f}ms, gen: {total_moe_fc_time_gen*1000:.4f}ms) | "
                      f"PIM_FC: {total_pim_fc_time*1000:.4f}ms (sum: {total_pim_fc_time_sum*1000:.4f}ms, gen: {total_pim_fc_time_gen*1000:.4f}ms) | "
                      f"Activation: {total_moe_act_time*1000:.4f}ms (sum: {s_moe_stats['moe_act_time']*1000:.4f}ms, gen: {moe_stats['moe_act_time']*1000:.4f}ms) | "
                      f"Aggregate: {total_aggregate_time*1000:.4f}ms (sum: {s_moe_stats['aggregate_time']*1000:.4f}ms, gen: {moe_stats['aggregate_time']*1000:.4f}ms)")
                print(f"Total MoE Time (entire inference): {total_moe_time*1000:.4f}ms (sum: {s_moe_stats['total_moe_time']*1000:.4f}ms, gen: {moe_stats['total_moe_time']*1000:.4f}ms, {moe_time_normalized*1000:.4f}ms per token in gen) | "
                      f"Total Weight: {total_weight_size/(1024*1024):.2f}MB")
                print(f"MoE Time Ratio: {moe_ratio_gen:.2f}% of generation stage | {moe_ratio_total:.2f}% of total inference (summarization+generation)")
                print("="*70 + "\n")

            def _get_energy_bucket(layer_type):
                if layer_type in gen_energies:
                    return gen_energies[layer_type]
                return {'mem': 0, 'comp': 0, 'comm': 0}

            fc_energy = _get_energy_bucket(LayerType.FC)
            matmul_energy = _get_energy_bucket(LayerType.MATMUL)
            softmax_energy = _get_energy_bucket(LayerType.SOFTMAX)
            act_energy = _get_energy_bucket(LayerType.ACT)
            norm_energy = _get_energy_bucket(LayerType.NORM)

            energies = [
                unit_energy['g_all'], unit_energy['g_offmem'],
                unit_energy['g_l2'], unit_energy['g_l1'], unit_energy['g_reg'],
                unit_energy['g_alu'], fc_energy['mem'], fc_energy['comp'],
                matmul_energy['mem'] + softmax_energy['mem'],
                matmul_energy['comp'] + softmax_energy['comp'],
                act_energy['mem'] + norm_energy['mem'],
                act_energy['comp'] + norm_energy['comp']
            ]
            if decode_step_expert_transfer_energy_pj > 0:
                energies[0] += decode_step_expert_transfer_energy_pj
            comm_energy = sum([v['comm'] for k, v in gen_energies.items()])
            comm_energy += decode_step_expert_transfer_energy_pj
            energies.append(comm_energy)

            energies = [i / (lout - 1) for i in energies]

            perf = list(s_perf.values()) + list(g_perf.values())

            cap_usage = sum(self.get_required_mem_capacity(bs, lin, lout))

            ## Scaling to all decoder
            ## Perf: ms, energy: nJ
            perf = [t * self.model.ndec * 1000 for t in perf]
            energies = [t * self.model.ndec / 1000 for t in energies]

            # Add one-time expert migration communication energy as amortized
            # per-token energy (already includes all decoder layers).
            expert_transfer_energy_nj = 0
            if expert_transfer_energy_pj > 0 and itr == 0:
                expert_transfer_energy_nj = (
                    expert_transfer_energy_pj / max(1, lout - 1)) / 1000
                energies[0] += expert_transfer_energy_nj
                energies[-1] += expert_transfer_energy_nj
            
            # Add expert transfer time (one-time for entire inference, not per-layer, already in seconds, convert to ms)
            # IMPORTANT: Only add to s_perf['all'], NOT to g_perf['all']
            # Because g_perf['all'] is normalized per-token (divided by lout-1), adding one-time transfer there
            # would incorrectly multiply it by the number of tokens, severely affecting throughput
            # The transfer happens once between summarization and generation, so it should only affect s_perf
            # Only add once for the first batch (itr == 0), as this is a one-time transfer for entire inference
            if expert_transfer_time > 0 and itr == 0:
                expert_transfer_time_ms = expert_transfer_time * 1000
                perf[0] += expert_transfer_time_ms  # s_perf['all'] - first element (summarization total time)
                perf[3] += expert_transfer_time_ms  # s_perf['comm'] - 4th element (index 3)
                # DO NOT add to g_perf['all'] - it's per-token normalized and would be multiplied incorrectly

            if itr == 0:
                if len(perf_all) > 0:
                    # For expert transfer time (one-time), don't multiply by num_batches
                    # Subtract expert_transfer_time_ms from perf before multiplying, then add it back once
                    expert_transfer_time_ms = expert_transfer_time * 1000 if expert_transfer_time > 0 else 0
                    s_perf_len = len(s_perf)
                    g_perf_comm_idx = s_perf_len + 3
                    
                    # Temporarily remove expert transfer time from perf (only from s_perf, not g_perf)
                    if expert_transfer_time_ms > 0:
                        perf[0] -= expert_transfer_time_ms
                        perf[3] -= expert_transfer_time_ms
                    
                    perf_all = [
                        v + perf[i] * num_batches
                        for i, v in enumerate(perf_all)
                    ]
                    
                    # Add back expert transfer time once (not multiplied by num_batches)
                    # Only to s_perf, not g_perf (g_perf is per-token normalized)
                    if expert_transfer_time_ms > 0:
                        perf_all[0] += expert_transfer_time_ms
                        perf_all[3] += expert_transfer_time_ms
                        # Restore perf for next iteration
                        perf[0] += expert_transfer_time_ms
                        perf[3] += expert_transfer_time_ms
                    
                    energy_all = [
                        v + energies[i] * num_batches
                        for i, v in enumerate(energy_all)
                    ]
                    if expert_transfer_energy_nj > 0:
                        energy_all[0] -= expert_transfer_energy_nj * (num_batches - 1)
                        energy_all[-1] -= expert_transfer_energy_nj * (num_batches - 1)
                else:
                    perf_all = copy.deepcopy(perf)
                    energy_all = copy.deepcopy(energies)
            else:
                perf_all = [v + perf[i] for i, v in enumerate(perf_all)]
                energy_all = [v + energies[i] for i, v in enumerate(energy_all)]

        s_flops = s_flops * self.model.ndec / (lout - 1)
        g_flops = g_flops * self.model.ndec / (lout - 1)
        if expert_transfer_energy_pj > 0:
            e2e_total_energy_nj += expert_transfer_energy_pj / 1000

        ## Concat tag
        cap = self.devices['GPU'].aggregate_memory_capacity
        if self.hetero_name in [DeviceType.CPU, DeviceType.PIM]:
            cap += self.devices['Acc'].aggregate_memory_capacity
        cap = int(cap / (1024 * 1024 * 1024))
        bw_scale = self.devices['Acc'].peak_memory_bandwidth / self.devices[
            'GPU'].peak_memory_bandwidth

        opb = self.devices['GPU'].peak_flops / self.devices[
            'GPU'].peak_memory_bandwidth
        if self.model.dtype in ['W8A8']:
            opb *= 2

        tag = [
            self.model.name, self.model.dtype.name,
            self.devices['GPU'].name.name, cap, bw_scale, opb
        ]
        config = [
            self.hetero_name.name, self.devices['GPU'].num_xpu, pipe,
            parallel_ff, power_constraint, 0, lin, lout, batch_size,
            cap_usage, s_flops, g_flops
        ]
        if self.hetero_name == DeviceType.PIM:
            config[0] = self.devices['Acc'].pim_type.name

        # Calculate latency and throughput with expert transfer time properly accounted
        # perf_all[0] is s_perf['all'] (summarization time, already scaled by ndec and converted to ms)
        # s_perf has 7 elements: 'all', 'matmul', 'fc', 'comm', 'softmax', 'act', 'norm'
        # perf_all[7] is g_perf['all'] (per-token generation time, already scaled by ndec and converted to ms)
        s_perf_len = 7  # s_perf has 7 elements: 'all', 'matmul', 'fc', 'comm', 'softmax', 'act', 'norm'
        total_sum_time = perf_all[0]  # Summarization time (ms)
        per_token_gen_time = perf_all[s_perf_len]  # Per-token generation time (ms)
        
        expert_transfer_time_one_time_ms = expert_transfer_time * 1000 \
            if expert_transfer_time > 0 else 0
        expert_transfer_time_decode_ms_raw = \
            decode_expert_transfer_time_total * self.model.ndec * 1000
        expert_transfer_time_decode_ms = \
            decode_expert_transfer_time_exposed_total * self.model.ndec * 1000
        expert_transfer_time_ms = \
            expert_transfer_time_one_time_ms + expert_transfer_time_decode_ms
        expert_transfer_per_token = expert_transfer_time_one_time_ms / lout \
            if lout > 0 else 0
        expert_transfer_energy_nj = (
            expert_transfer_energy_pj +
            decode_expert_transfer_energy_total_pj * self.model.ndec
        ) / 1000
        
        # Per-token latency includes generation time plus amortized transfer time
        per_token_latency_ms = per_token_gen_time + expert_transfer_per_token
        
        # Total inference time for throughput calculation
        total_gen_time = per_token_gen_time * (lout - 1)  # Total generation time for all tokens (ms)
        total_inference_time = total_sum_time + total_gen_time
        
        # Latency is per-token (what the original code was showing)
        latency_ms = per_token_latency_ms
        
        # End-to-end latency: total time from input to complete output
        e2e_latency_ms = total_inference_time
        
        # Throughput = lout / (Generation time in seconds)
        throughput_tokens_per_s = lout / (total_gen_time / 1000) if total_gen_time > 0 else 0
        
        # Throughput* = (lin + lout) / End-to-end Latency
        # e2e_latency_ms is in ms, so throughput* is in tokens/ms
        # Convert to tokens/s by multiplying by 1000
        throughput_star_tokens_per_s = (lin + lout) / (e2e_latency_ms / 1000) if e2e_latency_ms > 0 else 0
        
        print(
            "    Batch: {}, Throughput: {:.2f} tokens/s, End-to-end Latency: {:.2f}ms, Throughput*: {:.2f} tokens/s, Per-token Latency: {:.2f}ms, pipe/ff_parallel: {}/{}, powerlimit: {}"
            .format(batch_size, throughput_tokens_per_s, e2e_latency_ms, throughput_star_tokens_per_s, latency_ms, pipe, parallel_ff, power_constraint))
        
        # Also print breakdown if expert transfer time is included
        if expert_transfer_time_ms > 0:
            print(f"    Time breakdown: Summarization: {total_sum_time:.2f}ms, Generation: {total_gen_time:.2f}ms, "
                  f"Expert Transfer (total): {expert_transfer_time_ms:.2f}ms, "
                  f"one-time: {expert_transfer_time_one_time_ms:.2f}ms, decode-step: {expert_transfer_time_decode_ms:.2f}ms, "
                  f"Expert Transfer (per-token): {expert_transfer_per_token:.4f}ms, "
                  f"Total inference (E2E): {total_inference_time:.2f}ms")
            if hide_moe_pe_latency and baseline_mode in ['monde', 'hobbit'] and \
                    expert_transfer_time_decode_ms_raw > expert_transfer_time_decode_ms:
                hidden_transfer_ms = expert_transfer_time_decode_ms_raw - expert_transfer_time_decode_ms
                print(f"    MoE P/E overlap hide: decode-step transfer hidden {hidden_transfer_ms:.2f}ms (raw {expert_transfer_time_decode_ms_raw:.2f}ms -> exposed {expert_transfer_time_decode_ms:.2f}ms)")
        else:
            # Print breakdown even without expert transfer
            print(f"    Time breakdown: Summarization: {total_sum_time:.2f}ms, Generation: {total_gen_time:.2f}ms, "
                  f"Total inference (E2E): {total_inference_time:.2f}ms")
        print(f"    Energy breakdown: End-to-end Total Energy: {e2e_total_energy_nj:.2f} nJ")

        def _scale_time_to_ms(time_s):
            return time_s * self.model.ndec * 1000

        def _scale_energy_to_nj(energy_pj):
            return energy_pj * self.model.ndec / 1000

        gpu_prefill = detailed_stage_totals['prefill']['GPU']
        gpu_decoding = detailed_stage_totals['decoding']['GPU']
        ndp_prefill = detailed_stage_totals['prefill']['NDP']
        ndp_decoding = detailed_stage_totals['decoding']['NDP']

        energy_output = energy_all + [e2e_total_energy_nj]
        detail_output = [
            e2e_latency_ms,
            expert_transfer_time_ms,
            expert_transfer_energy_nj,
            _scale_time_to_ms(ndp_prefill['total_time_s']),
            _scale_energy_to_nj(ndp_prefill['total_energy_pj']),
            _scale_time_to_ms(ndp_decoding['total_time_s']),
            _scale_energy_to_nj(ndp_decoding['total_energy_pj']),
            _scale_time_to_ms(ndp_prefill['moe_fc_time_s']),
            _scale_energy_to_nj(ndp_prefill['moe_fc_energy_pj']),
            _scale_time_to_ms(ndp_decoding['moe_fc_time_s']),
            _scale_energy_to_nj(ndp_decoding['moe_fc_energy_pj']),
            _scale_time_to_ms(gpu_prefill['total_time_s']),
            _scale_energy_to_nj(gpu_prefill['total_energy_pj']),
            _scale_time_to_ms(gpu_prefill['qkv_time_s']),
            _scale_energy_to_nj(gpu_prefill['qkv_energy_pj']),
            _scale_time_to_ms(gpu_prefill['proj_time_s']),
            _scale_energy_to_nj(gpu_prefill['proj_energy_pj']),
            _scale_time_to_ms(gpu_prefill['matmul_time_s']),
            _scale_energy_to_nj(gpu_prefill['matmul_energy_pj']),
            _scale_time_to_ms(gpu_prefill['softmax_time_s']),
            _scale_energy_to_nj(gpu_prefill['softmax_energy_pj']),
            _scale_time_to_ms(gpu_prefill['dense_ffn_time_s']),
            _scale_energy_to_nj(gpu_prefill['dense_ffn_energy_pj']),
            _scale_time_to_ms(gpu_prefill['moe_fc_time_s']),
            _scale_energy_to_nj(gpu_prefill['moe_fc_energy_pj']),
            _scale_time_to_ms(gpu_prefill['gate_time_s']),
            _scale_energy_to_nj(gpu_prefill['gate_energy_pj']),
            _scale_time_to_ms(gpu_prefill['aggregate_time_s']),
            _scale_energy_to_nj(gpu_prefill['aggregate_energy_pj']),
            _scale_time_to_ms(gpu_prefill['act_time_s']),
            _scale_energy_to_nj(gpu_prefill['act_energy_pj']),
            _scale_time_to_ms(gpu_prefill['norm_time_s']),
            _scale_energy_to_nj(gpu_prefill['norm_energy_pj']),
            _scale_time_to_ms(gpu_prefill['comm_time_s']),
            _scale_energy_to_nj(gpu_prefill['comm_energy_pj']),
            _scale_time_to_ms(gpu_prefill['fc_other_time_s']),
            _scale_energy_to_nj(gpu_prefill['fc_other_energy_pj']),
            _scale_time_to_ms(gpu_prefill['other_time_s']),
            _scale_energy_to_nj(gpu_prefill['other_energy_pj']),
            _scale_time_to_ms(gpu_decoding['total_time_s']),
            _scale_energy_to_nj(gpu_decoding['total_energy_pj']),
            _scale_time_to_ms(gpu_decoding['qkv_time_s']),
            _scale_energy_to_nj(gpu_decoding['qkv_energy_pj']),
            _scale_time_to_ms(gpu_decoding['proj_time_s']),
            _scale_energy_to_nj(gpu_decoding['proj_energy_pj']),
            _scale_time_to_ms(gpu_decoding['matmul_time_s']),
            _scale_energy_to_nj(gpu_decoding['matmul_energy_pj']),
            _scale_time_to_ms(gpu_decoding['softmax_time_s']),
            _scale_energy_to_nj(gpu_decoding['softmax_energy_pj']),
            _scale_time_to_ms(gpu_decoding['dense_ffn_time_s']),
            _scale_energy_to_nj(gpu_decoding['dense_ffn_energy_pj']),
            _scale_time_to_ms(gpu_decoding['moe_fc_time_s']),
            _scale_energy_to_nj(gpu_decoding['moe_fc_energy_pj']),
            _scale_time_to_ms(gpu_decoding['gate_time_s']),
            _scale_energy_to_nj(gpu_decoding['gate_energy_pj']),
            _scale_time_to_ms(gpu_decoding['aggregate_time_s']),
            _scale_energy_to_nj(gpu_decoding['aggregate_energy_pj']),
            _scale_time_to_ms(gpu_decoding['act_time_s']),
            _scale_energy_to_nj(gpu_decoding['act_energy_pj']),
            _scale_time_to_ms(gpu_decoding['norm_time_s']),
            _scale_energy_to_nj(gpu_decoding['norm_energy_pj']),
            _scale_time_to_ms(gpu_decoding['comm_time_s']),
            _scale_energy_to_nj(gpu_decoding['comm_energy_pj']),
            _scale_time_to_ms(gpu_decoding['fc_other_time_s']),
            _scale_energy_to_nj(gpu_decoding['fc_other_energy_pj']),
            _scale_time_to_ms(gpu_decoding['other_time_s']),
            _scale_energy_to_nj(gpu_decoding['other_energy_pj'])
        ]
        output = [tag, config, perf_all, energy_output, detail_output]

        if perfs is not None:
            perfs.append(output)
        else:
            perfs = [output]

    def get_required_mem_capacity(self, batch_size, lin, lout):
        ndec = self.model.ndec
        hdim = self.model.hdim
        nhead = self.model.num_heads
        ff_scale = self.model.ff_scale
        w_byte = 2 if self.model.dtype in [DataType.W16A16, DataType.W16A8
                                          ] else 1
        a_byte = 2 if self.model.dtype in [DataType.W16A16, DataType.W8A16
                                          ] else 1
        l = lin + lout - 1

        if 'LLAMA' in self.model.name:
            weight_memory = ndec * hdim * (2 * hdim + 2 * (hdim) +
                                           3 * ff_scale * hdim) * w_byte
        else:
            weight_memory = ndec * hdim * (2 * hdim + 2 * (hdim) +
                                           2 * ff_scale * hdim) * w_byte

        temp_memory = max((hdim + l * nhead) * a_byte, hdim * 2 * a_byte,
                          l * nhead * 2 * a_byte,
                          (ff_scale * hdim + hdim) * a_byte) + l * nhead
        kv_memory = ndec * 2 * l * (hdim) * a_byte

        return weight_memory, kv_memory * batch_size, temp_memory * batch_size
